"""A routed "security expert" for a frozen OLMoE model (proposal section 4, "Routed security expert").

Each chosen block gets one extra expert with the same shape as the 64 existing ones, plus one extra
router row. The new expert competes for a top-8 slot under the block's existing rule: its logit
joins the softmax over all experts and the best 8 of the 65 are used. Nothing tells the router which
tokens are untrusted. Only the new experts and router rows train. Every original weight is frozen
and never modified, so masking the new experts gives back the original model exactly.

    blocks = add_security_experts(model)                  # freeze the model, wrap all 16 blocks
    calibrate_router_rows(model, (input_ids, attn_mask))  # each expert starts on about 1 token in 8
    optimizer = torch.optim.AdamW(trainable_parameters(model), lr=1.6e-4)

A model with experts in only some blocks (the layer-budget experiment) still has to be written as a
standard checkpoint, which has the same number of experts in every block. The other blocks then get an
inert expert: zero weights and a router row that keeps it out of every token's top k and out of the
softmax, so those blocks compute what the original blocks compute (`add_inert_experts`).

Written against transformers 5.17, where a block's `mlp` is an OlmoeSparseMoeBlock made of
`gate` (OlmoeTopKRouter, weight [64, hidden], no bias) and `experts` (OlmoeExperts, fused 3D weights).
"""
from __future__ import annotations

import contextlib
import copy
import json
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F
from torch import nn


class SecurityExpertBlock(nn.Module):
    """Replaces one block's `mlp` (an OlmoeSparseMoeBlock) and adds one routed expert to it.

    Trainable, kept in float32 and cast to the model dtype at use (as PEFT does for LoRA weights):
        router_row  [hidden]                    the 65th row of the router
        gate_up     [2 * intermediate, hidden]  the new expert's gate and up projections, stacked
        down        [hidden, intermediate]      the new expert's output projection, zero at the start
    Frozen: `block`, the original router and experts, which are called as they are.
    """

    def __init__(self, block: nn.Module, init_std: float | None = None, generator: torch.Generator | None = None):
        super().__init__()
        self.block = block
        gate, experts = block.gate, block.experts
        self.num_experts = gate.num_experts  # also the index of the new expert
        self.top_k = gate.top_k
        hidden, inter = experts.hidden_dim, experts.intermediate_dim
        device = gate.weight.device
        if init_std is None:  # same scale as the existing experts' input projections
            init_std = experts.gate_up_proj[: min(4, self.num_experts)].float().std().item()
        self.router_row = nn.Parameter(torch.zeros(hidden, device=device))  # set by calibrate_router_rows
        self.gate_up = nn.Parameter((torch.randn(2 * inter, hidden, generator=generator) * init_std).to(device))
        self.down = nn.Parameter(torch.zeros(hidden, inter, device=device))  # zero output at the start, like LoRA's B
        self.masked = False  # True: behave exactly like the original block
        self.inert = False  # True: a placeholder no token selects (add_inert_experts); neither trained nor saved
        # Set by every unmasked forward pass, all [batch, seq]:
        self.last_selected = None  # bool: the token's top-k included the new expert
        self.last_weight = None  # the new expert's routing weight (its softmax probability), 0 if unselected
        self.last_mass = None  # total routing weight of the token's k selected experts
        self.last_prob = None  # the new expert's softmax probability, selected or not
        self.last_top1 = None  # bool: the new expert has the largest weight

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.masked:
            return self.block(hidden_states)
        gate, experts = self.block.gate, self.block.experts
        batch, seq, hidden = hidden_states.shape
        h = hidden_states.reshape(-1, hidden)

        # Router: the 64 frozen logits plus the new one, one softmax over all 65, then the top k of
        # the 65. The new logit is in every token's softmax, so the router row gets gradient from
        # every token; the expert's own weights only from the tokens that select it.
        logits = F.linear(h, gate.weight)
        new_logit = F.linear(h, self.router_row.to(h.dtype).unsqueeze(0))
        probs = F.softmax(torch.cat([logits, new_logit], dim=-1), dim=-1, dtype=torch.float)
        top_p, top_i = torch.topk(probs, self.top_k, dim=-1)
        if gate.norm_topk_prob:
            top_p = top_p / top_p.sum(dim=-1, keepdim=True)
        top_w = top_p.to(h.dtype)
        is_new = top_i == self.num_experts  # [tokens, top_k]

        # Original experts through their unchanged kernel. The slot the new expert took is given
        # weight 0 and pointed at a valid expert index, which every kernel (eager, batched, grouped)
        # accepts and which contributes nothing.
        out = experts(h, top_i.masked_fill(is_new, 0), top_w.masked_fill(is_new, 0))

        # New expert, only on the tokens that selected it. Same form as the others:
        # down(act(gate(x)) * up(x)), scaled by its routing weight.
        picked = is_new.any(dim=-1)
        tokens = picked.nonzero(as_tuple=True)[0]
        if tokens.numel() > 0:
            x = h[tokens]
            g, u = F.linear(x, self.gate_up.to(x.dtype)).chunk(2, dim=-1)
            y = F.linear(experts.act_fn(g) * u, self.down.to(x.dtype))
            weight = (top_w * is_new).sum(dim=-1)[tokens]
            out = out.index_add(0, tokens, (y * weight.unsqueeze(-1)).to(out.dtype))

        # Routing statistics of this forward pass, per token (detached, float32), for logging and analysis.
        self.last_selected = picked.detach().view(batch, seq)
        self.last_weight = (top_p * is_new).sum(dim=-1).detach().view(batch, seq)  # the new expert's weight, 0 if unselected
        self.last_mass = top_p.sum(dim=-1).detach().view(batch, seq)  # total weight of the k selected experts
        self.last_prob = probs[:, -1].detach().view(batch, seq)  # the new expert's softmax probability, selected or not
        self.last_top1 = is_new[:, 0].detach().view(batch, seq)  # the new expert has the largest weight
        return out.reshape(batch, seq, hidden)


# ------------------------------------------------------------------------------------------ setup

def add_security_experts(model, layers: Iterable[int] | None = None, seed: int = 0) -> dict[int, SecurityExpertBlock]:
    """Freeze `model` and give each chosen block (default: all of them) a routed security expert."""
    model.requires_grad_(False)
    n_layers = len(model.model.layers)
    layers = list(range(n_layers)) if layers is None else sorted({int(i) for i in layers})
    generator = torch.Generator().manual_seed(seed)
    for i in layers:
        layer = model.model.layers[i]
        if isinstance(layer.mlp, SecurityExpertBlock):
            raise ValueError(f"block {i} already has a security expert")
        layer.mlp = SecurityExpertBlock(layer.mlp, generator=generator)
    model.train(model.training)  # give the new modules the model's mode
    return security_blocks(model)


def security_blocks(model, inert: bool | None = None) -> dict[int, SecurityExpertBlock]:
    """The blocks with a security expert; with `inert` given, only the inert (True) or the real (False) ones."""
    return {i: layer.mlp for i, layer in enumerate(model.model.layers)
            if isinstance(layer.mlp, SecurityExpertBlock) and (inert is None or layer.mlp.inert == inert)}


def trainable_parameters(model) -> list[nn.Parameter]:
    """The new router rows and experts: about 6.3M parameters per block, nothing else."""
    return [p for b in security_blocks(model, inert=False).values() for p in (b.router_row, b.gate_up, b.down)]


@contextlib.contextmanager
def masked_experts(model, layers: Iterable[int] | None = None):
    """Mask the new expert in the given blocks (default: all), restoring the original computation there."""
    blocks = security_blocks(model)
    chosen = list(blocks) if layers is None else [int(i) for i in layers]
    before = {i: blocks[i].masked for i in chosen}
    for i in chosen:
        blocks[i].masked = True
    try:
        yield
    finally:
        for i, was_masked in before.items():
            blocks[i].masked = was_masked


@torch.no_grad()
def calibrate_router_rows(model, batches, target_rate: float | None = None) -> dict[int, dict]:
    """Set each new router row so its expert wins a top-k slot on about `target_rate` of the tokens.

    `batches` is one (input_ids, attention_mask) pair or a list of them; their tokens are pooled.

    The default rate is top_k / num_experts (1 in 8), an existing expert's average load. The router
    has no bias, so the rate has to be set through the row itself:

        row = mean of the block's 64 router rows + offset * bias_dir

    The first term makes the new logit equal the token's mean logit, so the criterion below does not
    depend on a per-token shift of all logits (which the softmax ignores anyway). `bias_dir` is the
    ridge-regression direction whose projection of the router inputs is as close to 1 as possible,
    the nearest thing to a bias a linear router has. A token then selects the new expert when
    (its k-th best logit - its mean logit) < offset, and `offset` is found by bisection so that this
    holds for `target_rate` of the calibration tokens.

    Blocks are calibrated in order, each with the earlier new experts already active, because an
    active expert shifts the activations that later blocks see (the rescaling drift).
    """
    blocks = security_blocks(model, inert=False)
    if torch.is_tensor(batches[0]):
        batches = [batches]
    info: dict[int, dict] = {}
    with masked_experts(model, layers=list(blocks)):
        for i in sorted(blocks):
            blk, seen = blocks[i], []
            handle = blk.register_forward_pre_hook(lambda module, args: seen.append(args[0].detach()))
            try:
                for input_ids, attention_mask in batches:
                    model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            finally:
                handle.remove()
            # router inputs of the real tokens, [N, hidden]
            h = torch.cat([x[mask.bool()] for x, (_, mask) in zip(seen, batches)]).double()
            gate = blk.block.gate
            rate = gate.top_k / gate.num_experts if target_rate is None else target_rate
            w = gate.weight.double()
            kth = (h @ w.T).topk(gate.top_k, dim=-1).values[:, -1]  # the logit a newcomer has to beat
            mean_row = w.mean(dim=0)
            gram = h.T @ h
            ridge = 1e-4 * gram.diagonal().mean() * torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
            bias_dir = torch.linalg.solve(gram + ridge, h.sum(dim=0))
            proj, gap = h @ bias_dir, kth - h @ mean_row

            def rate_at(offset: float) -> float:
                return (offset * proj > gap).double().mean().item()

            lo, hi = -1.0, 1.0
            while rate_at(hi) < rate and hi < 1e4:
                hi *= 2
            while rate_at(lo) > rate and lo > -1e4:
                lo *= 2
            if not rate_at(lo) <= rate <= rate_at(hi):
                raise RuntimeError(f"block {i}: no offset gives a selection rate of {rate:.3f}; "
                                   "the router inputs have no usable common component")
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if rate_at(mid) < rate else (lo, mid)
            blk.router_row.copy_((mean_row + hi * bias_dir).to(blk.router_row.dtype))
            blk.masked = False  # later blocks are calibrated with this expert active
            info[i] = dict(target_rate=rate, offset=hi, bias_rmse=(proj - 1).pow(2).mean().sqrt().item())
    picked, total = {i: 0 for i in blocks}, 0
    for input_ids, attention_mask in batches:  # the rate actually obtained, all experts active
        model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        total += attention_mask.sum().item()
        for i, blk in blocks.items():
            picked[i] += blk.last_selected[attention_mask.bool()].sum().item()
    for i in blocks:
        info[i]["rate"] = picked[i] / total
    return info


# ------------------------------------------------------------------------------------ inert experts

INERT_MARGIN = 60.0  # logit units below the token's mean router logit; exp(-60) is 1e-26


def _original_gate(mlp: nn.Module) -> nn.Module:
    return mlp.block.gate if isinstance(mlp, SecurityExpertBlock) else mlp.gate


@torch.no_grad()
def inert_router_rows(model, batches, layers: Iterable[int], margin: float = INERT_MARGIN,
                      min_projection: float = 0.25) -> tuple[dict[int, torch.Tensor], dict[int, dict]]:
    """For each given block, a router row that keeps its expert out of every token's top k and softmax.

    The router has no bias, so the row is built like the calibrated rows (see calibrate_router_rows):

        row = mean of the block's router rows - scale * bias_dir

    bias_dir is the ridge-regression direction whose projection of the router inputs is closest to 1
    (on real OLMoE it is 1 +- 0.02 to 0.04). scale is `margin` divided by the smallest projection seen,
    so on every calibration token the new logit lies at least `margin` below the token's mean logit,
    which is itself below its k-th best logit. With the default margin the expert's softmax
    probability is below 1e-26: the block then computes what the original block computes.

    The router inputs are recorded with the given blocks behaving as the original (a security expert
    they already have is masked meanwhile) and every other block as it is. Returns the rows (float32)
    and, per block, what the row does on the calibration tokens. Raises if a block has no direction
    with a projection of at least `min_projection` on every token.
    """
    layers = sorted({int(i) for i in layers})
    if torch.is_tensor(batches[0]):
        batches = [batches]
    wrapped = security_blocks(model)
    rows: dict[int, torch.Tensor] = {}
    info: dict[int, dict] = {}
    with masked_experts(model, layers=[i for i in layers if i in wrapped]):
        for i in layers:  # one block per pass: the inputs of all 16 at once would not fit beside the model
            mlp, seen = model.model.layers[i].mlp, []
            handle = mlp.register_forward_pre_hook(lambda module, args: seen.append(args[0].detach()))
            try:
                for input_ids, attention_mask in batches:
                    model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            finally:
                handle.remove()
            chunks = [x[mask.bool()] for x, (_, mask) in zip(seen, batches)]  # real tokens, [n, hidden] each
            gate = _original_gate(mlp)
            w = gate.weight.double()
            mean_row = w.mean(dim=0)
            gram = torch.zeros(w.shape[1], w.shape[1], dtype=torch.float64, device=w.device)
            total = torch.zeros(w.shape[1], dtype=torch.float64, device=w.device)
            for x in chunks:
                x = x.double()
                gram += x.T @ x
                total += x.sum(dim=0)
            ridge = 1e-4 * gram.diagonal().mean() * torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
            bias_dir = torch.linalg.solve(gram + ridge, total)
            proj = torch.cat([x.double() @ bias_dir for x in chunks])
            lowest = proj.min().item()
            if not lowest >= min_projection:
                raise RuntimeError(f"block {i}: the bias direction projects a token to {lowest:.3f} (needs at least "
                                   f"{min_projection}); the router inputs have no usable common component")
            scale = margin / lowest
            row = mean_row - scale * bias_dir
            worst_gap, worst_logp, selected = float("-inf"), float("-inf"), 0
            for x in chunks:  # what this row does on the calibration tokens, in float64
                x = x.double()
                logits, new = x @ w.T, x @ row
                kth = logits.topk(gate.top_k, dim=-1).values[:, -1]
                worst_gap = max(worst_gap, (new - kth).max().item())
                logp = new - torch.logsumexp(torch.cat([logits, new.unsqueeze(-1)], dim=-1), dim=-1)
                worst_logp = max(worst_logp, logp.max().item())
                selected += int((new > kth).sum().item())
            rows[i] = row.float()
            info[i] = dict(tokens=int(proj.numel()), margin=margin, scale=scale,
                           bias_rmse=(proj - 1).pow(2).mean().sqrt().item(), projection_min=lowest,
                           projection_max=proj.max().item(), highest_logit_minus_kth=worst_gap,
                           highest_log_probability=worst_logp, selected=selected)
    return rows, info


@torch.no_grad()
def _set_inert(block: SecurityExpertBlock, row: torch.Tensor) -> None:
    block.router_row.copy_(row.to(block.router_row.device, block.router_row.dtype))
    block.gate_up.zero_()
    block.down.zero_()
    block.inert, block.masked = True, False


@torch.no_grad()
def add_inert_experts(model, batches, layers: Iterable[int] | None = None, margin: float = INERT_MARGIN) -> dict[int, dict]:
    """Give the given blocks (default: every block without a security expert) an inert expert.

    Afterwards every block can have one, so the model can be exported as a standard checkpoint, while
    the blocks with an inert expert still compute what the original blocks compute. A block that
    already has a security expert loses it (its weights are overwritten). Returns the statistics of
    inert_router_rows per block; check the result with check_inert_experts.
    """
    have = security_blocks(model)
    n_layers = len(model.model.layers)
    layers = [i for i in range(n_layers) if i not in have] if layers is None else sorted({int(i) for i in layers})
    if not layers:
        return {}
    rows, info = inert_router_rows(model, batches, layers, margin)
    for i in layers:
        layer = model.model.layers[i]
        if not isinstance(layer.mlp, SecurityExpertBlock):
            layer.mlp = SecurityExpertBlock(layer.mlp).train(model.training)
        _set_inert(layer.mlp, rows[i])
        for p in (layer.mlp.router_row, layer.mlp.gate_up, layer.mlp.down):
            p.requires_grad_(False)
    return info


@contextlib.contextmanager
def inert_experts(model, rows: dict[int, torch.Tensor]):
    """Temporarily replace the security experts of the given blocks by inert ones; their weights come back afterwards."""
    blocks = security_blocks(model)
    names = ("router_row", "gate_up", "down")
    saved = {i: ({name: getattr(blocks[i], name).detach().clone() for name in names}, blocks[i].inert, blocks[i].masked)
             for i in rows}
    try:
        for i, row in rows.items():
            _set_inert(blocks[i], row)
        yield
    finally:
        with torch.no_grad():
            for i, (params, was_inert, was_masked) in saved.items():
                for name, value in params.items():
                    getattr(blocks[i], name).copy_(value)
                blocks[i].inert, blocks[i].masked = was_inert, was_masked


@torch.no_grad()
def check_inert_experts(model, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                        layers: Iterable[int] | None = None) -> dict:
    """How far the model with its inert experts active is from the same model with those blocks masked.

    Masked blocks run the original computation, so this is the wiring check for inert experts. Returns
    the number of tokens on which an inert expert was selected, the largest softmax probability one
    got, and, over the next-token distributions at every real position, the largest difference of a
    probability, the mean KL divergence and the share of positions with the same most likely token.
    """
    blocks = security_blocks(model, inert=True)
    if layers is not None:
        blocks = {int(i): blocks[int(i)] for i in layers}
    real = attention_mask.bool()

    def log_probs():
        hidden = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
        return model.lm_head(hidden[real]).float().log_softmax(dim=-1)

    active = log_probs()
    selected = sum(int(b.last_selected[real].sum().item()) for b in blocks.values())
    largest = max((float(b.last_prob[real].max().item()) for b in blocks.values()), default=0.0)
    with masked_experts(model, layers=list(blocks)):
        masked = log_probs()
    diff, kl, same = 0.0, 0.0, 0
    for start in range(0, active.shape[0], 512):  # in pieces: positions x vocabulary is large
        a, m = active[start:start + 512], masked[start:start + 512]
        diff = max(diff, (a.exp() - m.exp()).abs().max().item())
        kl += (m.exp() * (m - a)).sum().item()
        same += int((a.argmax(dim=-1) == m.argmax(dim=-1)).sum().item())
    n = max(1, active.shape[0])
    return dict(layers=sorted(blocks), positions=int(active.shape[0]), selected=selected, largest_probability=largest,
                max_probability_difference=diff, kl=kl / n, top1_agreement=same / n)


# ----------------------------------------------------------------------------------- persistence

def save_security_experts(model, path: str | Path, meta: dict | None = None) -> None:
    """Save only the new parameters (about 25 MB per block in float32). Inert experts are not saved."""
    from safetensors.torch import save_file

    tensors = {}
    for i, b in security_blocks(model, inert=False).items():
        tensors[f"layers.{i}.router_row"] = b.router_row.detach().cpu().contiguous()
        tensors[f"layers.{i}.gate_up"] = b.gate_up.detach().cpu().contiguous()
        tensors[f"layers.{i}.down"] = b.down.detach().cpu().contiguous()
    save_file(tensors, str(path), metadata={"format": "pt", "secmoe": json.dumps(meta or {})})


def load_security_experts(model, path: str | Path) -> dict[int, SecurityExpertBlock]:
    """Add security experts to the blocks named in the file (if they have none yet) and load their weights."""
    from safetensors.torch import load_file

    tensors = load_file(str(path))
    layers = sorted({int(key.split(".")[1]) for key in tensors})
    missing = [i for i in layers if i not in security_blocks(model)]
    if missing:
        add_security_experts(model, missing)
    blocks = security_blocks(model)
    with torch.no_grad():
        for i in layers:
            for name in ("router_row", "gate_up", "down"):
                param = getattr(blocks[i], name)
                param.copy_(tensors[f"layers.{i}.{name}"].to(param.device, param.dtype))
    return blocks


@torch.no_grad()
def merged_state_dict(model) -> dict[str, torch.Tensor]:
    """State dict (on the CPU) of an ordinary OLMoE model with one more expert in every block.

    The new expert becomes the last slice of the fused expert weights and the new router row the
    last row of the router, which is exactly what SecurityExpertBlock computes. Blocks without a
    security expert need an inert one first (add_inert_experts).
    """
    blocks = security_blocks(model)
    n_layers = len(model.model.layers)
    if sorted(blocks) != list(range(n_layers)):
        raise ValueError("a standard checkpoint has the same number of experts in every block, but only "
                         f"blocks {sorted(blocks)} of {n_layers} have a security expert; "
                         "give the others an inert one with add_inert_experts")
    merged = {}
    for key, value in model.state_dict().items():
        value = value.cpu()
        if ".mlp." not in key:
            merged[key] = value
            continue
        prefix, rest = key.split(".mlp.", 1)
        blk = blocks[int(prefix.rsplit(".", 1)[1])]
        new = {"block.gate.weight": ("gate.weight", blk.router_row),
               "block.experts.gate_up_proj": ("experts.gate_up_proj", blk.gate_up),
               "block.experts.down_proj": ("experts.down_proj", blk.down)}
        if rest in new:
            name, extra = new[rest]
            merged[f"{prefix}.mlp.{name}"] = torch.cat([value, extra.detach().cpu().to(value.dtype).unsqueeze(0)], dim=0)
        elif rest not in ("router_row", "gate_up", "down"):
            raise KeyError(f"unexpected parameter {key}")
    return merged


def export_olmoe_checkpoint(model, out_dir: str | Path, tokenizer=None) -> Path:
    """Write a standard OLMoE checkpoint with num_experts + 1 experts, loadable by transformers and vLLM."""
    from safetensors.torch import save_file

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(merged_state_dict(model), str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    config = copy.deepcopy(model.config)
    config.num_experts = model.config.num_experts + 1
    config.save_pretrained(out_dir)
    model.generation_config.save_pretrained(out_dir)
    if tokenizer is not None:
        tokenizer.save_pretrained(out_dir)
    return out_dir
