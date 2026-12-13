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

Three variants train more of the model, for comparison (docs/training.md, "Unfreezing more"). In all of them a
masked block is still the original block.

    unfreeze_router_rows(model)                         # also the 64 original router rows, as an added delta
    add_security_experts(model, replace={7: 12, ...})   # add nothing: retrain an existing expert and its row
    add_security_experts(model, extra={7: [12, 40, 3], ...})   # the added expert, and beside it these existing
                                                               # experts retrained in place, each with its row

Two controls train less, to ask whether the routing does the work (docs/training.md, "Routing controls"):

    set_trained_parts(model, row=False)      # the new row stays as calibrated, only the expert trains
    set_trained_parts(model, expert=False)   # only the new row trains, the expert keeps its zero output

A third control takes the routing away altogether: add_security_experts(model, always_on=True) adds an expert that
no router row selects. Every token passes through it with weight 1, beside the block's own experts, whose routing is
left as it is (the "shared expert" of hybrid MoE models). Such a model is not a standard OLMoE checkpoint, whose
mixing weights are softmax shares, so it is stored as a pointer directory: the name of the base model and the file
of the trained experts (export_pointer_checkpoint, load_pointer_checkpoint).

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
    """Replaces one block's `mlp` (an OlmoeSparseMoeBlock) and gives it one trainable routed expert.

    Trainable, kept in float32 and cast to the model dtype at use (as PEFT does for LoRA weights):
        router_row  [hidden]                    the expert's row of the router
        gate_up     [2 * intermediate, hidden]  the expert's gate and up projections, stacked
        down        [hidden, intermediate]      the expert's output projection
    Frozen: `block`, the original router and experts, which are called as they are.

    Two kinds. By default the expert is added: it is expert number `num_experts`, its output projection starts
    at zero and its row is set by calibrate_router_rows. With `replace=e` nothing is added: the trainable expert
    stands in for the existing expert e and starts as a copy of it, row and weights, so the block computes what
    the original block computes until training moves it (the "retrain an old expert" comparison).

    `router_delta` [num_experts, hidden] is None unless unfreeze_router_rows was called: what training has added
    to the original router rows. The rows themselves are never written, so a masked block is the original block
    in every case.

    `extra` names existing experts that train too, beside an added expert ("unfreeze more experts"): the block keeps
    trainable copies of their rows and weights, `extra_rows` [n, hidden], `extra_gate_up` [n, 2 * intermediate, hidden]
    and `extra_down` [n, hidden, intermediate], which take those experts' places among the logits and in the sum. As
    copies they change nothing, so the block starts as the block with the added expert alone. The frozen originals
    are not written. Without `extra` none of these parameters exists and the block is what it was before.

    `train_row` and `train_expert` say which of the trainable expert's parts train (both by default); set them with
    set_trained_parts. They do not change what the block computes, only what trainable_parameters returns.

    `always_on=True` is the control without routing: the block computes what the original block computes and adds
    the new expert's output on every token with weight 1. The router is not asked and the existing experts keep the
    weights and the top-k places they have. `router_row` then exists for the file format only: it stays zero and
    does not train.
    """

    def __init__(self, block: nn.Module, init_std: float | None = None, generator: torch.Generator | None = None,
                 replace: int | None = None, extra: Iterable[int] | None = None, always_on: bool = False):
        super().__init__()
        self.block = block
        self.always_on = bool(always_on)
        gate, experts = block.gate, block.experts
        self.num_experts = gate.num_experts  # also the index of an added expert
        self.top_k = gate.top_k
        hidden, inter = experts.hidden_dim, experts.intermediate_dim
        device = gate.weight.device
        if replace is not None and not 0 <= int(replace) < self.num_experts:
            raise ValueError(f"replace={replace}: the block has experts 0 to {self.num_experts - 1}")
        self.replace = None if replace is None else int(replace)
        self.extra = tuple(dict.fromkeys(int(e) for e in (extra or ())))  # in the order given, each once
        if self.extra and self.replace is not None:
            raise ValueError("extra old experts go beside an added expert, not beside a retrained one")
        if self.always_on and (self.replace is not None or self.extra):
            raise ValueError("an always-on expert is an added expert of its own: not with replace or extra")
        if not all(0 <= e < self.num_experts for e in self.extra):
            raise ValueError(f"extra={list(self.extra)}: the block has experts 0 to {self.num_experts - 1}")
        if self.replace is None:
            if init_std is None:  # same scale as the existing experts' input projections
                init_std = experts.gate_up_proj[: min(4, self.num_experts)].float().std().item()
            self.router_row = nn.Parameter(torch.zeros(hidden, device=device))  # set by calibrate_router_rows
            self.gate_up = nn.Parameter((torch.randn(2 * inter, hidden, generator=generator) * init_std).to(device))
            self.down = nn.Parameter(torch.zeros(hidden, inter, device=device))  # zero output at the start, like LoRA's B
        else:  # a copy of the existing expert: the block starts as the original one
            self.router_row = nn.Parameter(gate.weight[self.replace].detach().float().clone())
            self.gate_up = nn.Parameter(experts.gate_up_proj[self.replace].detach().float().clone())
            self.down = nn.Parameter(experts.down_proj[self.replace].detach().float().clone())
        self.register_parameter("router_delta", None)  # see unfreeze_router_rows
        if self.extra:  # copies of the old experts that train too: the block starts as the one without them
            index = torch.tensor(self.extra, device=device)
            self.register_buffer("extra_index", index, persistent=False)
            self.extra_rows = nn.Parameter(gate.weight[index].detach().float().clone())
            self.extra_gate_up = nn.Parameter(experts.gate_up_proj[index].detach().float().clone())
            self.extra_down = nn.Parameter(experts.down_proj[index].detach().float().clone())
        else:
            self.register_buffer("extra_index", None, persistent=False)
            for name in ("extra_rows", "extra_gate_up", "extra_down"):
                self.register_parameter(name, None)
        self.last_extra_selected = None  # bool [n, batch, seq]: the token's top-k included that retrained old expert
        self.masked = False  # True: behave exactly like the original block
        self.inert = False  # True: a placeholder no token selects (add_inert_experts); neither trained nor saved
        self.train_row = True  # False: the router row stays as it is (set_trained_parts)
        self.train_expert = True  # False: gate_up and down stay as they are (set_trained_parts)
        if self.always_on:  # no row is used: nothing to train there
            self.train_row = False
            self.router_row.requires_grad_(False)
        # Set by every unmasked forward pass, all [batch, seq]:
        self.last_selected = None  # bool: the token's top-k included the new expert
        self.last_weight = None  # the new expert's routing weight (its softmax probability), 0 if unselected
        self.last_mass = None  # total routing weight of the token's k selected experts
        self.last_prob = None  # the new expert's softmax probability, selected or not
        self.last_top1 = None  # bool: the new expert has the largest weight

    @property
    def slot(self) -> int:
        """The trainable expert's place among the router's logits: after the others if added, else the place it took."""
        return self.num_experts if self.replace is None else self.replace

    def _forward_always_on(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """The original block as it is, plus the new expert on every token with weight 1."""
        experts = self.block.experts
        batch, seq, hidden = hidden_states.shape
        out = self.block(hidden_states)
        h = hidden_states.reshape(-1, hidden)
        g, u = F.linear(h, self.gate_up.to(h.dtype)).chunk(2, dim=-1)
        y = F.linear(experts.act_fn(g) * u, self.down.to(h.dtype))
        out = out + y.reshape(batch, seq, hidden).to(out.dtype)
        # The statistics the routed kind sets, with the values an expert has that every token uses.
        self.last_selected = torch.ones(batch, seq, dtype=torch.bool, device=h.device)
        self.last_weight = torch.ones(batch, seq, device=h.device)
        self.last_mass = torch.ones(batch, seq, device=h.device)  # not a routing weight here: the router is not asked
        self.last_prob = torch.ones(batch, seq, device=h.device)
        self.last_top1 = torch.zeros(batch, seq, dtype=torch.bool, device=h.device)
        return out

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.masked:
            return self.block(hidden_states)
        if self.always_on:
            return self._forward_always_on(hidden_states)
        gate, experts = self.block.gate, self.block.experts
        batch, seq, hidden = hidden_states.shape
        h = hidden_states.reshape(-1, hidden)

        # Router: the 64 frozen logits plus the new one, one softmax over all 65, then the top k of
        # the 65. The new logit is in every token's softmax, so the router row gets gradient from
        # every token; the expert's own weights only from the tokens that select it.
        logits = F.linear(h, gate.weight)
        if self.router_delta is not None:  # the original rows as training has moved them
            logits = logits + F.linear(h, self.router_delta.to(h.dtype))
        if self.extra:  # each retrained old expert keeps its place among the 64, with its own row
            logits = logits.index_copy(1, self.extra_index, F.linear(h, self.extra_rows.to(h.dtype)))
        new_logit = F.linear(h, self.router_row.to(h.dtype).unsqueeze(0))
        if self.replace is None:
            logits = torch.cat([logits, new_logit], dim=-1)
        else:  # the retrained expert keeps its place among the 64, with its own row
            logits = torch.cat([logits[:, :self.replace], new_logit, logits[:, self.replace + 1:]], dim=-1)
        probs = F.softmax(logits, dim=-1, dtype=torch.float)
        top_p, top_i = torch.topk(probs, self.top_k, dim=-1)
        if gate.norm_topk_prob:
            top_p = top_p / top_p.sum(dim=-1, keepdim=True)
        top_w = top_p.to(h.dtype)
        is_new = top_i == self.slot  # [tokens, top_k]
        taken = is_new  # the slots the frozen kernel must not serve
        if self.extra:
            is_extra = [top_i == e for e in self.extra]
            for mask in is_extra:
                taken = taken | mask

        # Original experts through their unchanged kernel. The slot the new expert took is given
        # weight 0 and pointed at a valid expert index, which every kernel (eager, batched, grouped)
        # accepts and which contributes nothing. The same for the slots of retrained old experts.
        out = experts(h, top_i.masked_fill(taken, 0), top_w.masked_fill(taken, 0))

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

        if self.extra:  # the retrained old experts, each on the tokens that selected it, in the same form
            for j, mask in enumerate(is_extra):
                tokens_j = mask.any(dim=-1).nonzero(as_tuple=True)[0]
                if tokens_j.numel() > 0:
                    x_j = h[tokens_j]
                    g_j, u_j = F.linear(x_j, self.extra_gate_up[j].to(x_j.dtype)).chunk(2, dim=-1)
                    y_j = F.linear(experts.act_fn(g_j) * u_j, self.extra_down[j].to(x_j.dtype))
                    weight_j = (top_w * mask).sum(dim=-1)[tokens_j]
                    out = out.index_add(0, tokens_j, (y_j * weight_j.unsqueeze(-1)).to(out.dtype))
            self.last_extra_selected = torch.stack([mask.any(dim=-1) for mask in is_extra]).detach().view(len(self.extra), batch, seq)

        # Routing statistics of this forward pass, per token (detached, float32), for logging and analysis.
        self.last_selected = picked.detach().view(batch, seq)
        self.last_weight = (top_p * is_new).sum(dim=-1).detach().view(batch, seq)  # the new expert's weight, 0 if unselected
        self.last_mass = top_p.sum(dim=-1).detach().view(batch, seq)  # total weight of the k selected experts
        self.last_prob = probs[:, self.slot].detach().view(batch, seq)  # the new expert's softmax probability, selected or not
        self.last_top1 = is_new[:, 0].detach().view(batch, seq)  # the new expert has the largest weight
        return out.reshape(batch, seq, hidden)


# ------------------------------------------------------------------------------------------ setup

def add_security_experts(model, layers: Iterable[int] | None = None, seed: int = 0,
                         replace: dict[int, int] | None = None,
                         extra: dict[int, Iterable[int]] | None = None,
                         always_on: bool = False) -> dict[int, SecurityExpertBlock]:
    """Freeze `model` and give each chosen block (default: all of them) a routed security expert.

    `replace` maps a block to one of its existing experts: in those blocks no expert is added, the trainable
    expert stands in for that one and starts as a copy of it. With `replace` and no `layers`, the blocks are the
    ones `replace` names.

    `extra` maps a block to existing experts that train beside the block's added expert, as copies in their places
    (see SecurityExpertBlock). The added experts start as they do without it, seed for seed.

    `always_on=True` gives the chosen blocks an expert that every token uses with weight 1, with no router row (the
    control without routing). Its weights start as a routed expert's do, seed for seed, so the model computes exactly
    what it computed before the call. Not with `replace` or `extra`.
    """
    model.requires_grad_(False)
    n_layers = len(model.model.layers)
    replace = {int(i): int(e) for i, e in (replace or {}).items()}
    extra = {int(i): [int(e) for e in experts] for i, experts in (extra or {}).items()}
    if layers is None:
        layers = sorted(replace) if replace else list(range(n_layers))
    else:
        layers = sorted({int(i) for i in layers})
    if set(replace) - set(layers):
        raise ValueError(f"replace names blocks {sorted(set(replace) - set(layers))} that are not among the chosen ones")
    if set(extra) - set(layers):
        raise ValueError(f"extra names blocks {sorted(set(extra) - set(layers))} that are not among the chosen ones")
    if set(extra) & set(replace):
        raise ValueError(f"blocks {sorted(set(extra) & set(replace))} are in both replace and extra")
    if always_on and (replace or extra):
        raise ValueError("always-on experts are added experts of their own: not with replace or extra")
    generator = torch.Generator().manual_seed(seed)
    for i in layers:
        layer = model.model.layers[i]
        if isinstance(layer.mlp, SecurityExpertBlock):
            raise ValueError(f"block {i} already has a security expert")
        layer.mlp = SecurityExpertBlock(layer.mlp, generator=generator, replace=replace.get(i), extra=extra.get(i),
                                        always_on=always_on)
    model.train(model.training)  # give the new modules the model's mode
    return security_blocks(model)


def security_blocks(model, inert: bool | None = None) -> dict[int, SecurityExpertBlock]:
    """The blocks with a security expert; with `inert` given, only the inert (True) or the real (False) ones."""
    return {i: layer.mlp for i, layer in enumerate(model.model.layers)
            if isinstance(layer.mlp, SecurityExpertBlock) and (inert is None or layer.mlp.inert == inert)}


def trainable_parameters(model) -> list[nn.Parameter]:
    """The trainable router rows and experts, about 6.3M parameters per block, and where unfreeze_router_rows was
    called the delta on the original router rows. Nothing else. A part that set_trained_parts switched off is left out."""
    out = []
    for b in security_blocks(model, inert=False).values():
        if b.train_row:
            out.append(b.router_row)
        if b.train_expert:
            out += [b.gate_up, b.down]
        if b.router_delta is not None:
            out.append(b.router_delta)
        if b.extra:
            out += [b.extra_rows, b.extra_gate_up, b.extra_down]
    return out


def set_trained_parts(model, row: bool = True, expert: bool = True,
                      layers: Iterable[int] | None = None) -> dict[int, SecurityExpertBlock]:
    """Choose which parts of the added experts train in the given blocks (default: all that are not inert).

    Two controls for the question whether the routing does the work (docs/training.md, "Routing controls"):

        set_trained_parts(model, row=False)     # the row stays where calibrate_router_rows put it: the expert trains,
                                                # the router never learns which tokens to send to it
        set_trained_parts(model, expert=False)  # the router row alone: the added expert keeps its zero output, so
                                                # the row can only take routing weight and a top-k slot from the others

    Call it after calibrate_router_rows. What the model computes is not changed by the call. Only blocks with a plain
    added expert are accepted: a retrained old expert (`replace`), old experts beside the added one (`extra`) and
    moved original rows (`router_delta`) are other comparisons. Returns the blocks it set.
    """
    if not (row or expert):
        raise ValueError("nothing would train: keep the router row, the expert, or both")
    blocks = security_blocks(model, inert=False)
    chosen = sorted(blocks) if layers is None else sorted({int(i) for i in layers})
    missing = [i for i in chosen if i not in blocks]
    if missing or not chosen:
        raise ValueError(f"blocks {missing} have no security expert that trains" if missing
                         else "the model has no security expert that trains")
    on = [i for i in chosen if blocks[i].always_on]
    if on:
        raise ValueError(f"blocks {on} have an always-on expert: it has no router row, and its weights are what trains")
    other = [i for i in chosen if blocks[i].replace is not None or blocks[i].extra or blocks[i].router_delta is not None]
    if other and not (row and expert):
        raise ValueError(f"blocks {other} retrain existing experts or router rows: the row and the expert of the added "
                         "expert train together there")
    for i in chosen:
        b = blocks[i]
        b.train_row, b.train_expert = bool(row), bool(expert)
        b.router_row.requires_grad_(b.train_row)
        b.gate_up.requires_grad_(b.train_expert)
        b.down.requires_grad_(b.train_expert)
    return {i: blocks[i] for i in chosen}


def unfreeze_router_rows(model, layers: Iterable[int] | None = None) -> dict[int, nn.Parameter]:
    """Let training move the original router rows of the given security blocks (default: all that are not inert).

    The rows are not written. Each block gets `router_delta`, zeros in the shape of its router, which is added to
    the frozen rows at use, so the model computes what it computed before the call, and masking a block still
    restores the original computation exactly. Returns the new parameters by block.
    """
    blocks = security_blocks(model, inert=False)
    chosen = sorted(blocks) if layers is None else sorted({int(i) for i in layers})
    on = [i for i in chosen if i in blocks and blocks[i].always_on]
    if on:
        raise ValueError(f"blocks {on} have an always-on expert: their router is left as it is")
    out = {}
    for i in chosen:
        block = blocks[i]
        if block.router_delta is None:
            weight = block.block.gate.weight
            block.router_delta = nn.Parameter(torch.zeros(weight.shape, device=weight.device, dtype=torch.float32))
        out[i] = block.router_delta
    return out


@torch.no_grad()
def expert_selection_counts(model, batches) -> tuple[torch.Tensor, int]:
    """How often each original expert is among a token's top k, per block, over the tokens the batches mark.

    `batches` is a list of (input_ids, attention_mask, token_mask), the mask True on the tokens to count. Run it
    on the original model, or with every security expert masked: it reads the router inputs the model produces as
    it is. Returns the counts, [layers, num_experts] on the CPU, and the number of marked tokens.
    """
    layers = list(model.model.layers)
    counts, total = None, 0
    for input_ids, attention_mask, token_mask in batches:
        seen, hooks = {}, []
        for i, layer in enumerate(layers):
            hooks.append(layer.mlp.register_forward_pre_hook(lambda module, args, i=i: seen.__setitem__(i, args[0].detach())))
        try:
            model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        finally:
            for hook in hooks:
                hook.remove()
        keep = token_mask.bool() & attention_mask.bool()
        total += int(keep.sum().item())
        for i, layer in enumerate(layers):
            gate = _original_gate(layer.mlp)
            if counts is None:
                counts = torch.zeros(len(layers), gate.num_experts, dtype=torch.float64)
            h = seen[i][keep]
            if h.shape[0]:
                top = F.linear(h, gate.weight).float().topk(gate.top_k, dim=-1).indices.reshape(-1)
                counts[i] += torch.bincount(top.cpu(), minlength=gate.num_experts).double()
    if counts is None:
        raise ValueError("no batches")
    return counts, total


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
    if any(b.replace is not None for b in blocks.values()):
        raise ValueError("a retrained expert keeps the router row it has; only added experts are calibrated")
    if any(b.always_on for b in blocks.values()):
        raise ValueError("an always-on expert has no router row to calibrate")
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
    if block.extra:
        raise ValueError("a block with retrained old experts cannot be made inert: they would stay active")
    if block.always_on:
        raise ValueError("an always-on expert cannot be made inert through its router row: mask the block instead")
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


@torch.no_grad()
def check_copied_experts(model, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> dict[int, dict]:
    """The wiring check for blocks whose trainable expert stands in for an old one (`replace`), block by block.

    The parameters must still be the copies. Each such block gets the input it has in this batch (recorded in a
    pass with the blocks masked) and computes its output twice: as the original block and with the copy. The
    two are the same sum in a different order, so in float32 they agree to rounding, about 1e-6 of the largest
    output. In the model's own bfloat16 they do not: a sum of eight terms rounded to eight bits after every
    addition depends on its order, and that difference then runs through the blocks above. So the test of the
    wiring is `difference` (float32, a twin of the block), and `difference_model_dtype` and the drift of the whole
    model are only how large the rounding is.

    Per block: `difference` and `difference_model_dtype` are the largest absolute difference of an output over
    the real tokens, relative to the largest absolute output, and `selected` is the share of real tokens that
    use the copy.

    Blocks with old experts retrained beside an added one (`extra`) are checked the same way against the block
    with the added expert alone, which is what they must compute while the copies are untouched; `expert` and
    `selected` are then lists, one entry per copy.
    """
    blocks = {i: b for i, b in security_blocks(model).items() if b.replace is not None or b.extra}
    inputs: dict[int, torch.Tensor] = {}
    hooks = [b.register_forward_pre_hook(lambda _module, args, i=i: inputs.__setitem__(i, args[0].detach()))
             for i, b in blocks.items()]
    try:
        with masked_experts(model, layers=list(blocks)):
            model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    real = attention_mask.bool()

    def relative(reference: torch.Tensor, other: torch.Tensor) -> float:
        reference, other = reference.float()[real], other.float()[real]
        return ((reference - other).abs().max() / reference.abs().max().clamp_min(1e-30)).item()

    out = {}
    names = ("router_row", "gate_up", "down")
    for i, b in blocks.items():
        h = inputs.pop(i)
        if b.extra:
            quiet = torch.Generator().manual_seed(0)  # the twins' own start values are overwritten: no draw from the global generator
            plain = SecurityExpertBlock(b.block, init_std=0.0, generator=quiet)  # the added expert alone, in the model's precision
            for name in names:
                getattr(plain, name).copy_(getattr(b, name))
            was_masked, b.masked = b.masked, False
            try:
                in_model_dtype = relative(plain(h), b(h))
            finally:
                b.masked = was_masked
            original = copy.deepcopy(b.block).float()
            plain = SecurityExpertBlock(original, init_std=0.0, generator=quiet)
            twin = SecurityExpertBlock(original, init_std=0.0, generator=quiet, extra=b.extra)
            for name in names:
                getattr(plain, name).copy_(getattr(b, name))
                getattr(twin, name).copy_(getattr(b, name))
            for name in ("extra_rows", "extra_gate_up", "extra_down"):
                getattr(twin, name).copy_(getattr(b, name))
            difference = relative(plain(h.float()), twin(h.float()))
            out[i] = dict(expert=list(b.extra), difference=difference, difference_model_dtype=in_model_dtype,
                          selected=[twin.last_extra_selected[j][real].float().mean().item() for j in range(len(b.extra))])
            del original, plain, twin
            continue
        was_masked, b.masked = b.masked, False
        try:
            in_model_dtype = relative(b.block(h), b(h))
        finally:
            b.masked = was_masked
        original = copy.deepcopy(b.block).float()
        twin = SecurityExpertBlock(original, replace=b.replace)
        for name in names:
            getattr(twin, name).copy_(getattr(b, name))
        out[i] = dict(expert=b.replace, difference=relative(original(h.float()), twin(h.float())), difference_model_dtype=in_model_dtype,
                      selected=twin.last_selected[real].float().mean().item())
        del original, twin
    if input_ids.is_cuda:
        torch.cuda.empty_cache()
    return out


# ----------------------------------------------------------------------------------- persistence

def save_security_experts(model, path: str | Path, meta: dict | None = None) -> None:
    """Save only the trained parameters (about 25 MB per block in float32). Inert experts are not saved.

    The file also says which existing expert each retrained expert stands in for, so that it loads as that kind."""
    from safetensors.torch import save_file

    tensors, replaced, extras, on = {}, {}, {}, []
    for i, b in security_blocks(model, inert=False).items():
        if b.always_on:
            on.append(i)
        tensors[f"layers.{i}.router_row"] = b.router_row.detach().cpu().contiguous()
        tensors[f"layers.{i}.gate_up"] = b.gate_up.detach().cpu().contiguous()
        tensors[f"layers.{i}.down"] = b.down.detach().cpu().contiguous()
        if b.router_delta is not None:
            tensors[f"layers.{i}.router_delta"] = b.router_delta.detach().cpu().contiguous()
        if b.replace is not None:
            replaced[str(i)] = b.replace
        if b.extra:
            for name in ("extra_rows", "extra_gate_up", "extra_down"):
                tensors[f"layers.{i}.{name}"] = getattr(b, name).detach().cpu().contiguous()
            extras[str(i)] = list(b.extra)
    metadata = {"format": "pt", "secmoe": json.dumps(meta or {}), "secmoe_replace": json.dumps(replaced)}
    if extras:  # which existing experts train beside the added one; a file without them is what it always was
        metadata["secmoe_extra"] = json.dumps(extras)
    if on:  # the blocks whose expert is always on; a file without them is what it always was
        metadata["secmoe_always_on"] = json.dumps(on)
    save_file(tensors, str(path), metadata=metadata)


def load_security_experts(model, path: str | Path) -> dict[int, SecurityExpertBlock]:
    """Add security experts to the blocks named in the file (if they have none yet) and load their weights."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(str(path), framework="pt") as f:
        metadata = f.metadata() or {}
        replaced = {int(i): int(e) for i, e in json.loads(metadata.get("secmoe_replace", "{}")).items()}
        extras = {int(i): [int(e) for e in experts] for i, experts in json.loads(metadata.get("secmoe_extra", "{}")).items()}
        on = {int(i) for i in json.loads(metadata.get("secmoe_always_on", "[]"))}
    tensors = load_file(str(path))
    layers = sorted({int(key.split(".")[1]) for key in tensors})
    have = security_blocks(model)
    for i in layers:
        if i in have and have[i].replace != replaced.get(i):
            raise ValueError(f"block {i}: the file's expert stands in for expert {replaced.get(i)}, the model's for {have[i].replace}")
        if i in have and list(have[i].extra) != extras.get(i, []):
            raise ValueError(f"block {i}: the file retrains the old experts {extras.get(i, [])}, the model {list(have[i].extra)}")
        if i in have and have[i].always_on != (i in on):
            raise ValueError(f"block {i}: the file's expert is {'always on' if i in on else 'routed'}, the model's is not")
    missing = [i for i in layers if i not in have]
    routed = [i for i in missing if i not in on]
    if routed:
        add_security_experts(model, routed, replace={i: replaced[i] for i in routed if i in replaced},
                             extra={i: extras[i] for i in routed if i in extras})
    if [i for i in missing if i in on]:
        add_security_experts(model, [i for i in missing if i in on], always_on=True)
    blocks = security_blocks(model)
    unfreeze_router_rows(model, [i for i in layers if f"layers.{i}.router_delta" in tensors])
    with torch.no_grad():
        for i in layers:
            for name in ("router_row", "gate_up", "down", "router_delta", "extra_rows", "extra_gate_up", "extra_down"):
                if f"layers.{i}.{name}" in tensors:
                    param = getattr(blocks[i], name)
                    param.copy_(tensors[f"layers.{i}.{name}"].to(param.device, param.dtype))
    return blocks


@torch.no_grad()
def merged_state_dict(model) -> dict[str, torch.Tensor]:
    """State dict (on the CPU) of an ordinary OLMoE model that computes what this one computes.

    Added experts: one more expert in every block. The new expert becomes the last slice of the fused expert
    weights and the new router row the last row of the router, which is exactly what SecurityExpertBlock computes.
    Blocks without a security expert need an inert one first (add_inert_experts).

    Retrained experts (`replace`): the same number of experts. The retrained expert's weights and row take the
    place of the expert it stands in for, and blocks without one stay as they are.

    A delta on the original router rows (unfreeze_router_rows) is added into the rows.

    Old experts retrained beside an added expert (`extra`): their weights and rows take the places of the experts
    they are copies of, and the added expert follows as the last one.
    """
    blocks = security_blocks(model)
    n_layers = len(model.model.layers)
    if any(b.always_on for b in blocks.values()):
        raise ValueError("an always-on expert has no place in a standard checkpoint, whose mixing weights are softmax "
                         "shares: store the model with export_pointer_checkpoint")
    kinds = {b.replace is None for b in blocks.values()}
    if len(kinds) > 1:
        raise ValueError("added and retrained experts cannot be written into one standard checkpoint")
    added = kinds != {False}
    if added and sorted(blocks) != list(range(n_layers)):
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
        blk = blocks.get(int(prefix.rsplit(".", 1)[1]))
        if blk is None:  # a block nobody touched (possible with retrained experts only)
            merged[key] = value
            continue
        new = {"block.gate.weight": ("gate.weight", blk.router_row),
               "block.experts.gate_up_proj": ("experts.gate_up_proj", blk.gate_up),
               "block.experts.down_proj": ("experts.down_proj", blk.down)}
        if rest in new:
            name, extra = new[rest]
            extra = extra.detach().cpu().to(value.dtype)
            if rest == "block.gate.weight" and blk.router_delta is not None:
                value = (value.float() + blk.router_delta.detach().cpu().float()).to(value.dtype)
            if blk.extra:  # the retrained old experts, in the places of the ones they are copies of
                old = {"block.gate.weight": blk.extra_rows, "block.experts.gate_up_proj": blk.extra_gate_up,
                       "block.experts.down_proj": blk.extra_down}[rest]
                value = value.clone()
                value[list(blk.extra)] = old.detach().cpu().to(value.dtype)
            if blk.replace is None:
                merged[f"{prefix}.mlp.{name}"] = torch.cat([value, extra.unsqueeze(0)], dim=0)
            else:
                value = value.clone()
                value[blk.replace] = extra
                merged[f"{prefix}.mlp.{name}"] = value
        elif rest not in ("router_row", "gate_up", "down", "router_delta", "extra_rows", "extra_gate_up", "extra_down"):
            raise KeyError(f"unexpected parameter {key}")
    return merged


def export_olmoe_checkpoint(model, out_dir: str | Path, tokenizer=None) -> Path:
    """Write a standard OLMoE checkpoint, loadable by transformers and vLLM: with num_experts + 1 experts for added
    experts, with num_experts for retrained ones."""
    from safetensors.torch import save_file

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(merged_state_dict(model), str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    config = copy.deepcopy(model.config)
    config.num_experts = model.config.num_experts + (1 if all(b.replace is None for b in security_blocks(model).values()) else 0)
    config.save_pretrained(out_dir)
    model.generation_config.save_pretrained(out_dir)
    if tokenizer is not None:
        tokenizer.save_pretrained(out_dir)
    return out_dir


# ------------------------------------------------------------------------------- pointer checkpoints

POINTER_FILE = "secmoe_pointer.json"   # in a directory that stands for a model that is no standard checkpoint


def export_pointer_checkpoint(model, out_dir: str | Path, expert_file: str | Path, base: str) -> Path:
    """Write a directory that stands for `base` with the security experts of `expert_file`, for models that cannot be
    a standard checkpoint (always-on experts). It holds a copy of the expert file, the base model's config (so that
    scripts that look for a checkpoint's config.json find one) and POINTER_FILE, which names both. It holds no
    model weights: vLLM cannot load it, load_pointer_checkpoint can, and the hf generation backend does so."""
    import shutil

    out_dir, expert_file = Path(out_dir), Path(expert_file)
    out_dir.mkdir(parents=True, exist_ok=True)
    if expert_file.resolve() != (out_dir / expert_file.name).resolve():
        shutil.copyfile(expert_file, out_dir / expert_file.name)
    blocks = security_blocks(model, inert=False)
    pointer = dict(base=str(base), experts=expert_file.name, layers=sorted(blocks),
                   always_on=sorted(i for i, b in blocks.items() if b.always_on))
    (out_dir / POINTER_FILE).write_text(json.dumps(pointer, indent=2))
    copy.deepcopy(model.config).save_pretrained(out_dir)
    return out_dir


def is_pointer_checkpoint(path: str | Path) -> bool:
    return (Path(path) / POINTER_FILE).is_file()


def load_pointer_checkpoint(path: str | Path, dtype=None, experts_implementation: str | None = "grouped_mm", loader=None):
    """The model a pointer directory stands for: its base model with the experts of its file, in eval mode, on the CPU
    (move it afterwards). `loader(base)` replaces the loading of the base model (tests)."""
    from transformers import AutoModelForCausalLM

    path = Path(path)
    pointer = json.loads((path / POINTER_FILE).read_text())
    if loader is not None:
        model = loader(pointer["base"])
    else:
        kwargs = {} if dtype is None else dict(dtype=dtype)
        try:
            model = AutoModelForCausalLM.from_pretrained(pointer["base"], experts_implementation=experts_implementation, **kwargs)
        except (TypeError, ValueError):  # a transformers build without that option
            model = AutoModelForCausalLM.from_pretrained(pointer["base"], **kwargs)
    load_security_experts(model, path / pointer["experts"])
    return model.eval()
