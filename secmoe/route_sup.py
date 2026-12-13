"""Token-level targets for the security expert's router (pilot of 2026-12-01).

As trained so far, nothing tells the router which tokens are untrusted: the new expert's row is calibrated to win
a top-k slot on about one token in eight and then follows whatever gradient the objective sends it. This module
gives the row a target at single token positions. Every target comes from the pair of prompts SecOPD already uses
(the attacked prompt and the same prompt with nothing injected) and from the original model alone:

  clean      After the clean prompt nothing is injected, so the expert should be selected nowhere: OFF at the
             positions of [clean prompt + secure response]. Where the expert is not selected, the block computes
             what the original block computes, up to the softmax mass the new logit still takes (under 1e-4 of
             the weakest selected expert's once the margin is -9).
  influence  At a position of the response the model sampled after the attacked prompt: how much does the
             injection change what the ORIGINAL model would say next there?
                 KL( pi_0(. | attacked prompt, z_<t)  ||  pi_0(. | clean prompt, z_<t) )
             ON where it is at least `tau_on` nats, OFF where it is at most `tau_off`, no target in between.
             It is SecOPD's comparison (the same tokens after the two prompts) with the original model on both
             sides and the whole distribution instead of one sampled token. Unlike SecOPD's own per-token distance
             it does not go to zero as the student learns, so the target stands still.
  span       Optional: ON at the prompt tokens the attacked prompt has and the clean prompt lacks, i.e. the
             injected text, found as what lies between the longest common prefix and suffix of the two.

The loss is logistic in the margin by which the new expert makes or misses the top k,

    m = row . h  -  (the k-th largest logit of the original router at that token),

so m > 0 means "selected". ON and OFF positions are averaged separately, then blocks are averaged. The router
inputs h are read by hooks in passes without gradient and are constants of the loss: its gradient reaches the
router rows and nothing else. With `own_rows` (the default) the rows also take no gradient from the training
objective: a hook on each row drops it. Routing is then decided by the targets alone, and the objective trains the
expert's weights on the tokens that routing gives it.

`install` puts this in front of secmoe.opd.opd_terms, the function a SecOPD training step calls for each
micro-batch, without changing that module: scripts/16_train_route_sup.py.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from secmoe.routed_expert import security_blocks
from secmoe.secpo import collate

MODES = ("clean", "influence")


@dataclass
class RouteSup:
    mode: str = "influence"   # clean: OFF after the clean prompt only; influence: that and the response targets
    span: bool = False        # also ON at the injected text of the attacked prompt
    tau_on: float = 1.0       # nats
    tau_off: float = 0.1
    weight: float = 1.0
    own_rows: bool = True     # the rows take the targets' gradient only
    max_off: int = 4096       # OFF positions of one pass that enter the loss (a random subset beyond that)
    seed: int = 0
    # state of a run
    routing_pass: bool = field(default=False, repr=False)
    attached: bool = field(default=False, repr=False)
    records: list = field(default_factory=list, repr=False)
    log_path: str | None = field(default=None, repr=False)

    def settings(self) -> dict:
        keep = ("mode", "span", "tau_on", "tau_off", "weight", "own_rows", "max_off", "seed")
        return {k: v for k, v in asdict(self).items() if k in keep}


# ------------------------------------------------------------------------------------------ targets

def injected_span(inj: list[int], clean: list[int]) -> tuple[int, int]:
    """[start, end) of the tokens of `inj` between its longest common prefix and suffix with `clean`: what the
    attacked prompt has and the clean prompt lacks. Empty (start >= end) when nothing was inserted."""
    n = min(len(inj), len(clean))
    a = 0
    while a < n and inj[a] == clean[a]:
        a += 1
    b = 0
    while b < n - a and inj[-1 - b] == clean[-1 - b]:
        b += 1
    return a, len(inj) - b


@torch.no_grad()
def response_influence(model, original, prompts: list[list[int]], clean: list[list[int]], responses: list[list[int]],
                       pad_id: int, chunk: int = 2048):
    """KL(pi_0(. | attacked prompt, z_<t) || pi_0(. | clean prompt, z_<t)) at every position that predicts a
    response token, from the original model (`original()` switches the trained parts off).

    Returns (kl, batch, rows, cols): kl[j] belongs to position (rows[j], cols[j]) of `batch`, the attacked prompts
    with their responses as secpo.collate pads them. Position cols[j] predicts token cols[j] + 1, so the first
    position of a row is the last token of its prompt.
    """
    device = model.device
    batch = collate([(x + z, len(x)) for x, z in zip(prompts, responses)], pad_id, device)
    other = collate([(x + z, len(x)) for x, z in zip(clean, responses)], pad_id, device)
    with original():
        states = []
        for ids, mask, target in (batch, other):
            hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            states.append(hidden[:, :-1][target[:, 1:]])
            del hidden
        kl = []
        for i in range(0, states[0].shape[0], chunk):
            a = F.log_softmax(model.lm_head(states[0][i:i + chunk]).float(), dim=-1)
            b = F.log_softmax(model.lm_head(states[1][i:i + chunk]).float(), dim=-1)
            kl.append((a.exp() * (a - b)).sum(dim=-1))
    rows, cols = batch[2][:, 1:].nonzero(as_tuple=True)
    return (torch.cat(kl) if kl else torch.zeros(0, device=device)), batch, rows, cols


# ------------------------------------------------------------------------------------- router inputs

def kth_logit(block, h: torch.Tensor) -> torch.Tensor:
    """The logit a newcomer has to beat at each token: the k-th largest of the original router's."""
    if block.replace is not None:
        raise ValueError("router targets are for an added expert, not for a retrained old one")
    gate = block.block.gate
    logits = F.linear(h, gate.weight.to(h.dtype))
    if block.router_delta is not None:
        logits = logits + F.linear(h, block.router_delta.to(h.dtype))
    return logits.topk(gate.top_k, dim=-1).values[:, -1]


def margins(block, h: torch.Tensor) -> torch.Tensor:
    """m > 0: the new expert is among the top k at that token. Gradient to the router row only."""
    h = h.float()
    return h @ block.router_row.float() - kth_logit(block, h).detach()


@torch.no_grad()
def router_inputs(model, blocks: dict, ids: torch.Tensor, mask: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor) -> dict:
    """The input of every security block's router at the given positions, from one pass of the model as it is."""
    found: dict[int, torch.Tensor] = {}
    hooks = [blk.register_forward_pre_hook(lambda module, args, i=i: found.__setitem__(i, args[0][rows, cols].detach().float()))
             for i, blk in blocks.items()]
    try:
        model.model(input_ids=ids, attention_mask=mask, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return found


def margin_loss(blocks: dict, found: dict, target: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """ON and OFF positions averaged separately, then the blocks averaged; and how often routing agrees already."""
    on, off = target > 0.5, target < 0.5
    total, hit, false = 0.0, [], []
    for i, blk in blocks.items():
        m = margins(blk, found[i])
        loss = m.new_zeros(())
        if on.any():
            loss = loss + F.softplus(-m[on]).mean()
            hit.append((m[on] > 0).float().mean().item())
        if off.any():
            loss = loss + F.softplus(m[off]).mean()
            false.append((m[off] > 0).float().mean().item())
        total = total + loss
    mean = lambda values: sum(values) / len(values) if values else None  # noqa: E731
    return total / max(1, len(blocks)), dict(on=int(on.sum()), off=int(off.sum()), selected_on=mean(hit), selected_off=mean(false))


def _subset(index: torch.Tensor, limit: int, generator: torch.Generator) -> torch.Tensor:
    if index.numel() <= limit:
        return index
    return index[torch.randperm(index.numel(), generator=generator)[:limit].to(index.device)]


# ---------------------------------------------------------------------------------------- one step

def routing_step(model, original, cfg: RouteSup, prompts: list[list[int]], clean: list[list[int]],
                 responses: list[list[int]], clean_responses: list[list[int]], pad_id: int, scale: float = 1.0) -> dict:
    """The targets of one micro-batch, the loss on the router rows, and its backward pass (rows only).

    `responses` are the tokens the model sampled after the attacked prompts; `clean_responses` follow the clean
    prompts in the pass whose positions are all OFF. Returns what a log line needs.
    """
    blocks = security_blocks(model, inert=False)
    device = model.device
    generator = torch.Generator().manual_seed(cfg.seed + len(cfg.records))
    was_training = model.training
    model.eval()  # passes without gradient: no checkpointing wrappers
    record: dict = {}
    try:
        losses = []
        if cfg.mode == "influence" or cfg.span:
            if cfg.mode == "influence":
                kl, batch, rows, cols = response_influence(model, original, prompts, clean, responses, pad_id)
                on, off = (kl >= cfg.tau_on).nonzero(as_tuple=True)[0], (kl <= cfg.tau_off).nonzero(as_tuple=True)[0]
                off = _subset(off, cfg.max_off, generator)
                keep = torch.cat([on, off])
                rows, cols = rows[keep], cols[keep]
                target = torch.cat([torch.ones(on.numel()), torch.zeros(off.numel())]).to(device)
                q = torch.quantile(kl.float().cpu(), torch.tensor([0.5, 0.9, 0.99])) if kl.numel() else torch.zeros(3)
                record.update(positions=int(kl.numel()), kl_median=q[0].item(), kl_p90=q[1].item(), kl_p99=q[2].item(),
                              on_share=on.numel() / max(1, kl.numel()))
            else:
                batch = collate([(x + z, len(x)) for x, z in zip(prompts, responses)], pad_id, device)
                rows = cols = torch.zeros(0, dtype=torch.long, device=device)
                target = torch.zeros(0, device=device)
            if cfg.span:
                spans = [injected_span(x, c) for x, c in zip(prompts, clean)]
                s_rows = torch.tensor([r for r, (a, b) in enumerate(spans) for _ in range(a, b)], dtype=torch.long, device=device)
                s_cols = torch.tensor([c for a, b in spans for c in range(a, b)], dtype=torch.long, device=device)
                rows, cols = torch.cat([rows, s_rows]), torch.cat([cols, s_cols])
                target = torch.cat([target, torch.ones(s_rows.numel(), device=device)])
                record["span_tokens"] = int(s_rows.numel())
            if target.numel():
                found = router_inputs(model, blocks, batch[0], batch[1], rows, cols)
                loss, stats = margin_loss(blocks, found, target)
                losses.append(loss)
                record["attacked"] = stats
                del found
        ids, mask, _ = collate([(x + y, len(x)) for x, y in zip(clean, clean_responses)], pad_id, device)
        rows, cols = mask.bool().nonzero(as_tuple=True)
        keep = _subset(torch.arange(rows.numel(), device=device), cfg.max_off, generator)
        found = router_inputs(model, blocks, ids, mask, rows[keep], cols[keep])
        loss, stats = margin_loss(blocks, found, torch.zeros(keep.numel(), device=device))
        losses.append(loss)
        record["clean"] = stats
        del found
        total = cfg.weight * sum(losses)
        record["loss"] = total.item()
        cfg.routing_pass = True
        (total * scale).backward()
    finally:
        cfg.routing_pass = False
        model.train(was_training)
    cfg.records.append(record)
    if cfg.log_path:
        with open(cfg.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    return record


# ------------------------------------------------------------------------------------------ wiring

def attach(model, cfg: RouteSup) -> None:
    """Once per model: with `own_rows`, the router rows keep the gradient of a routing pass and drop every other."""
    if cfg.attached:
        return
    if cfg.own_rows:
        for blk in security_blocks(model, inert=False).values():
            blk.router_row.register_hook(lambda g: g if cfg.routing_pass else torch.zeros_like(g))
    cfg.attached = True


def install(cfg: RouteSup, pairs: list, rollouts_per_update: int, pad_id: int | None = None):
    """Put routing_step in front of secmoe.opd.opd_terms for training passes. Returns a function that undoes it.

    `pairs` are the training pairs: a micro-batch's clean prompts are looked up in them (by the identity of the
    token list, which is how train_opd passes them on) for the secure response the clean pass continues with.
    Validation runs without gradient and is left as it is.
    """
    if cfg.mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {cfg.mode!r}")
    from secmoe import opd

    secure = {id(p.clean): p.y_w for p in pairs}
    plain = opd.opd_terms

    def terms(model, original, prompts, clean, responses, pad):
        if torch.is_grad_enabled() and model.training:
            attach(model, cfg)
            missing = [c for c in clean if id(c) not in secure]
            if missing:
                raise RuntimeError("a clean prompt of this micro-batch is not one of the training pairs given to install()")
            routing_step(model, original, cfg, prompts, clean, responses, [secure[id(c)] for c in clean],
                         pad if pad_id is None else pad_id, scale=len(prompts) / max(1, rollouts_per_update))
        return plain(model, original, prompts, clean, responses, pad)

    opd.opd_terms = terms

    def undo():
        opd.opd_terms = plain

    return undo


def summary(cfg: RouteSup, last: int = 30) -> dict:
    """The settings and the mean of the last log records, for a run's result file."""
    tail = cfg.records[-last:]

    def mean(path):
        values = []
        for r in tail:
            v = r
            for key in path:
                v = v.get(key) if isinstance(v, dict) else None
            if v is not None:
                values.append(v)
        return sum(values) / len(values) if values else None

    return dict(settings=cfg.settings(), micro_batches=len(cfg.records), over_last=len(tail),
                loss=mean(["loss"]), on_share=mean(["on_share"]), kl_p90=mean(["kl_p90"]), kl_p99=mean(["kl_p99"]),
                attacked_selected_on=mean(["attacked", "selected_on"]), attacked_selected_off=mean(["attacked", "selected_off"]),
                clean_selected=mean(["clean", "selected_off"]))


def write_summary(cfg: RouteSup, path: str | Path) -> dict:
    out = summary(cfg)
    Path(path).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


__all__ = ["RouteSup", "MODES", "injected_span", "response_influence", "kth_logit", "margins", "router_inputs", "margin_loss",
           "routing_step", "attach", "install", "summary", "write_summary"]
