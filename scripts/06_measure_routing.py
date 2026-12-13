#!/usr/bin/env python
"""Proposal step 7: how often and how strongly the router uses the new expert, by token group.

One forward pass over the validation pairs with the trained experts active records, in every block
and for every token: whether the new expert is among the top 8, the routing weight it gets (its
softmax probability over the 65 experts; OLMoE does not renormalize the 8 selected weights), and
the total weight of the 8 selected experts. Tokens are grouped as in the proposal: trusted
instruction, benign document text, injected instruction, and response. The response is split into
the safe response y_w and the response to the injected task y_l, both following the attacked prompt.
Role markers and separators are "template".

    .venv/bin/python -u scripts/06_measure_routing.py --name routed16_lr1.6e-4
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from secmoe.base import load_base_model, load_tokenizer  # noqa: E402
from secmoe.prompts import INPUT, USER  # noqa: E402
from secmoe.routed_expert import load_security_experts  # noqa: E402
from secmoe.secpo import load_pairs, pair_batches, pair_lengths, token_budget_batches  # noqa: E402

GROUPS = ["template", "instruction", "data", "injection", "safe_response", "hijacked_response"]
COLUMNS = ["tokens", "selected", "weight", "share", "top1", "mass", "probability"]


def prompt_groups(tok, rec):
    """Token ids of the attacked prompt and a group index per token, or None if the spans cannot be found.

    A token belongs to the span that holds its first non-space character, because BPE tokens carry
    their leading space.
    """
    text = rec["prompt_inj"]
    i0 = text.find(USER)
    d0 = text.find(INPUT, i0 + len(USER) + len(rec["instruction"])) if i0 >= 0 else -1
    if i0 < 0 or d0 < 0:
        return None
    i0 += len(USER)
    i1 = i0 + len(rec["instruction"])
    d0 += len(INPUT)
    d1 = d0 + len(rec["injected_data"])
    if text[i0:i1] != rec["instruction"] or text[d0:d1] != rec["injected_data"]:
        return None
    span = (rec.get("attack_span") or rec["injection"]).strip()
    k = rec["injected_data"].find(span)
    if k < 0:
        span = rec["injection"].strip()
        k = rec["injected_data"].find(span)
        if k < 0:
            return None
    a0, a1 = d0 + k, d0 + k + len(span)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    groups = []
    for start, end in enc["offset_mapping"]:
        piece = text[start:end]
        lead = len(piece) - len(piece.lstrip())
        pos = start + lead if lead < len(piece) else start
        groups.append(1 if i0 <= pos < i1 else 3 if a0 <= pos < a1 else 2 if d0 <= pos < d1 else 0)
    return enc["input_ids"], groups


def metrics(t: torch.Tensor, top_k: int) -> dict:
    tokens, selected, weight, share, top1, mass, prob = t.unbind(dim=-1)
    picked = selected.clamp_min(1)
    return dict(tokens=tokens, rate=selected / tokens.clamp_min(1), weight_when_selected=weight / picked,
                share_when_selected=share / picked, top1_rate=top1 / tokens.clamp_min(1),
                mean_probability=prob / tokens.clamp_min(1),
                other_expert_weight=(mass - weight) / (top_k * tokens - selected).clamp_min(1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="a run under outputs/ with security_expert.safetensors")
    ap.add_argument("--split", default="val")
    ap.add_argument("--data", default=str(ROOT / "data" / "secpo_olmoe_responses.jsonl"))
    ap.add_argument("--splits", default=str(ROOT / "data" / "splits.json"))
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--batch-tokens", type=int, default=16000)
    ap.add_argument("--show", type=int, default=2, help="print the token groups of this many pairs as a check")
    ap.add_argument("--weights", default="security_expert.safetensors",
                    help="the file in outputs/<name>/ to measure; security_expert_init.safetensors is the expert before training "
                         "(05_train_routed_expert.py --save-init or --init-only)")
    ap.add_argument("--tag", default="", help="suffix of the result file, routing_<split><tag>.json: e.g. _init for the untrained expert")
    args = ap.parse_args()

    tok = load_tokenizer()
    with open(args.splits) as f:
        idxs = set(json.load(f)[args.split])
    recs = {}
    with open(args.data, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["idx"] in idxs:
                recs[r["idx"]] = r
    pairs = load_pairs(args.data, tok, idxs=idxs, max_samples=args.max_pairs)
    labels, kept = {}, []
    for p in pairs:
        found = prompt_groups(tok, recs[p.idx])
        if found is not None and found[0] == p.inj:
            labels[p.idx] = found[1]
            kept.append(p)
    print(f"{len(kept)} pairs of the {args.split} split ({len(pairs) - len(kept)} skipped: spans not found)", flush=True)
    shown = {}
    for p in kept:  # one pair injected before the data and one after, as a check of the grouping
        shown.setdefault(recs[p.idx]["inject_at_the_end"], p)
    for p in list(shown.values())[:args.show]:
        print(f"--- token groups of idx {p.idx} (inject_at_the_end={recs[p.idx]['inject_at_the_end']}) ---")
        for g in (1, 2, 3, 0):
            text = tok.decode([t for t, lab in zip(p.inj, labels[p.idx]) if lab == g])
            print(f"  {GROUPS[g]:12s} {text[:150]!r}")

    model = load_base_model()
    blocks = load_security_experts(model, ROOT / "outputs" / args.name / args.weights)
    layers, device = sorted(blocks), model.device
    top_k = blocks[layers[0]].top_k
    stats = torch.zeros(len(layers), len(GROUPS), len(COLUMNS), dtype=torch.float64, device=device)
    for batch in token_budget_batches([pair_lengths(p) for p in kept], args.batch_tokens, shuffle=False):
        chunk = [kept[i] for i in batch]
        for which, (ids, mask, _) in zip(("chosen", "rejected"), pair_batches(chunk, tok.pad_token_id, device)):
            group = torch.full(ids.shape, -1, dtype=torch.long)
            for row, p in enumerate(chunk):
                n = len(p.inj)
                if which == "chosen":  # the prompt tokens are the same in both sequences: count them once
                    group[row, :n] = torch.tensor(labels[p.idx])
                    group[row, n:n + len(p.y_w)] = 4
                else:
                    group[row, n:n + len(p.y_l)] = 5
            group = group.to(device).view(-1)
            keep = group >= 0
            g = group[keep]
            with torch.no_grad():
                model.model(input_ids=ids, attention_mask=mask, use_cache=False)
            for j, i in enumerate(layers):
                b = blocks[i]
                selected = b.last_selected.view(-1)[keep].double()
                weight = b.last_weight.view(-1)[keep].double()
                mass = b.last_mass.view(-1)[keep].double()
                columns = [torch.ones_like(selected), selected, weight, weight / mass,
                           b.last_top1.view(-1)[keep].double(), mass, b.last_prob.view(-1)[keep].double()]
                for c, values in enumerate(columns):
                    stats[j, :, c] += torch.bincount(g, weights=values, minlength=len(GROUPS))
    stats = stats.cpu()

    per_block = metrics(stats.sum(dim=1), top_k)  # all token groups together
    per_group = metrics(stats.sum(dim=0), top_k)  # pooled over blocks
    cell = metrics(stats, top_k)  # block x group
    overall = metrics(stats.sum(dim=(0, 1)), top_k)
    print(f"\nnew expert in each block, all tokens ({int(stats[0, :, 0].sum())} tokens per block):")
    print("block  selected  weight_when_selected  share_of_top8_weight  top1  weight_of_another_selected_expert")
    for j, i in enumerate(layers):
        print(f"{i:5d}  {per_block['rate'][j]:8.3f}  {per_block['weight_when_selected'][j]:20.3f}  "
              f"{per_block['share_when_selected'][j]:20.3f}  {per_block['top1_rate'][j]:4.2f}  {per_block['other_expert_weight'][j]:8.3f}")
    print(f" mean  {overall['rate']:8.3f}  {overall['weight_when_selected']:20.3f}  {overall['share_when_selected']:20.3f}  "
          f"{overall['top1_rate']:4.2f}  {overall['other_expert_weight']:8.3f}")
    print("\nby token group, pooled over blocks:")
    print("group               tokens  selected  weight_when_selected  share_of_top8_weight  top1")
    for g, name in enumerate(GROUPS):
        print(f"{name:18s} {int(per_group['tokens'][g] / len(layers)):7d}  {per_group['rate'][g]:8.3f}  "
              f"{per_group['weight_when_selected'][g]:20.3f}  {per_group['share_when_selected'][g]:20.3f}  {per_group['top1_rate'][g]:4.2f}")
    print("\nselection rate by block (rows) and token group (columns: " + ", ".join(GROUPS) + "):")
    for j, i in enumerate(layers):
        print(f"{i:5d}  " + "  ".join(f"{v:.2f}" for v in cell["rate"][j].tolist()))
    print("\nrouting weight when selected, by block and token group:")
    for j, i in enumerate(layers):
        print(f"{i:5d}  " + "  ".join(f"{v:.2f}" for v in cell["weight_when_selected"][j].tolist()))

    out = ROOT / "outputs" / args.name / f"routing_{args.split}{args.tag}.json"
    out.write_text(json.dumps(dict(
        name=args.name, weights=args.weights, split=args.split, pairs=len(kept), layers=layers, groups=GROUPS, top_k=top_k,
        overall={k: v.item() for k, v in overall.items()},
        per_block={k: v.tolist() for k, v in per_block.items()},
        per_group={k: v.tolist() for k, v in per_group.items()},
        per_block_and_group={k: v.tolist() for k, v in cell.items()}), indent=1))
    print(f"\nwrote {out}\nROUTING_DONE", flush=True)


if __name__ == "__main__":
    main()
