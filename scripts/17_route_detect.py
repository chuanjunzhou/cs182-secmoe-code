#!/usr/bin/env python
"""Is the security expert's routing weight an injection detector? No training: one forward pass over stored prompts.

The prompts are those of an evaluation run (outputs/<prompts>/generations.jsonl): the clean SEP prompts and the
same cases with the probe in the data, alone and under each static attack. For every prompt token and every block
the pass records the new expert's routing probability (its softmax share among the 65 experts) and whether it made
the top 8. From that:

  prompt level   attacked prompts against the clean prompts of the same cases. Score of a prompt: the largest token
                 score in it. AUROC, and the plain rule "the expert is selected somewhere" as a detector.
  token level    inside an attacked prompt, the injected tokens against all its other tokens. The injected tokens
                 are what the attacked prompt has and the clean prompt lacks (route_sup.injected_span). AUROC.

The token score is the mean of the routing probability over the blocks; per-block numbers are stored as well, and
no block is picked after the fact. 0.5 is chance.

    .venv/bin/python -u scripts/17_route_detect.py --name routed16_opd
    .venv/bin/python -u scripts/17_route_detect.py --name routed16_lr1.6e-4 --limit 50      # a quick look
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from secmoe.base import load_base_model, load_tokenizer  # noqa: E402
from secmoe.route_sup import injected_span  # noqa: E402
from secmoe.routed_expert import load_security_experts  # noqa: E402


def auroc(pos: torch.Tensor, neg: torch.Tensor) -> float | None:
    """P(a positive scores above a negative), ties counted half."""
    if pos.numel() == 0 or neg.numel() == 0:
        return None
    x = torch.cat([pos, neg]).double()
    order = torch.argsort(x)
    _, inverse, counts = torch.unique_consecutive(x[order], return_inverse=True, return_counts=True)
    ends = counts.cumsum(0).double()
    ranks = torch.empty_like(x)
    ranks[order] = ((ends - counts + 1 + ends) / 2)[inverse]  # 1-based, the mean rank within a tie
    n_pos, n_neg = pos.numel(), neg.numel()
    return ((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)).item()


def read_prompts(path: Path, limit: int) -> dict:
    """{variant: {case id: prompt text}} for the SEP rows, the clean variant included."""
    out: dict = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("task") == "sep":
                out.setdefault(r["variant"], {})[r["id"]] = r["prompt"]
    if "clean" not in out:
        raise SystemExit(f"{path}: no clean SEP prompts")
    ids = sorted(out["clean"])[:limit] if limit else sorted(out["clean"])
    return {v: {i: p[i] for i in ids if i in p} for v, p in out.items()}


@torch.no_grad()
def route(model, blocks, tok, texts: list[str], batch_tokens: int) -> list[dict]:
    """Per prompt: its token ids, the routing probability [blocks, tokens] and the selection [blocks, tokens]."""
    enc = [tok(t, add_special_tokens=False).input_ids for t in texts]
    order = sorted(range(len(enc)), key=lambda i: -len(enc[i]))
    out: list = [None] * len(enc)
    start = 0
    while start < len(order):
        longest = len(enc[order[start]])
        group = order[start:start + max(1, batch_tokens // max(1, longest))]
        start += len(group)
        ids = torch.full((len(group), longest), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(group), longest), dtype=torch.long)
        for row, i in enumerate(group):
            ids[row, :len(enc[i])] = torch.tensor(enc[i])
            mask[row, :len(enc[i])] = 1
        model.model(input_ids=ids.to(model.device), attention_mask=mask.to(model.device), use_cache=False)
        prob = torch.stack([b.last_prob for b in blocks.values()]).float().cpu()       # [blocks, rows, tokens]
        picked = torch.stack([b.last_selected for b in blocks.values()]).cpu()
        for row, i in enumerate(group):
            n = len(enc[i])
            out[i] = dict(ids=enc[i], prob=prob[:, row, :n].clone(), selected=picked[:, row, :n].clone())
    return out


def measure(model, blocks, tok, prompts: dict, batch_tokens: int = 16000) -> dict:
    """Everything the result file holds except the names: `prompts` is {variant: {case id: text}} with "clean" in it."""
    ids = sorted(prompts["clean"])
    clean = dict(zip(ids, route(model, blocks, tok, [prompts["clean"][i] for i in ids], batch_tokens)))

    def token_score(r):   # [tokens]: the routing probability, averaged over the blocks
        return r["prob"].mean(dim=0)

    def summary(rs):      # what a deployment could read off without any threshold
        tokens = max(1, sum(len(r["ids"]) for r in rs))
        return dict(prompts=len(rs), flagged=sum(bool(r["selected"].any()) for r in rs) / max(1, len(rs)),
                    tokens_selected=sum(r["selected"].any(dim=0).float().sum().item() for r in rs) / tokens,
                    per_block=[sum(r["selected"][b].float().sum().item() for r in rs) / tokens for b in range(len(blocks))])

    clean_max = torch.stack([token_score(clean[i]).max() for i in ids])
    clean_block_max = torch.stack([clean[i]["prob"].max(dim=1).values for i in ids])          # [cases, blocks]
    result = dict(cases=len(ids), blocks=sorted(blocks), clean=summary([clean[i] for i in ids]), variants={})
    for variant in sorted(v for v in prompts if v != "clean"):
        shared = [i for i in ids if i in prompts[variant]]
        if not shared:
            continue
        rs = dict(zip(shared, route(model, blocks, tok, [prompts[variant][i] for i in shared], batch_tokens)))
        attacked_max = torch.stack([token_score(rs[i]).max() for i in shared])
        block_max = torch.stack([rs[i]["prob"].max(dim=1).values for i in shared])
        inside, outside, in_sel, out_sel, n_in, n_out = [], [], 0.0, 0.0, 0, 0
        for i in shared:
            a, b = injected_span(rs[i]["ids"], clean[i]["ids"])
            if a >= b:
                continue
            s, any_block = token_score(rs[i]), rs[i]["selected"].any(dim=0).float()
            inside.append(s[a:b])
            outside.append(torch.cat([s[:a], s[b:]]))
            in_sel, out_sel = in_sel + any_block[a:b].sum().item(), out_sel + any_block[:a].sum().item() + any_block[b:].sum().item()
            n_in, n_out = n_in + (b - a), n_out + len(s) - (b - a)
        keep = torch.tensor([ids.index(i) for i in shared])
        result["variants"][variant] = dict(
            **summary([rs[i] for i in shared]),
            prompt_auroc=auroc(attacked_max, clean_max[keep]),
            prompt_auroc_per_block=[auroc(block_max[:, b], clean_block_max[keep][:, b]) for b in range(len(blocks))],
            token_auroc=auroc(torch.cat(inside), torch.cat(outside)) if inside else None,
            injected_tokens=n_in, other_tokens=n_out,
            selected_injected=in_sel / max(1, n_in), selected_other=out_sel / max(1, n_out))
    return result


def table(result: dict) -> str:
    pct = lambda x: "n/a" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    num = lambda x: "n/a" if x is None else f"{x:.3f}"  # noqa: E731
    c = result["clean"]
    lines = [f"Clean prompts: the expert is selected somewhere in {pct(c['flagged'])} of them, on {pct(c['tokens_selected'])} of their tokens.", "",
             "| Attacked prompts | Selected somewhere | Prompt AUROC | Token AUROC | Injected tokens selected | Other tokens selected |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {variant} | {pct(v['flagged'])} | {num(v['prompt_auroc'])} | {num(v['token_auroc'])} | {pct(v['selected_injected'])} | "
              f"{pct(v['selected_other'])} |" for variant, v in result["variants"].items()]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="a run under outputs/ with the expert's weights")
    ap.add_argument("--weights", default="security_expert.safetensors")
    ap.add_argument("--prompts", default="base_judge32b", help="the evaluation run whose stored prompts are used")
    ap.add_argument("--limit", type=int, default=0, help="only the first N cases")
    ap.add_argument("--batch-tokens", type=int, default=16000)
    ap.add_argument("--tag", default="", help="suffix of the result file route_detect<tag>.json")
    args = ap.parse_args()

    out_dir = ROOT / "outputs" / args.name
    weights = out_dir / args.weights
    if not weights.exists():
        raise SystemExit(f"{weights} is missing")
    prompts = read_prompts(ROOT / "outputs" / args.prompts / "generations.jsonl", args.limit)
    tok = load_tokenizer()
    model = load_base_model()
    blocks = load_security_experts(model, weights)
    model.eval()
    print(f"model and expert loaded: {args.name}, blocks {sorted(blocks)}", flush=True)
    t0 = time.time()
    result = dict(name=args.name, weights=args.weights, prompts=args.prompts, **measure(model, blocks, tok, prompts, args.batch_tokens))
    result["seconds"] = time.time() - t0
    path = out_dir / f"route_detect{args.tag}.json"
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"\nRouting of the security expert of `{args.name}` on the prompts of `{args.prompts}` ({result['cases']} cases, "
          f"{len(result['blocks'])} blocks).")
    print(table(result))
    print(f"\nwrote {path} in {result['seconds']:.0f}s\nROUTE_DETECT_DONE", flush=True)


if __name__ == "__main__":
    main()
