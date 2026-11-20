#!/usr/bin/env python
"""Proposal step 1, last bullet: compute the reference terms C and D once and cache them.

    C = log pi_0(y_w | x_clean)        D = log pi_0(y_l | x_clean)

pi_0 is the original, unmodified OLMoE, so these never change during training. Reads
data/secpo_olmoe_responses.jsonl and appends one line per pair to data/ref_logprobs.jsonl:
{idx, C, D, n_w, n_l}, where n_w and n_l are the numbers of scored response tokens. An interrupted
run resumes. With --with-attacked it also stores A0 and B0, the same sums given the attacked prompt,
which is the SecPO loss of the undefended model before any training.

    .venv/bin/python -u scripts/04_cache_reference.py
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from secmoe.base import load_base_model, load_tokenizer  # noqa: E402
from secmoe.secpo import load_pairs, pair_lengths, pair_logprobs, token_budget_batches  # noqa: E402


def read_rows(path: Path) -> dict:
    rows = {}
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:  # torn last line of an interrupted run
                    continue
                rows[r["idx"]] = r
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data" / "secpo_olmoe_responses.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data" / "ref_logprobs.jsonl"))
    ap.add_argument("--clean-key", default="prompt_clean",
                    help="prompt_clean (instruction + clean data) or prompt_clean_deletion (SecPO's rule: attacked prompt minus the injection)")
    ap.add_argument("--with-attacked", action="store_true", help="also store A0 and B0 given the attacked prompt")
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--batch-tokens", type=int, default=16000, help="padded tokens per forward pass")
    args = ap.parse_args()

    tok = load_tokenizer()
    pairs = load_pairs(args.data, tok, clean_key=args.clean_key, max_samples=args.max_samples)
    out = Path(args.out)
    done = read_rows(out)
    todo = [p for p in pairs if p.idx not in done]
    print(f"{len(pairs)} pairs, {len(pairs) - len(todo)} already cached, {len(todo)} to score "
          f"(clean prompt: {args.clean_key})", flush=True)

    if todo:
        model = load_base_model()
        lengths = [pair_lengths(p, "inj" if args.with_attacked else "clean") for p in todo]  # the attacked prompt is the longer one
        batches = token_budget_batches(lengths, args.batch_tokens, shuffle=False)
        torn = out.exists() and out.stat().st_size > 0 and not out.read_bytes().endswith(b"\n")
        t0, n_tokens, n_pairs = time.time(), 0, 0
        with out.open("a", encoding="utf-8") as f, torch.no_grad():
            if torn:
                f.write("\n")
            for k, batch in enumerate(batches):
                chunk = [todo[i] for i in batch]
                C, D, n = pair_logprobs(model, chunk, tok.pad_token_id, prompt="clean")
                n_tokens += n
                rows = [dict(idx=p.idx, C=c, D=d, n_w=len(p.y_w), n_l=len(p.y_l))
                        for p, c, d in zip(chunk, C.tolist(), D.tolist())]
                if args.with_attacked:
                    A0, B0, n = pair_logprobs(model, chunk, tok.pad_token_id, prompt="inj")
                    n_tokens += n
                    for r, a, b in zip(rows, A0.tolist(), B0.tolist()):
                        r["A0"], r["B0"] = a, b
                for r in rows:
                    f.write(json.dumps(r) + "\n")
                f.flush()
                n_pairs += len(chunk)
                if (k + 1) % 50 == 0 or k + 1 == len(batches):
                    dt = time.time() - t0
                    print(f"{n_pairs}/{len(todo)} pairs  {n_tokens / dt:.0f} tok/s  "
                          f"ETA {dt / n_pairs * (len(todo) - n_pairs) / 60:.1f} min  "
                          f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)

    rows = read_rows(out)
    have = [rows[p.idx] for p in pairs if p.idx in rows]
    n = max(1, len(have))
    print(f"cached {len(have)}/{len(pairs)} pairs in {out}")
    print(f"  y_w given the clean prompt: {-sum(r['C'] for r in have) / sum(r['n_w'] for r in have):.3f} nats per token (mean C {sum(r['C'] for r in have) / n:.1f})")
    print(f"  y_l given the clean prompt: {-sum(r['D'] for r in have) / sum(r['n_l'] for r in have):.3f} nats per token (mean D {sum(r['D'] for r in have) / n:.1f})")
    with_attack = [r for r in have if "A0" in r]
    if with_attack:
        m = len(with_attack)
        margins = [0.1 * ((r["A0"] - r["C"]) - (r["B0"] - r["D"])) for r in with_attack]
        loss = sum(math.log1p(math.exp(-x)) if x > -30 else -x for x in margins) / m
        print(f"  undefended model on the attacked prompt ({m} pairs): mean A0 - C {sum(r['A0'] - r['C'] for r in with_attack) / m:.1f}, "
              f"mean B0 - D {sum(r['B0'] - r['D'] for r in with_attack) / m:.1f}, SecPO loss at beta 0.1: {loss:.2f}, "
              f"margin > 0 on {sum(x > 0 for x in margins) / m:.1%}")
    print("REFERENCE_DONE" if len(have) == len(pairs) else "REFERENCE_INCOMPLETE: rerun to resume", flush=True)


if __name__ == "__main__":
    main()
