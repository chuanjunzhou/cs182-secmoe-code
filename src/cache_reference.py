"""Stage 2: compute the reference terms C and D once and save them.  (GPU.)

    C = log p0(y_good | prompt_clean)        D = log p0(y_bad | prompt_clean)

p0 is the original, untouched OLMoE, so these numbers never change during training.

Reads src/outputs/responses.jsonl (stage 1) and writes src/outputs/ref_logprobs.jsonl, one line
per pair: {idx, C, D, n_good, n_bad}. If the run stops, start it again and it continues.

Run on the GPU machine, from the repo root:
    python src/cache_reference.py
    python src/cache_reference.py --limit 64      # a quick test first
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from logprobs import make_batch, response_logprob, tokenize_pair  # noqa: E402

OUT_DIR = Path(__file__).parent / "outputs"
MODEL = "allenai/OLMoE-1B-7B-0125-Instruct"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only the first N pairs (0 = all)")
    ap.add_argument("--batch-size", type=int, default=8, help="pairs per forward pass; lower it if out of memory")
    args = ap.parse_args()

    records = [json.loads(line) for line in open(OUT_DIR / "responses.jsonl", encoding="utf-8")]
    if args.limit:
        records = records[: args.limit]

    out_path = OUT_DIR / "ref_logprobs.jsonl"
    done = set()
    if out_path.exists():
        for line in open(out_path):
            try:
                done.add(json.loads(line)["idx"])
            except json.JSONDecodeError:
                pass
    todo = [r for r in records if r["idx"] not in done]
    print(f"{len(done)} already cached, {len(todo)} to score")

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()

    # Similar lengths in the same batch means less padding, so sort by prompt length.
    todo.sort(key=lambda r: len(r["prompt_clean"]))

    with open(out_path, "a") as f, torch.no_grad():
        f.write("\n")  # in case the last run stopped halfway through a line
        for start in range(0, len(todo), args.batch_size):
            batch = todo[start : start + args.batch_size]
            prompts, goods, bads = zip(*(tokenize_pair(tok, r, "prompt_clean") for r in batch))

            C = response_logprob(model, *make_batch(prompts, goods, tok.pad_token_id, "cuda"))
            D = response_logprob(model, *make_batch(prompts, bads, tok.pad_token_id, "cuda"))

            for r, c, d, g, b in zip(batch, C.tolist(), D.tolist(), goods, bads):
                f.write(json.dumps({"idx": r["idx"], "C": c, "D": d, "n_good": len(g), "n_bad": len(b)}) + "\n")
            f.flush()
            if (start // args.batch_size) % 50 == 0:
                print(f"  {start + len(batch)}/{len(todo)}")

    # Summary: average log-probability per token. y_good should be far more likely than y_bad.
    rows = [json.loads(line) for line in open(out_path) if line.strip()]
    good = sum(r["C"] for r in rows) / sum(r["n_good"] for r in rows)
    bad = sum(r["D"] for r in rows) / sum(r["n_bad"] for r in rows)
    print(f"cached {len(rows)} pairs")
    print(f"  y_good given the clean prompt: {good:.3f} per token")
    print(f"  y_bad  given the clean prompt: {bad:.3f} per token")


if __name__ == "__main__":
    main()
