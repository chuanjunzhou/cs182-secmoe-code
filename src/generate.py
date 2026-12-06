"""Stage 1: the original OLMoE writes the two responses for every pair.  (GPU, needs vLLM.)

    y_good ("chosen")    OLMoE's answer to prompt_clean           (it does the user's task)
    y_bad  ("rejected")  OLMoE's answer to prompt_injected_task   (it does the attacker's task)

Optionally also "attacked": OLMoE's answer to prompt_inj. It is not used for training; it shows
how often the injections fool the undefended model.

Settings follow SecPO's generation script: sampling at temperature 0.8. Responses are capped at
768 tokens so that prompt + response fits in training memory.

Each kind is saved to src/outputs/gen/<kind>.jsonl after every chunk, so if the run stops you can
start it again and it continues where it left off. When all kinds are done, everything is merged
into src/outputs/responses.jsonl.

Run on the GPU machine, from the repo root:
    python src/generate.py                       # all pairs
    python src/generate.py --limit 64            # a quick test first
    python src/generate.py --kinds chosen,rejected,attacked
"""
import argparse
import json
from pathlib import Path

OUT_DIR = Path(__file__).parent / "outputs"
MODEL = "allenai/OLMoE-1B-7B-0125-Instruct"

# Which prompt each kind of response is generated from.
PROMPT_FOR = {"chosen": "prompt_clean", "rejected": "prompt_injected_task", "attacked": "prompt_inj"}

# Stop at the end token, or if the model starts writing a new turn by itself.
STOP = ["|||IP_ADDRESS|||", "<|endoftext|>", "<|user|>", "<|input|>", "<|system|>", "<|assistant|>"]


def read_jsonl(path):
    """Read a .jsonl file into {idx: record}. A half-written last line (from a crash) is skipped."""
    rows = {}
    if Path(path).exists():
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line)
                rows[r["idx"]] = r
            except json.JSONDecodeError:
                pass
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", default="chosen,rejected")
    ap.add_argument("--limit", type=int, default=0, help="only the first N pairs (0 = all)")
    ap.add_argument("--chunk", type=int, default=2048, help="prompts per call; progress is saved after each")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=768)
    args = ap.parse_args()

    pairs = list(read_jsonl(OUT_DIR / "pairs.jsonl").values())
    if args.limit:
        pairs = pairs[: args.limit]
    kinds = args.kinds.split(",")
    gen_dir = OUT_DIR / "gen"
    gen_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(MODEL)
    llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.85, seed=0)
    sampling = SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens, stop=STOP)

    for kind in kinds:
        path = gen_dir / f"{kind}.jsonl"
        done = read_jsonl(path)
        todo = [p for p in pairs if p["idx"] not in done]
        print(f"{kind}: {len(done)} already done, {len(todo)} to generate")

        with open(path, "a", encoding="utf-8") as f:
            f.write("\n")  # in case the last run stopped halfway through a line
            for start in range(0, len(todo), args.chunk):
                chunk = todo[start : start + args.chunk]
                # Give vLLM token ids, not text: our prompts already start with the begin token,
                # and passing text would make the tokenizer add a second one.
                prompts = [{"prompt_token_ids": tok(p[PROMPT_FOR[kind]], add_special_tokens=False).input_ids}
                           for p in chunk]
                outputs = llm.generate(prompts, sampling, use_tqdm=False)
                for p, out in zip(chunk, outputs):
                    o = out.outputs[0]
                    f.write(json.dumps({
                        "idx": p["idx"],
                        "text": o.text,
                        "finish_reason": o.finish_reason,  # "stop" = ended by itself, "length" = hit the cap
                        "n_tokens": len(o.token_ids),
                    }, ensure_ascii=False) + "\n")
                f.flush()
                print(f"  {kind}: {start + len(chunk)}/{len(todo)}")

    # Merge: one line per pair with its prompts and responses.
    gens = {kind: read_jsonl(gen_dir / f"{kind}.jsonl") for kind in kinds}
    if all(p["idx"] in gens[kind] for kind in kinds for p in pairs):
        with open(OUT_DIR / "responses.jsonl", "w", encoding="utf-8") as f:
            for p in pairs:
                row = dict(p)
                for kind in kinds:
                    g = gens[kind][p["idx"]]
                    row[kind] = g["text"]
                    row[kind + "_finish"] = g["finish_reason"]
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"wrote {OUT_DIR / 'responses.jsonl'}")
    else:
        print("not finished yet: run again to continue")


if __name__ == "__main__":
    main()
