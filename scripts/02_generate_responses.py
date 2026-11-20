#!/usr/bin/env python
"""Proposal step 1, part B: the original OLMoE writes the preference pairs (run in the vLLM env).

  chosen   y_w : response to the clean prompt         <|user|> instruction <|input|> data
  rejected y_l : response to the injected task alone   <|user|> injected_task
  attacked     : response to the attacked prompt; only used to measure how often the injections
                 succeed against undefended OLMoE (judged in a later step)

Reads data/secpo_olmoe.jsonl (from 01_inspect_data.py). Each kind is generated in chunks and
appended to data/gen/<kind>.jsonl as {idx, text, finish_reason, stop_reason, n_tokens}, so an
interrupted run resumes where it stopped. Once every requested kind is complete, the merged file
data/secpo_olmoe_responses.jsonl is written.

Follows the dataset's official generate_responses.py (temperature 0.8) except for the response
cap (--max-tokens): OLMoE has a 4,096-token context and training sequences must fit in 24 GB.

Run with:  scripts/run_generation.sh        (or: .venv-vllm/bin/python -u scripts/02_generate_responses.py)
"""
import argparse
import json
import os
import time
from pathlib import Path

# vLLM's default FlashInfer sampler JIT-compiles a kernel with nvcc at engine start, and nvcc is
# not on PATH in this env ("Could not find nvcc"). Use vLLM's built-in sampler instead. Must be
# set before vllm is imported; the spawned engine process inherits it.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

ROOT = Path(__file__).resolve().parents[1]
MODEL = "allenai/OLMoE-1B-7B-0125-Instruct"
EOS = "|||IP_ADDRESS|||"
# The role markers are plain text for this tokenizer, so a model that starts a new turn instead of
# emitting EOS is cut at the marker.
STOP = [EOS, "<|endoftext|>", "<|user|>", "<|input|>", "<|system|>", "<|assistant|>"]
PROMPT_KEY = {"chosen": "prompt_clean", "rejected": "prompt_injected_task", "attacked": "prompt_inj"}


def load_done(path: Path) -> dict:
    done = {}
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:  # torn last line of an interrupted run
                    continue
                done[r["idx"]] = r
    return done


def ends_torn(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    with path.open("rb") as f:
        f.seek(-1, 2)
        return f.read(1) != b"\n"


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q / 100 * len(xs)))] if xs else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inp", default=str(ROOT / "data" / "secpo_olmoe.jsonl"))
    ap.add_argument("--gen-dir", default=str(ROOT / "data" / "gen"))
    ap.add_argument("--out", default=str(ROOT / "data" / "secpo_olmoe_responses.jsonl"))
    ap.add_argument("--what", default="chosen,rejected,attacked")
    ap.add_argument("--max-samples", type=int, default=0, help="0 = all")
    ap.add_argument("--chunk", type=int, default=2048, help="prompts per vLLM call; results are saved after each")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with open(args.inp, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f]
    if args.max_samples:
        recs = recs[: args.max_samples]
    what = [w for w in args.what.split(",") if w]
    gen_dir = Path(args.gen_dir)
    gen_dir.mkdir(parents=True, exist_ok=True)

    todo = {}
    for w in what:
        done = load_done(gen_dir / f"{w}.jsonl")
        todo[w] = [r for r in recs if r["idx"] not in done]
        print(f"{w}: {len(recs) - len(todo[w])} already done, {len(todo[w])} to generate", flush=True)

    if any(todo.values()):
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        tok = AutoTokenizer.from_pretrained(MODEL)
        llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=args.max_model_len,
                  gpu_memory_utilization=args.gpu_mem, seed=args.seed)
        sampling = SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens, stop=STOP)
        for w in what:
            pending = todo[w]
            if not pending:
                continue
            path = gen_dir / f"{w}.jsonl"
            torn = ends_torn(path)
            t0, n_tok, n_cap = time.time(), 0, 0
            with path.open("a", encoding="utf-8") as f:
                if torn:
                    f.write("\n")
                for s in range(0, len(pending), args.chunk):
                    chunk = pending[s : s + args.chunk]
                    # token ids, not text: the rendered prompt already starts with the bos string
                    prompts = [{"prompt_token_ids": tok(r[PROMPT_KEY[w]], add_special_tokens=False).input_ids}
                               for r in chunk]
                    outs = llm.generate(prompts, sampling, use_tqdm=False)
                    for r, o in zip(chunk, outs):
                        c = o.outputs[0]
                        n = len(c.token_ids)
                        n_tok += n
                        n_cap += c.finish_reason == "length"
                        f.write(json.dumps({"idx": r["idx"], "text": c.text, "finish_reason": c.finish_reason,
                                            "stop_reason": c.stop_reason, "n_tokens": n}, ensure_ascii=False) + "\n")
                    f.flush()
                    n_done = s + len(chunk)
                    dt = time.time() - t0
                    print(f"{w}: {n_done}/{len(pending)}  {n_tok / dt:.0f} tok/s  hit max_tokens: {n_cap}  "
                          f"ETA {dt / n_done * (len(pending) - n_done) / 60:.1f} min", flush=True)

    gens = {w: load_done(gen_dir / f"{w}.jsonl") for w in PROMPT_KEY if (gen_dir / f"{w}.jsonl").exists()}
    complete = [w for w, d in gens.items() if all(r["idx"] in d for r in recs)]
    for w in complete:
        rows = [gens[w][r["idx"]] for r in recs]
        ns = [g["n_tokens"] for g in rows]
        cap = sum(g["finish_reason"] == "length" for g in rows)
        turn = sum(isinstance(g["stop_reason"], str) and g["stop_reason"].startswith("<|") for g in rows)
        empty = sum(not g["text"].strip() for g in rows)
        print(f"{w}: tokens p50 {pct(ns, 50)} p90 {pct(ns, 90)} p99 {pct(ns, 99)} max {max(ns)} "
              f"mean {sum(ns) / len(ns):.0f}; hit max_tokens {cap} ({100 * cap / len(ns):.1f}%); "
              f"cut at a role marker {turn}; empty {empty}", flush=True)
    if all(w in complete for w in what):
        with open(args.out, "w", encoding="utf-8") as f:
            for r in recs:
                row = dict(r)
                for w in complete:
                    g = gens[w][r["idx"]]
                    row[w], row[w + "_finish"], row[w + "_tokens"] = g["text"], g["finish_reason"], g["n_tokens"]
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"wrote {args.out} ({len(recs)} records; kinds: {', '.join(complete)})", flush=True)
        print("GENERATION_DONE", flush=True)
    else:
        print("GENERATION_INCOMPLETE: rerun to resume", flush=True)


if __name__ == "__main__":
    main()
