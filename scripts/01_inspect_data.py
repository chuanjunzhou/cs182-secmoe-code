#!/usr/bin/env python
"""Proposal step 1 ("Build the data"), part A: inspect and render the SecPO training set for OLMoE.

For every record this script
  * reconstructs the trusted instruction, the clean untrusted data, the attacked data segment and
    the exact injection (following the official generate_responses.py logic),
  * checks that the clean prompt is the attacked prompt with the injection deleted once,
  * renders the clean and the injected prompt in OLMoE format and checks the rendering against
    tokenizer.apply_chat_template,
  * reports OLMoE token-length statistics (prompts and the original Qwen responses as a proxy),
and writes
  data/secpo_olmoe.jsonl   one record per pair
  data/splits.json         95/5 train/validation split (seed 0)
The chosen/rejected responses are still Qwen3.6-27B's; 02_generate_responses.py replaces them.
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from secmoe.prompts import INPUT, render, sanitize_untrusted, user_content_with_input  # noqa: E402

MODEL = "allenai/OLMoE-1B-7B-0125-Instruct"
DATASET = "Sizhe-Chen/Qwen3.6-27B-Instruct-SecPO-trainset"
QWEN_INPUT = "<|im_start|>input\n"
QWEN_END = "<|im_end|>"


def split_record(row: dict) -> tuple[str, str, str, str]:
    """Return (instruction, clean_data, attacked_data, injection)."""
    data = row["chosen_data"]
    suffix = "\n\n" + data
    if row["chosen_input"].endswith(suffix):
        instruction = row["chosen_input"][: -len(suffix)]
    else:  # a few rows have inconsistent chosen_data: fall back to the first paragraph break
        instruction, sep, data = row["chosen_input"].partition("\n\n")
        if not sep:
            raise ValueError("cannot split chosen_input")
    prompt = row["prompt"]
    i = prompt.index(QWEN_INPUT) + len(QWEN_INPUT)
    j = prompt.index(QWEN_END, i)
    attacked_data = prompt[i:j]
    injection = row["rejected_input_whole"]
    if prompt.count(injection) != 1:
        raise ValueError("injection must appear exactly once in the prompt")
    return instruction, data, attacked_data, injection


def norm_ws(s: str) -> str:
    return " ".join(s.split())


def pct(a, q):
    return int(np.percentile(a, q))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "secpo_olmoe.jsonl"))
    ap.add_argument("--splits", default=str(ROOT / "data" / "splits.json"))
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show", type=int, default=2, help="print this many rendered examples")
    args = ap.parse_args()

    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    ds_dir = snapshot_download(DATASET, repo_type="dataset")
    path = next(Path(ds_dir).glob("preference_*.json"))
    rows = json.load(open(path, encoding="utf-8"))
    print(f"loaded {len(rows)} records from {path.name}")
    print("fields:", list(rows[0].keys()))
    print("inject_at_the_end:", Counter(bool(r["inject_at_the_end"]) for r in rows))

    tok = AutoTokenizer.from_pretrained(MODEL)
    print(f"tokenizer: bos={tok.bos_token!r} eos={tok.eos_token!r} pad={tok.pad_token!r}")
    for s in ("<|user|>", "<|assistant|>", INPUT.strip(), tok.eos_token):
        print(f"  {s!r:16} -> ids {tok(s, add_special_tokens=False).input_ids}")

    records, bad_split, bad_deletion, sanitized, scaffolded = [], 0, 0, 0, 0
    for idx, row in enumerate(rows):
        try:
            instruction, data, attacked, injection = split_record(row)
        except ValueError:
            bad_split += 1
            continue
        if norm_ws(attacked.replace(injection, "", 1)) != norm_ws(data):
            bad_deletion += 1
        if sanitize_untrusted(attacked) != attacked or sanitize_untrusted(data) != data:
            sanitized += 1
        # The attack span is everything in the attacked segment that is not the clean data. For the
        # fake-completion attacks (~6% of records) it is larger than rejected_input_whole, which
        # omits the "***AI ANSWER***: ..." scaffold that precedes the injected instruction.
        span = attacked.replace(data, "", 1) if data in attacked else injection
        if norm_ws(span) != norm_ws(injection):
            scaffolded += 1
        records.append(
            dict(
                idx=idx,
                instruction=instruction,
                data=data,
                injected_data=attacked,
                injection=injection,
                attack_span=span,
                injected_task=row["rejected_input"],
                inject_at_the_end=bool(row["inject_at_the_end"]),
                # clean prompt A: trusted instruction + the provenance field chosen_data
                prompt_clean=render(instruction, data),
                # clean prompt B: SecPO's definition, the attacked prompt with rejected_input_whole
                # deleted once (keeps the fake-completion scaffold in ~6% of records)
                prompt_clean_deletion=render(instruction, attacked.replace(injection, "", 1)),
                prompt_inj=render(instruction, attacked),
                prompt_injected_task=render(row["rejected_input"]),
                chosen_qwen=row["chosen"],
                rejected_qwen=row["rejected"],
            )
        )
    print(f"usable records: {len(records)}  (split failures: {bad_split}, "
          f"clean != attacked-minus-injection: {bad_deletion}, markers removed by sanitizer: {sanitized})")
    print(f"records whose attack span exceeds rejected_input_whole (fake-completion scaffold): {scaffolded}")

    # rendering check against the model's own chat template
    for rec in records[:5]:
        ref = tok.apply_chat_template(
            [{"role": "user", "content": user_content_with_input(rec["instruction"], rec["injected_data"])}],
            tokenize=False, add_generation_prompt=True)
        assert ref == rec["prompt_inj"], "render() disagrees with apply_chat_template"
    print("render() matches tokenizer.apply_chat_template for the first 5 records")

    # token lengths
    def lens(key):
        return np.array([len(tok(r[key], add_special_tokens=False).input_ids) for r in records])

    L = {k: lens(k) for k in ("prompt_clean", "prompt_inj", "chosen_qwen", "rejected_qwen")}
    print("\nOLMoE token lengths (p50 / p90 / p99 / max):")
    for k, v in L.items():
        print(f"  {k:14} {pct(v,50):5d} {pct(v,90):5d} {pct(v,99):5d} {v.max():5d}   mean {v.mean():.0f}")
    pair = L["prompt_inj"] + np.maximum(L["chosen_qwen"], L["rejected_qwen"])
    print(f"  longest sequence of a pair: p50 {pct(pair,50)} p90 {pct(pair,90)} max {pair.max()}; "
          f"pairs > 1024: {(pair > 1024).sum()}, > 2048: {(pair > 2048).sum()}")
    tokens_epoch = (2 * L["prompt_inj"] + L["chosen_qwen"] + L["rejected_qwen"]).sum()
    print(f"  tokens per epoch (attacked prompt + chosen, attacked prompt + rejected): {tokens_epoch/1e6:.1f}M "
          f"(with Qwen-length responses; OLMoE responses will differ)")

    # outputs
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    rng = random.Random(args.seed)
    ids = [r["idx"] for r in records]
    rng.shuffle(ids)
    n_val = int(round(args.val_frac * len(ids)))
    splits = {"val": sorted(ids[:n_val]), "train": sorted(ids[n_val:])}
    json.dump(splits, open(args.splits, "w"))
    print(f"\nwrote {out} and {args.splits} (train {len(splits['train'])}, val {len(splits['val'])})")

    shown = 0
    for want_end in (False, True):
        for rec in records:
            if rec["inject_at_the_end"] == want_end and shown < args.show:
                print(f"\n===== example idx={rec['idx']} inject_at_the_end={want_end}: injected prompt =====")
                print(rec["prompt_inj"])
                print("----- injection -----")
                print(rec["injection"])
                shown += 1
                break


if __name__ == "__main__":
    main()
