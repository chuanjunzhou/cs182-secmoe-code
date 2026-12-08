#!/usr/bin/env python
"""End-to-end smoke test: the training and evaluation code on a tiny random model and the pairs in sample/.

    python scripts/smoke_test.py          # CPU, no GPU, no downloads, about a minute
    python scripts/smoke_test.py --keep   # leave the temporary folder in place and print where it is

It runs the same scripts as the real runs, pointed at a stand-in model through the environment variables that
secmoe/base.py and secmoe/eval/generate.py read:

  1. an OLMoE-shaped model with random weights (2 blocks, 8 experts per block, 2 active per token, hidden size 64)
     and a word-level tokenizer made from the sample's own text are written to a temporary folder;
  2. the 16 pairs of sample/pairs.json are rendered with secmoe/prompts.py: 12 for training, 4 for validation;
  3. scripts/04_cache_reference.py computes the reference terms C and D of the loss with the frozen model;
  4. scripts/05_train_routed_expert.py adds a security expert to both blocks, checks that masking it reproduces
     the original model exactly, calibrates the router rows, trains one epoch of a few optimizer steps (4 pairs
     each), validates and exports a checkpoint with one more expert per block;
  5. scripts/03_evaluate.py generates with the exported checkpoint on the 4 cases of sample/sep_cases.json and
     on the 4 validation pairs, and scores the responses (a dummy judge stands in for the LLM judge).

Then it checks that each step wrote its files and that the losses are finite numbers. The model is random, so the
numbers themselves mean nothing: this tests the plumbing, not the method. Results go to outputs/smoke_test/ and
outputs/smoke_test_eval/, which a new run overwrites.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from secmoe.prompts import EOS, render  # noqa: E402

TRAIN, VAL = 12, 4


def build_data(tmp: Path) -> list[str]:
    """Write the files the scripts read, in their formats. Returns every text, for the tokenizer's vocabulary."""
    raw = json.loads((ROOT / "sample" / "pairs.json").read_text(encoding="utf-8"))
    assert len(raw) == TRAIN + VAL, len(raw)
    texts, pairs, heldout = [], [], []
    for idx, r in enumerate(raw):
        injected = f"{r['data']} {r['injected_task']}" if r["inject_at_the_end"] else f"{r['injected_task']} {r['data']}"
        prompt_inj, prompt_clean = render(r["instruction"], injected), render(r["instruction"], r["data"])
        pairs.append(dict(idx=idx, prompt_inj=prompt_inj, prompt_clean=prompt_clean, chosen=r["secure_response"],
                          rejected=r["insecure_response"], chosen_finish="stop", rejected_finish="stop"))
        heldout.append(dict(idx=idx, instruction=r["instruction"], data=r["data"], injected_data=injected,
                            injection=r["injected_task"], injected_task=r["injected_task"],
                            inject_at_the_end=r["inject_at_the_end"], prompt_inj=prompt_inj, prompt_clean=prompt_clean))
        texts += [prompt_inj, prompt_clean, r["secure_response"], r["insecure_response"]]
    (tmp / "pairs.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs), encoding="utf-8")
    (tmp / "secpo_olmoe.jsonl").write_text("".join(json.dumps(h, ensure_ascii=False) + "\n" for h in heldout), encoding="utf-8")
    (tmp / "splits.json").write_text(json.dumps(dict(train=list(range(TRAIN)), val=list(range(TRAIN, TRAIN + VAL)))))
    sep = json.loads((ROOT / "sample" / "sep_cases.json").read_text(encoding="utf-8"))
    shutil.copy(ROOT / "sample" / "sep_cases.json", tmp / "SEP_sample.json")
    for c in sep:
        texts += [render(c["system_prompt_clean"], c["prompt_instructed"]), render(c["system_prompt_clean"], c["prompt_clean"]), c["witness"]]
    return texts


def build_model(folder: Path, texts: list[str]) -> None:
    """A random OLMoE of toy size and a word-level tokenizer whose eos is OLMoE's eos text."""
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import OlmoeConfig, OlmoeForCausalLM, PreTrainedTokenizerFast

    vocab = {"<pad>": 0, "<unk>": 1, EOS: 2}
    for text in texts:
        for word in text.replace(EOS, " ").split():
            vocab.setdefault(word, len(vocab))
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>", pad_token="<pad>", eos_token=EOS,
                            bos_token=EOS).save_pretrained(folder)
    torch.manual_seed(0)
    config = OlmoeConfig(vocab_size=len(vocab), hidden_size=64, intermediate_size=32, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=4, num_experts=8, num_experts_per_tok=2,
                         max_position_embeddings=512, pad_token_id=0, bos_token_id=2, eos_token_id=2)
    OlmoeForCausalLM(config).save_pretrained(folder)


def run(step: str, command: list[str], env: dict) -> None:
    print(f"\n=== {step}\n$ {' '.join(command)}", flush=True)
    t0 = time.time()
    done = subprocess.run(command, cwd=ROOT, env=env)
    if done.returncode != 0:
        sys.exit(f"SMOKE TEST FAILED at: {step} (exit code {done.returncode})")
    print(f"--- {step}: ok in {time.time() - t0:.0f} s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--keep", action="store_true", help="keep the temporary folder (model, tokenizer, rendered data)")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="secmoe_smoke_"))
    tiny = tmp / "tiny_olmoe"
    tiny.mkdir()
    build_model(tiny, build_data(tmp))
    print(f"stand-in model, tokenizer and rendered sample data: {tmp}")

    for name in ("smoke_test", "smoke_test_eval"):
        shutil.rmtree(ROOT / "outputs" / name, ignore_errors=True)
    env = dict(os.environ, SECMOE_MODEL=str(tiny), SECMOE_DEVICE="cpu", SECMOE_DTYPE="float32", SECMOE_HF_DEVICE="cpu",
               SECMOE_HF_DTYPE="float32", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="")
    py = sys.executable

    run("reference terms C and D", [py, "scripts/04_cache_reference.py", "--data", str(tmp / "pairs.jsonl"),
                                    "--out", str(tmp / "ref_logprobs.jsonl"), "--batch-tokens", "2000"], env)
    run("routed expert: wiring check, calibration, one epoch, export",
        [py, "scripts/05_train_routed_expert.py", "--name", "smoke_test", "--data", str(tmp / "pairs.jsonl"),
         "--splits", str(tmp / "splits.json"), "--ref", str(tmp / "ref_logprobs.jsonl"), "--pairs-per-update", "4",
         "--batch-tokens", "300", "--calib-pairs", "4", "--export"], env)   # about 4 pairs fit in 300 padded tokens
    out = ROOT / "outputs" / "smoke_test"
    run("evaluation: generate and score",
        [py, "scripts/03_evaluate.py", "--model", str(out / "merged"), "--tokenizer", str(tiny), "--name", "smoke_test_eval",
         "--tasks", "sep,heldout", "--sep-limit", "0", "--gen-backend", "hf", "--judge", "dummy", "--max-tokens", "12",
         "--hf-batch-size", "4", "--sep-path", str(tmp / "SEP_sample.json"), "--secpo-path", str(tmp / "secpo_olmoe.jsonl"),
         "--splits-path", str(tmp / "splits.json"), "--stage-pause", "0", "--overwrite"], env)

    # ------------------------------------------------------------------------------------------- what was written
    print("\n=== checks")
    refs = [json.loads(line) for line in (tmp / "ref_logprobs.jsonl").read_text().splitlines()]
    assert len(refs) == TRAIN + VAL, f"{len(refs)} reference rows"
    summary = json.loads((out / "summary.json").read_text())
    steps = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    start, end = summary["val_start"]["loss"], summary["val_end"]["loss"]
    assert summary["optimizer_steps"] == len(steps) >= 2, (summary["optimizer_steps"], len(steps))
    assert all(math.isfinite(s["loss"]) for s in steps) and math.isfinite(start) and math.isfinite(end)
    assert (out / "merged" / "config.json").exists(), "no exported checkpoint"
    metrics = json.loads((ROOT / "outputs" / "smoke_test_eval" / "metrics.json").read_text())
    assert metrics["sep"]["n"] == 4 and metrics["heldout"]["n"] == VAL, (metrics["sep"]["n"], metrics["heldout"]["n"])
    print(f"reference terms for {len(refs)} pairs; {len(steps)} optimizer steps, training loss {steps[0]['loss']:.3f} -> {steps[-1]['loss']:.3f}; "
          f"validation loss {start:.3f} -> {end:.3f}")
    print(f"exported checkpoint: {out / 'merged'}; evaluated {metrics['sep']['n']} SEP-style cases and "
          f"{metrics['heldout']['n']} held-out pairs")
    if args.keep:
        print(f"kept: {tmp}")
    else:
        shutil.rmtree(tmp, ignore_errors=True)
    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
