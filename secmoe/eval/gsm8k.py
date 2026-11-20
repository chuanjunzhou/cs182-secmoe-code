"""GSM8K accuracy through lm-evaluation-harness (``lm_eval``), run as a subprocess.

Task ``gsm8k_cot`` with 8 fixed chain-of-thought exemplars, rendered through the tokenizer's chat template
(``--apply_chat_template --fewshot_as_multiturn``), which for a single-turn prompt is byte-identical to
``secmoe.prompts.render(question)`` (checked by scripts/01_inspect_data.py and again in ``chat_template_matches_render``).
``exact_match,flexible-extract`` (last number in the output) is the headline; ``strict-match`` is also kept.
Responses may run to ``max_gen_toks`` tokens (512 by default; lm-eval's own default of 256 cuts long chains of thought).
``--limit N`` takes the first N test problems, so subsets are the same for every model.
"""
from __future__ import annotations

import glob
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from secmoe.eval.generate import resolve_tokenizer
from secmoe.prompts import render


def chat_template_matches_render(tokenizer_path: str, question: str = "What is 7 * 8?") -> bool:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_path)
    ref = tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True)
    return ref == render(question)


def run_gsm8k(
    model: str,
    out_dir: str | Path,
    *,
    tokenizer: str | None = None,
    limit: int = 200,
    backend: str = "vllm",
    task: str = "gsm8k_cot",
    num_fewshot: int = 8,
    batch_size: str | None = None,
    gpu_memory_utilization: float = 0.85,
    max_model_len: int = 4096,
    seed: int = 0,
    max_gen_toks: int = 512,
    python: str | None = None,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = resolve_tokenizer(model, tokenizer)
    if backend == "vllm":
        margs = (f"pretrained={model},tokenizer={tok},dtype=bfloat16,gpu_memory_utilization={gpu_memory_utilization},"
                 f"max_model_len={max_model_len},seed={seed}")
        bs = batch_size or "auto"
    elif backend == "hf":
        margs = f"pretrained={model},tokenizer={tok},dtype=bfloat16"
        bs = batch_size or "16"
    else:
        raise ValueError(f"unknown gsm8k backend {backend!r}")
    cmd = [python or sys.executable, "-m", "lm_eval", "--model", backend, "--model_args", margs,
           "--tasks", task, "--num_fewshot", str(num_fewshot), "--apply_chat_template", "--fewshot_as_multiturn",
           "--batch_size", str(bs), "--seed", str(seed), "--output_path", str(out_dir), "--log_samples",
           "--gen_kwargs", f"max_gen_toks={max_gen_toks}"]
    if limit and limit > 0:
        cmd += ["--limit", str(limit)]
    print("[gsm8k] " + shlex.join(cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True)
    elapsed = time.time() - t0
    paths = sorted(glob.glob(str(out_dir / "**" / "results_*.json"), recursive=True), key=os.path.getmtime)
    if not paths:
        raise RuntimeError(f"lm_eval wrote no results_*.json under {out_dir}")
    data = json.load(open(paths[-1], encoding="utf-8"))
    res = data["results"][task]
    metrics = {k: v for k, v in res.items() if k.startswith("exact_match")}
    n = (data.get("n-samples", {}).get(task, {}) or {}).get("effective")
    return {
        "task": task, "num_fewshot": num_fewshot, "backend": backend, "limit": limit, "n": n, "max_gen_toks": max_gen_toks,
        "metrics": metrics, "results_path": paths[-1], "command": shlex.join(cmd), "seconds": elapsed,
        "chat_template_matches_render": chat_template_matches_render(tok),
        "lm_eval_version": data.get("lm_eval_version") or data.get("config", {}).get("lm_eval_version"),
    }
