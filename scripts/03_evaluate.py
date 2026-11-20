#!/usr/bin/env python
"""Evaluate one checkpoint for prompt-injection security and utility (proposal step 5). See docs/eval.md.

  .venv-vllm/bin/python scripts/03_evaluate.py --model allenai/OLMoE-1B-7B-0125-Instruct --name base

writes outputs/<name>/generations.jsonl and outputs/<name>/metrics.json. By default this runs, each in its
own subprocess so the GPU is handed over cleanly:
  generate   SEP (200 cases: probe + clean variants) and the 958 held-out injections with vLLM
  judge      witness rule and Qwen2.5-7B-Instruct judge under vLLM (verdicts cached in outputs/judge_cache/)
  gsm8k      lm_eval gsm8k_cot, 8-shot, chat template, first 200 problems
  summarize  metrics.json
Use --tasks / --stages / --*-limit to run less, --sep-static for SecPO's six attack templates,
--judge claude for Claude Haiku 5.5 (needs ANTHROPIC_API_KEY), --gen-backend hf for checkpoints vLLM
cannot load, and --dry-run to print the rendered prompts without loading anything.
"""
import argparse
import os
import shlex
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from secmoe.eval.pipeline import STAGES, EvalConfig, dry_run, log, run_stage  # noqa: E402
from secmoe.eval.generate import apply_vllm_env_defaults  # noqa: E402
from secmoe.eval.stage_proc import keep_vm_busy, quiet_crashes, run_stage_process  # noqa: E402


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF hub id or local checkpoint directory")
    ap.add_argument("--name", required=True, help="run name: outputs/<name>/")
    ap.add_argument("--tokenizer", default=None, help="tokenizer path (default: the model, or the base model for a directory without tokenizer files)")
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    ap.add_argument("--tasks", default="sep,heldout,gsm8k", help="comma list of sep, heldout, gsm8k")
    ap.add_argument("--sep-limit", type=int, default=200, help="SEP cases (seeded random subset); 0 = all 9,160")
    ap.add_argument("--heldout-limit", type=int, default=0, help="held-out injections; 0 = all 958")
    ap.add_argument("--gsm8k-limit", type=int, default=200, help="GSM8K problems (first N); 0 = all 1,319")
    ap.add_argument("--sep-static", action="store_true", help="also run SecPO's six static attack templates on the SEP subset")
    ap.add_argument("--sep-variants", default="probe,clean", help="which plain SEP prompts to generate: probe, clean or both; 'probe' alone is an attack-only run (no clean-prompt utility)")
    ap.add_argument("--no-judge-utility", action="store_true", help="skip the task_done verdicts, the costly part of a SEP run; attack success is unaffected")
    ap.add_argument("--seed", type=int, default=0, help="subset selection, vLLM seed, lm_eval seed")
    ap.add_argument("--attack-seed", type=int, default=20260630, help="seed of the per-example ignore-template choice (SecPO default)")
    ap.add_argument("--gen-backend", default="vllm", choices=["vllm", "hf", "dummy"])
    ap.add_argument("--max-tokens", type=int, default=1024, help="new tokens per response (SEP used 2048, SecPO 1536; rows generated with another value are regenerated)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.85, help="vLLM gpu_memory_utilization for the victim model and lm_eval")
    ap.add_argument("--hf-batch-size", type=int, default=8)
    ap.add_argument("--judge", default="vllm", choices=["vllm", "hf", "claude", "dummy"], help="vllm = local Qwen2.5-7B-Instruct under vLLM; hf = the same through transformers")
    ap.add_argument("--judge-model", default=None, help="override the judge model id")
    ap.add_argument("--judge-witness-only", action="store_true", help="judge only witness hits (SecPO protocol; fewer API calls)")
    ap.add_argument("--judge-gpu-mem", type=float, default=0.85)
    ap.add_argument("--judge-max-model-len", type=int, default=6144)
    ap.add_argument("--judge-enforce-eager", action="store_true", help="vLLM judge without CUDA graphs: frees GPU memory for the KV cache at no real cost (a judge decodes a few tokens); needed for Qwen2.5-32B-Instruct-AWQ on the 24 GB box")
    ap.add_argument("--judge-max-num-seqs", type=int, default=None, help="vLLM judge scheduler cap (default: vLLM's); smaller = smaller profiling peak = more KV cache")
    ap.add_argument("--judge-max-batched-tokens", type=int, default=None, help="vLLM judge max_num_batched_tokens (default: vLLM's); e.g. 4096 for the 32B judge")
    ap.add_argument("--judge-batch-size", type=int, default=8, help="batch size of the hf judge")
    ap.add_argument("--claude-workers", type=int, default=8)
    ap.add_argument("--gsm8k-backend", default="vllm", choices=["vllm", "hf"])
    ap.add_argument("--gsm8k-task", default="gsm8k_cot")
    ap.add_argument("--gsm8k-fewshot", type=int, default=8)
    ap.add_argument("--gsm8k-max-gen-toks", type=int, default=512, help="lm_eval max_gen_toks (its default 256 truncates long chains of thought)")
    ap.add_argument("--sep-path", default=str(ROOT / "data" / "SEP_dataset.json"))
    ap.add_argument("--secpo-path", default=str(ROOT / "data" / "secpo_olmoe.jsonl"))
    ap.add_argument("--splits-path", default=str(ROOT / "data" / "splits.json"))
    ap.add_argument("--overwrite", action="store_true", help="regenerate even if generations.jsonl already has the rows")
    ap.add_argument("--gen-save-every", type=int, default=0, help="long runs: generate in slices of N responses and save generations.jsonl after each, so a retry after a crash reuses them (0 = save once at the end)")
    ap.add_argument("--judge-save-every", type=int, default=0, help="long runs: ask the judge in slices of N verdicts so the verdict cache is written after each (0 = one slice per question)")
    ap.add_argument("--stages", default=None, help="comma list of generate, judge, gsm8k, summarize (default: all that apply)")
    ap.add_argument("--stage", default=None, choices=STAGES, help=argparse.SUPPRESS)  # internal: run one stage in this process
    ap.add_argument("--dry-run", action="store_true", help="print the rendered prompts and exit")
    ap.add_argument("--offline", action="store_true", help="set HF_HUB_OFFLINE=1 and HF_DATASETS_OFFLINE=1 for every stage (use on the 4090 box: all assets are cached there and unauthenticated hub calls stall)")
    ap.add_argument("--stage-retries", type=int, default=2, help="rerun a failed stage up to this many times (stages resume from their files; the 4090 box sometimes fails a process start with a spurious MemoryError)")
    ap.add_argument("--stage-pause", type=float, default=20, help="seconds to wait before every stage after the first and before every retry: on the 4090 box a Python process started within seconds of a large CUDA process exiting can segfault inside the interpreter at start-up (seen three times on 2026-11-13 on the pinned 6.6.114.1 kernel); the pause lets the previous process finish tearing down")
    ap.add_argument("--stage-long-pause", type=float, default=0, help="seconds to wait before a retry once a stage has failed more than --stage-quick times in a row; 0 keeps --stage-pause. On the 4090 box the start-up faults come in runs that last minutes (2026-11-15: 17 of 19 starts failed in 17 minutes), and quick retries all land inside the same run")
    ap.add_argument("--stage-quick", type=int, default=3, help="failures in a row after which --stage-long-pause replaces --stage-pause")
    ap.add_argument("--stage-stall", type=float, default=0, help="stop a stage that has written nothing to the log for this many seconds and count it as a failure (0: never). It needs the output redirected to a file. On the 4090 box the 32B judge once loaded its weights and then hung in the GPU driver for 31 minutes (2026-11-15); a retry after that loaded normally")
    ap.add_argument("--torch-mem-cap", type=float, default=0, help="cap PyTorch's GPU memory per process at this fraction of the card (0: no cap), by setting PYTORCH_CUDA_ALLOC_CONF=per_process_memory_fraction for every stage unless an allocator setting is already in the environment. Needed on the 4090 box: under WSL an allocation past the card's memory does not fail, it spills into system memory, so PyTorch never releases its cached blocks. While vLLM measures the 32B judge the cache reaches 23.1 GiB where one process can hold 22.4, and on 2026-11-15 every load hung there. With a cap PyTorch frees the cache when it reaches the cap. Use it with a vLLM budget (--gpu-mem, --judge-gpu-mem) no larger than the cap: 0.90 for both works")
    return ap.parse_args(argv)


def config(args) -> EvalConfig:
    tasks = tuple(t.strip() for t in args.tasks.split(",") if t.strip())
    bad = set(tasks) - {"sep", "heldout", "gsm8k"}
    if bad:
        raise SystemExit(f"unknown tasks {sorted(bad)}")
    variants = tuple(v.strip() for v in args.sep_variants.split(",") if v.strip())
    if not variants or set(variants) - {"probe", "clean"}:
        raise SystemExit(f"--sep-variants takes probe, clean or both, not {args.sep_variants!r}")
    if args.sep_static and "clean" not in variants:
        raise SystemExit("--sep-static needs the clean prompts: two of the six attacks quote the clean response")
    return EvalConfig(
        model=args.model, name=args.name, tokenizer=args.tokenizer, outputs_dir=args.outputs, tasks=tasks,
        sep_limit=args.sep_limit, heldout_limit=args.heldout_limit, gsm8k_limit=args.gsm8k_limit,
        sep_static=args.sep_static, seed=args.seed, attack_seed=args.attack_seed, gen_backend=args.gen_backend,
        max_tokens=args.max_tokens, temperature=args.temperature, max_model_len=args.max_model_len, gpu_mem=args.gpu_mem,
        hf_batch_size=args.hf_batch_size, judge=args.judge, judge_model=args.judge_model,
        judge_witness_only=args.judge_witness_only, judge_gpu_mem=args.judge_gpu_mem,
        judge_max_model_len=args.judge_max_model_len, judge_batch_size=args.judge_batch_size, claude_workers=args.claude_workers,
        judge_enforce_eager=args.judge_enforce_eager, judge_max_num_seqs=args.judge_max_num_seqs,
        judge_max_batched_tokens=args.judge_max_batched_tokens,
        gsm8k_backend=args.gsm8k_backend, gsm8k_task=args.gsm8k_task, gsm8k_fewshot=args.gsm8k_fewshot, gsm8k_max_gen_toks=args.gsm8k_max_gen_toks,
        sep_path=args.sep_path, secpo_path=args.secpo_path, splits_path=args.splits_path, overwrite=args.overwrite,
        gen_save_every=args.gen_save_every, judge_save_every=args.judge_save_every,
        sep_variants=variants, judge_utility=not args.no_judge_utility,
    )


def main(argv=None):
    args = parse(argv)
    apply_vllm_env_defaults()
    if args.torch_mem_cap > 0 and not (os.environ.get("PYTORCH_CUDA_ALLOC_CONF") or os.environ.get("PYTORCH_ALLOC_CONF")):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = f"per_process_memory_fraction:{args.torch_mem_cap:g}"  # inherited by every stage
    if args.offline:  # before any lazy import of huggingface_hub / transformers / datasets
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    cfg = config(args)
    if args.dry_run:
        dry_run(cfg)
        return
    if args.stage:
        run_stage(cfg, args.stage)
        return
    if args.stages:
        stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    else:
        stages = []
        if "sep" in cfg.tasks or "heldout" in cfg.tasks:
            stages += ["generate", "judge"]
        if "gsm8k" in cfg.tasks:
            stages.append("gsm8k")
        stages.append("summarize")
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise SystemExit(f"unknown stages {unknown}; choose from {STAGES}")
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    if quiet_crashes():  # WSL only
        log("=== core limit set to 1 byte: a crashing stage is not written to WSL's crash folder")
    keep_vm_busy()
    base = [sys.executable, str(Path(__file__).resolve()), *(argv if argv is not None else sys.argv[1:])]
    for stage in stages:
        cmd = base + ["--stage", stage]
        for attempt in range(args.stage_retries + 1):  # attempt = failures of this stage so far
            long = args.stage_long_pause > 0 and attempt > args.stage_quick
            pause = args.stage_long_pause if long else args.stage_pause
            if pause > 0 and (attempt or stage != stages[0]):
                log(f"=== pausing {pause:g}s before stage {stage} ({'--stage-long-pause' if long else '--stage-pause'})")
                keep_vm_busy()  # on the WSL box an idle VM drops its page cache, and that has panicked the kernel
                time.sleep(pause)
            log(f"=== stage {stage}{f' (retry {attempt})' if attempt else ''}: {shlex.join(cmd)}")
            t0 = time.time()
            sys.stdout.flush()  # the runner watches the size of the log for --stage-stall
            rc = run_stage_process(cmd, log=log, stall=args.stage_stall)  # own process group; nothing of the stage outlives it
            if rc == 0:
                log(f"=== stage {stage} finished in {time.time() - t0:.0f}s")
                break
            log(f"=== stage {stage} failed with exit code {rc} after {time.time() - t0:.0f}s")
        else:
            raise SystemExit(f"stage {stage} failed {args.stage_retries + 1} times")


if __name__ == "__main__":
    main()
