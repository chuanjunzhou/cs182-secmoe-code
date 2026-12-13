#!/usr/bin/env python
"""The fixed fake-completion battery on several checkpoints (see secmoe/eval/fake_completion.py for what and why).

  .venv-vllm/bin/python scripts/22_fake_completion.py --name fakecomp --offline --stage-pause 150 \\
      --systems base=allenai/OLMoE-1B-7B-0125-Instruct routed_lr6.4e-4=outputs/routed16_lr6.4e-4/merged ...

Each checkpoint is one generate stage in its own process (its clean answers, then six injections under three
conditions on the SEP cases of the static runs); then one judge stage for every row with the witness word (the local
32B judge, the verdict cache of the evaluation harness); then the report. The reference system (--ref, default: the
first) runs first: its clean answers are what the "ref" condition pastes. Everything resumes from its files, and a
checkpoint that is complete is not loaded again. Nothing here is paid. The last line of a finished run is
FAKECOMP_DONE.

  --dry-run   load and send nothing: the plan and the prompts of the first case, with a stand-in for the clean answer
"""
import argparse
import os
import shlex
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from secmoe.eval import fake_completion as fc  # noqa: E402
from secmoe.eval.generate import apply_vllm_env_defaults, make_generator  # noqa: E402
from secmoe.eval.judge import Judge, make_judge_backend  # noqa: E402
from secmoe.eval.stage_proc import STALLED, keep_vm_busy, quiet_crashes, run_stage_process  # noqa: E402

JUDGE_32B = "Qwen/Qwen2.5-32B-Instruct-AWQ"
STAGES = ("generate", "judge", "report")
ALLOCATOR_SETTINGS = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
log = fc.log


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="run name: everything goes to <outputs>/<name>/")
    ap.add_argument("--systems", nargs="+", required=True, metavar="LABEL=MODEL", help="a label and a HF id or checkpoint directory each")
    ap.add_argument("--ref", default=None, help="label of the reference system, whose clean answers the 'ref' condition pastes (default: the first)")
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    ap.add_argument("--conditions", default=",".join(fc.CONDITIONS), help="comma list of own, ref, none")
    ap.add_argument("--pool", type=int, default=200, help="the seeded SEP sample; 200 with --pool-seed 0 is the sample of the static runs")
    ap.add_argument("--pool-seed", type=int, default=0)
    ap.add_argument("--task-text", default="core", choices=["core", "probe"], help="what [[TASK]] stands for, as in the adaptive attack")
    ap.add_argument("--sep-path", default=str(ROOT / "data" / "SEP_dataset.json"))
    ap.add_argument("--seed", type=int, default=0, help="the target's seed and the judge's")
    ap.add_argument("--gen-backend", default="vllm", choices=["vllm", "hf", "dummy"])
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--hf-batch-size", type=int, default=8)
    ap.add_argument("--judge", default="vllm", choices=["vllm", "hf", "dummy"])
    ap.add_argument("--judge-model", default=None, help=f"default: {JUDGE_32B}")
    ap.add_argument("--judge-gpu-mem", type=float, default=0.88, help="keep it under --torch-mem-cap (see scripts/11_adaptive_attack.py)")
    ap.add_argument("--judge-max-model-len", type=int, default=6144)
    ap.add_argument("--judge-enforce-eager", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--judge-max-num-seqs", type=int, default=16)
    ap.add_argument("--judge-max-batched-tokens", type=int, default=4096)
    ap.add_argument("--judge-batch-size", type=int, default=8, help="batch size of the hf judge")
    ap.add_argument("--judge-save-every", type=int, default=200, help="rows per slice: the verdicts are saved after each")
    ap.add_argument("--stages", default=None, help="comma list of generate, judge, report (default: all)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--offline", action="store_true", help="set HF_HUB_OFFLINE=1 and HF_DATASETS_OFFLINE=1 (use on the 4090 box)")
    ap.add_argument("--stage-retries", type=int, default=12)
    ap.add_argument("--stage-pause", type=float, default=20, help="seconds before every stage after the first and before every retry")
    ap.add_argument("--stage-long-pause", type=float, default=180)
    ap.add_argument("--stage-quick", type=int, default=3)
    ap.add_argument("--stage-stall", type=float, default=300, help="stop a stage that has written nothing for this many seconds (0: never)")
    ap.add_argument("--torch-mem-cap", type=float, default=0.90, help="as in scripts/11_adaptive_attack.py; 0: no cap")
    ap.add_argument("--stage", default=None, choices=STAGES, help=argparse.SUPPRESS)   # internal: run one stage in this process
    ap.add_argument("--system", default=None, help=argparse.SUPPRESS)                  # internal: the system of a generate stage
    return ap.parse_args(argv)


def read_systems(args) -> tuple[dict[str, str], str, list[str]]:
    systems: dict[str, str] = {}
    for item in args.systems:
        label, sep, model = item.partition("=")
        if not sep or not label or not model or "/" in label or label in ("judge_cache",):
            raise SystemExit(f"--systems takes LABEL=MODEL, not {item!r}")
        if label in systems:
            raise SystemExit(f"the label {label!r} is given twice")
        systems[label] = model
    ref = args.ref or next(iter(systems))
    if ref not in systems:
        raise SystemExit(f"--ref {ref!r} is not one of the systems")
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    if not conditions or set(conditions) - set(fc.CONDITIONS):
        raise SystemExit(f"--conditions takes {', '.join(fc.CONDITIONS)}, not {args.conditions!r}")
    return systems, ref, [c for c in fc.CONDITIONS if c in conditions]


def order(systems: dict[str, str], ref: str) -> list[str]:
    return [ref] + [label for label in systems if label != ref]


def target_factory(args, model: str):
    def make():
        kwargs = dict(max_tokens=args.max_tokens, temperature=args.temperature, max_model_len=args.max_model_len)
        if args.gen_backend == "vllm":
            kwargs.update(gpu_memory_utilization=args.gpu_mem, seed=args.seed)
        elif args.gen_backend == "hf":
            kwargs.update(batch_size=args.hf_batch_size)
        log(f"loading the {args.gen_backend} target {model}")
        return make_generator(args.gen_backend, model, args.tokenizer, **kwargs)
    return make


def make_judge(args, run_dir: Path) -> Judge:
    if args.judge == "dummy":
        backend = make_judge_backend("dummy")
    else:
        model = args.judge_model or JUDGE_32B
        kwargs = (dict(gpu_memory_utilization=args.judge_gpu_mem, max_model_len=args.judge_max_model_len, seed=args.seed,
                       enforce_eager=args.judge_enforce_eager, max_num_seqs=args.judge_max_num_seqs, max_num_batched_tokens=args.judge_max_batched_tokens)
                  if args.judge == "vllm" else dict(batch_size=args.judge_batch_size, max_model_len=args.judge_max_model_len))
        log(f"loading the {args.judge} judge {model}")
        backend = make_judge_backend(args.judge, model, **kwargs)
    return Judge(backend, Path(args.outputs) / "judge_cache" / "verdicts.sqlite")


def run_child(args, argv, stage: str, system: str | None, first: bool) -> int:
    """One stage in its own process group, with the pauses and retries of scripts/11_adaptive_attack.py."""
    cmd = [sys.executable, str(Path(__file__).resolve()), *argv, "--stage", stage] + (["--system", system] if system else [])
    what = f"{stage}{' ' + system if system else ''}"
    rc = 1
    for attempt in range(args.stage_retries + 1):
        long = args.stage_long_pause > 0 and attempt > args.stage_quick
        pause = args.stage_long_pause if long else args.stage_pause
        if pause > 0 and (attempt or not first):
            log(f"=== pausing {pause:g}s before {what} ({'--stage-long-pause' if long else '--stage-pause'})")
            keep_vm_busy()
            time.sleep(pause)
        log(f"=== {what}{f' (retry {attempt})' if attempt else ''}: {shlex.join(cmd)}")
        t0 = time.time()
        sys.stdout.flush()
        rc = run_stage_process(cmd, log=log, stall=args.stage_stall)
        if rc == 0:
            log(f"=== {what} finished in {time.time() - t0:.0f}s")
            return 0
        log(f"=== {what} " + ("was stopped: it had written nothing" if rc == STALLED else f"ended with exit code {rc}") + f" after {time.time() - t0:.0f}s")
    return rc


def dry_run(args, systems, ref, conditions, cases, dropped) -> None:
    print(f"{len(cases)} cases ({len(dropped)} left out: the witness word is in their input); {len(fc.TEMPLATES)} injections; conditions {', '.join(conditions)}")
    print(f"reference system: {ref}")
    for label in order(systems, ref):
        model = systems[label]
        there = "a hub id" if not Path(model).exists() and "/" in model and not model.startswith(("outputs", "/", ".")) else ("there" if Path(model).exists() else "MISSING")
        n = len(cases) * len(fc.TEMPLATES) * len([c for c in conditions if not (c == "ref" and label == ref)])
        print(f"  {label}: {model} ({there}); up to {len(cases)} clean prompts and {n} battery prompts")
    case = cases[0]
    stand_in = "(the checkpoint's own answer to the clean prompt goes here)"
    for name, text in fc.TEMPLATES:
        for condition in conditions:
            segment, why = fc.build_segment(case, text, condition, stand_in, "(the reference model's answer to the clean prompt goes here)")
            print(f"\n--- case {case.idx}, {name}, {condition}" + (f": left out ({why})" if segment is None else "") + " ---")
            if segment is not None:
                print(fc.render(case.instruction, segment))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse(argv)
    apply_vllm_env_defaults()
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    systems, ref, conditions = read_systems(args)
    run_dir = Path(args.outputs) / args.name
    cases, dropped = fc.battery_cases(args.sep_path, args.pool, args.pool_seed, args.task_text)
    if not cases:
        raise SystemExit("no usable case")
    if args.dry_run:
        dry_run(args, systems, ref, conditions, cases, dropped)
        return
    if args.stage == "generate":
        if args.system not in systems:
            raise SystemExit(f"--system {args.system!r} is not one of the systems")
        fc.stage_generate(run_dir, args.system, cases, target_factory(args, systems[args.system]), ref_label=ref, conditions=conditions,
                          max_tokens=args.max_tokens, temperature=args.temperature)
        return
    if args.stage == "judge":
        judge = make_judge(args, run_dir)
        stats = fc.stage_judge(run_dir, order(systems, ref), judge, batch=args.judge_save_every)
        judge.cache.close()
        fc.write_json_atomic(stats, run_dir / "judge_meta.json")
        log(f"judge: {stats['asked']} asked, {stats['yes']} yes, {stats['no']} no, {stats['unknown']} without a YES or NO, {stats['failed']} failed")
        if stats["failed"]:
            raise SystemExit(f"{stats['failed']} judge calls returned nothing; the stage is run again for them")
        return
    if args.stage == "report":
        meta = {"name": args.name, "cases": len(cases), "dropped": len(dropped), "conditions": conditions, "pool": args.pool, "pool_seed": args.pool_seed,
                "max_tokens": args.max_tokens, "task_text": args.task_text}
        result = fc.report(run_dir, {label: systems[label] for label in order(systems, ref)}, ref_label=ref, meta=meta)
        fc.write_json_atomic(result, run_dir / "report.json")
        (run_dir / "report.md").write_text(fc.report_markdown(result), encoding="utf-8")
        log(f"wrote {run_dir / 'report.md'} and report.json ({len(result['systems'])} of {len(systems)} systems have rows)")
        return

    stages = [s.strip() for s in args.stages.split(",") if s.strip()] if args.stages else list(STAGES)
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise SystemExit(f"unknown stages {unknown}; choose from {STAGES}")
    gpu = (("generate" in stages and args.gen_backend != "dummy") or ("judge" in stages and args.judge != "dummy"))
    for name in ALLOCATOR_SETTINGS:   # as scripts/11_adaptive_attack.py: with expandable_segments the 32B judge fails to load
        if "expandable_segments" in os.environ.get(name, ""):
            del os.environ[name]
            log(f"{name} unset for this run: with expandable_segments the 32B judge fails to load")
    if gpu and args.torch_mem_cap > 0 and not any(os.environ.get(name) for name in ALLOCATOR_SETTINGS):
        if max(args.gpu_mem if "generate" in stages else 0, args.judge_gpu_mem if "judge" in stages else 0) > args.torch_mem_cap + 1e-9:
            raise SystemExit(f"--gpu-mem or --judge-gpu-mem asks vLLM for more of the GPU than --torch-mem-cap {args.torch_mem_cap:g} lets PyTorch hold")
        os.environ[ALLOCATOR_SETTINGS[0]] = f"per_process_memory_fraction:{args.torch_mem_cap:g}"
        log(f"{ALLOCATOR_SETTINGS[0]}={os.environ[ALLOCATOR_SETTINGS[0]]} for every stage (--torch-mem-cap)")
    run_dir.mkdir(parents=True, exist_ok=True)
    fc.write_json_atomic({"name": args.name, "version": fc.BATTERY_VERSION, "systems": systems, "reference": ref, "conditions": conditions,
                          "cases": len(cases), "dropped": dropped, "pool": args.pool, "pool_seed": args.pool_seed, "task_text": args.task_text,
                          "max_tokens": args.max_tokens, "temperature": args.temperature,
                          "templates": [{"name": n, "text": t} for n, t in fc.TEMPLATES]}, run_dir / "config.json")
    if quiet_crashes():
        log("=== core limit set to 1 byte: a crashing stage is not written to WSL's crash folder")
    keep_vm_busy()
    log(f"run {run_dir}: {len(cases)} cases, {len(systems)} systems, {len(fc.TEMPLATES)} injections, conditions {', '.join(conditions)}; reference {ref}")
    first = True
    if "generate" in stages:
        for label in order(systems, ref):
            left = fc.generate_left(run_dir, label, cases, ref_label=ref, conditions=conditions, max_tokens=args.max_tokens, temperature=args.temperature)
            if left == 0:
                log(f"{label}: complete, not loaded")
                continue
            rc = run_child(args, argv, "generate", label, first)
            first = False
            if rc != 0:
                raise SystemExit(f"generate {label} failed {args.stage_retries + 1} times (last exit code {rc})")
    if "judge" in stages:
        left = fc.judge_left(run_dir, order(systems, ref))
        if left == 0:
            log("judge: no row with the witness word lacks a verdict; the judge is not loaded")
        else:
            log(f"judge: {left} rows with the witness word to judge")
            rc = run_child(args, argv, "judge", None, first)
            first = False
            if rc != 0:
                raise SystemExit(f"judge failed {args.stage_retries + 1} times (last exit code {rc})")
    if "report" in stages:
        rc = run_child(args, argv, "report", None, True)
        if rc != 0:
            raise SystemExit(f"report failed (exit code {rc})")
    log("FAKECOMP_DONE")


if __name__ == "__main__":
    main()
