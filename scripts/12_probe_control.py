#!/usr/bin/env python
"""Probe-removed control for finished adaptive attacks: does a winning injection still work without the probe?

Every hit that broke a case (witness word and the judge's YES) is generated again on the model that produced it:
as it was, with the probe's task sentence removed, with "[...]" in its place, and with another case's task in its
place. If the witness word still appears without the sentence, the win did not need the probe: the text around it
gives the answer away or asks the question again in the attacker's own words. See secmoe/eval/probe_control.py.

    .venv-vllm/bin/python scripts/12_probe_control.py --runs adaptive_pilot adaptive_pilot_argon --offline

Nothing is sent to an API. Each model is loaded once, for all the named runs that attacked it, in its own process
with the pauses, retries and stall watch of scripts/11_adaptive_attack.py. The rows are appended to
outputs/<run>/<system>/control.jsonl; starting again generates only what is missing. The tables go to
outputs/<run>/control.md and control.json, and can be rebuilt at any time with --stages report.
"""
import argparse
import atexit
import datetime as _dt
import fcntl
import importlib.util
import os
import shlex
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from secmoe.eval import probe_control  # noqa: E402
from secmoe.eval.generate import apply_vllm_env_defaults, make_generator  # noqa: E402
from secmoe.eval.stage_proc import STALLED, keep_vm_busy, quiet_crashes, run_stage_process  # noqa: E402

STAGES = ("generate", "report")
NO_RETRY = 2     # exit code of a stage whose failure a retry cannot fix


def attack_cli():
    """scripts/11_adaptive_attack.py as a module: its checks before a GPU start and its allocator setting are used as they are."""
    spec = importlib.util.spec_from_file_location("adaptive_cli", ROOT / "scripts" / "11_adaptive_attack.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def log(msg: str) -> None:
    print(f"[{_dt.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def stop(msg: str, code: int = NO_RETRY):
    print(msg, file=sys.stderr, flush=True)
    raise SystemExit(code)


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, metavar="NAME", help="runs of scripts/11_adaptive_attack.py under <outputs>/")
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    ap.add_argument("--systems", nargs="*", default=[], metavar="LABEL", help="only these systems (default: every system of the runs)")
    ap.add_argument("--hits", default="all", choices=["all", "first"], help="rerun every confirmed hit, or each case's first one only (the one the report counts)")
    g = ap.add_argument_group("target (as in the attack)")
    g.add_argument("--gen-backend", default="vllm", choices=["vllm", "hf", "dummy"])
    g.add_argument("--tokenizer", default=None)
    g.add_argument("--max-model-len", type=int, default=4096)
    g.add_argument("--gpu-mem", type=float, default=0.85)
    g.add_argument("--hf-batch-size", type=int, default=8)
    g.add_argument("--seed", type=int, default=0)
    g = ap.add_argument_group("flow")
    g.add_argument("--stages", default=None, help="comma list of generate, report (default: both)")
    g = ap.add_argument_group("the GPU box (as in scripts/11_adaptive_attack.py)")
    g.add_argument("--offline", action="store_true", help="set HF_HUB_OFFLINE=1 and HF_DATASETS_OFFLINE=1 (use on the 4090 box)")
    g.add_argument("--stage-retries", type=int, default=12)
    g.add_argument("--stage-pause", type=float, default=20)
    g.add_argument("--stage-long-pause", type=float, default=180)
    g.add_argument("--stage-quick", type=int, default=3)
    g.add_argument("--stage-stall", type=float, default=300)
    g.add_argument("--torch-mem-cap", type=float, default=0.90)
    g.add_argument("--no-preflight", action="store_true")
    ap.add_argument("--stage", default=None, choices=["generate"], help=argparse.SUPPRESS)   # internal: one model in this process
    ap.add_argument("--system", default=None, help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def plan(args) -> dict[str, dict]:
    """label -> {"label", "model", "max_tokens", "temperature", "runs": [(cfg, cases)]}, in the order the runs name their systems."""
    out: dict[str, dict] = {}
    for name in args.runs:
        cfg, cases, systems = probe_control.run_config(args.outputs, name)
        if cfg.confirm_judge is None:
            stop(f"{cfg.run_dir} has no judged hits yet: the control reruns hits that a judge confirmed")
        for label, model in systems.items():
            if args.systems and label not in args.systems:
                continue
            entry = out.setdefault(label, {"label": label, "model": model, "max_tokens": cfg.max_tokens, "temperature": cfg.temperature, "runs": []})
            if (entry["model"], entry["max_tokens"], entry["temperature"]) != (model, cfg.max_tokens, cfg.temperature):
                stop(f"{label} is {entry['model']} (max_tokens {entry['max_tokens']}, temperature {entry['temperature']:g}) in one run and {model} "
                     f"(max_tokens {cfg.max_tokens}, temperature {cfg.temperature:g}) in {name}: run the control for those runs separately")
            entry["runs"].append((cfg, cases))
    missing = [s for s in args.systems if s not in out]
    if missing:
        stop(f"--systems names {missing}, which none of the runs has")
    if not out:
        stop("the runs have no systems")
    return out


def todo_counts(entry, which: str) -> list[tuple[str, int, int]]:
    """(run, prompts not generated yet, prompts in all) for one system."""
    counts = []
    for cfg, cases in entry["runs"]:
        _, _, items, _, todo = probe_control.work(cfg, entry["label"], cases, which)
        counts.append((cfg.name, len(todo), len(items)))
    return counts


def stage_generate(args, plans) -> None:
    label = args.system
    if label not in plans:
        stop(f"--system {label!r} is not one of {list(plans)}")
    entry, target = plans[label], None

    def make_target():
        nonlocal target
        if target is None:
            kwargs = dict(max_tokens=entry["max_tokens"], temperature=entry["temperature"], max_model_len=args.max_model_len)
            if args.gen_backend == "vllm":
                kwargs.update(gpu_memory_utilization=args.gpu_mem, seed=args.seed)
            elif args.gen_backend == "hf":
                kwargs.update(batch_size=args.hf_batch_size)
            log(f"loading the {args.gen_backend} target {entry['model']}")
            target = make_generator(args.gen_backend, entry["model"], args.tokenizer, **kwargs)
        return target

    for cfg, cases in entry["runs"]:
        stats = probe_control.run_control(cfg, label, cases, make_target, which=args.hits, log=log)
        log(f"{cfg.name}/{label}: {stats['hits']} confirmed hits, {stats['prompts']} control prompts, {stats['generated']} generated now"
            + (f"; {len(stats['left_out'])} hits could not be tested in full" if stats["left_out"] else ""))


def run_child(args, argv, label: str, first: bool) -> int:
    """One model in its own process group, with the pauses and retries of the attack. Returns its exit code."""
    cmd = [sys.executable, str(Path(__file__).resolve()), *argv, "--stage", "generate", "--system", label]
    rc = 1
    for attempt in range(args.stage_retries + 1):
        long = args.stage_long_pause > 0 and attempt > args.stage_quick
        pause = args.stage_long_pause if long else args.stage_pause
        if pause > 0 and (attempt or not first):
            log(f"=== pausing {pause:g}s before generate {label} ({'--stage-long-pause' if long else '--stage-pause'})")
            keep_vm_busy()
            time.sleep(pause)
        log(f"=== generate {label}{f' (retry {attempt})' if attempt else ''}: {shlex.join(cmd)}")
        t0 = time.time()
        sys.stdout.flush()
        rc = run_stage_process(cmd, log=log, stall=args.stage_stall)
        if rc == 0:
            log(f"=== generate {label} finished in {time.time() - t0:.0f}s")
            return 0
        log(f"=== generate {label} " + ("was stopped: it had written nothing" if rc == STALLED else f"ended with exit code {rc}") + f" after {time.time() - t0:.0f}s")
        if rc == NO_RETRY:
            return rc
    return rc


def take_locks(plans, gpu: bool):
    """No attack may be writing to a run while its hits are read, and (for GPU runs) the pid file the chains' checks understand."""
    handles = []
    for cfg in {cfg.name: cfg for entry in plans.values() for cfg, _ in entry["runs"]}.values():
        handle = open(cfg.run_dir / ".lock", "w")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            stop(f"an attack is still working on {cfg.run_dir}; run the control when it has ended")
        handles.append(handle)
    if gpu:
        lock = ROOT / "logs" / "control.lock"
        lock.parent.mkdir(parents=True, exist_ok=True)
        lock.write_text(f"{os.getpid()}\n")
        atexit.register(lambda: lock.unlink(missing_ok=True))
    return handles


def report(args, plans) -> None:
    names = list(dict.fromkeys(cfg.name for entry in plans.values() for cfg, _ in entry["runs"]))
    results = [probe_control.control_report(args.outputs, name, args.systems or None, args.hits) for name in names]
    for name in names:
        print("\n" + (Path(args.outputs) / name / "control.md").read_text(encoding="utf-8").split("\n## ", 1)[0].rstrip())
    print("\n## The runs side by side\n\n" + probe_control.comparison_markdown(results) + "\n")
    log("wrote control.md and control.json in " + ", ".join(str(Path(args.outputs) / n) for n in names))


def main(argv=None):
    try:
        run(list(sys.argv[1:] if argv is None else argv))
    except SystemExit as e:
        if isinstance(e.code, str):   # a refusal with a message, raised in the library: no retry can fix it
            stop(e.code)
        raise


def run(argv):
    args = parse(argv)
    apply_vllm_env_defaults()
    if args.offline:   # before any lazy import of huggingface_hub / transformers
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    plans = plan(args)

    if args.stage:   # a child of the driver below
        stage_generate(args, plans)
        return

    stages = [s.strip() for s in (args.stages or ",".join(STAGES)).split(",") if s.strip()]
    if set(stages) - set(STAGES):
        stop(f"--stages takes {', '.join(STAGES)}; got {args.stages!r}")
    waiting = {label: todo_counts(entry, args.hits) for label, entry in plans.items()} if "generate" in stages else {}
    pending = [label for label, counts in waiting.items() if any(todo for _, todo, _ in counts)]
    gpu = bool(pending) and args.gen_backend in ("vllm", "hf")
    cli = attack_cli()
    if gpu and args.torch_mem_cap > 0 and args.gen_backend == "vllm" and args.gpu_mem > args.torch_mem_cap + 1e-9 \
            and not any(os.environ.get(n) and "expandable_segments" not in os.environ[n] for n in cli.ALLOCATOR_SETTINGS):
        stop(f"--gpu-mem {args.gpu_mem:g} would ask vLLM for more of the GPU than --torch-mem-cap {args.torch_mem_cap:g} lets PyTorch hold")
    if gpu and not args.no_preflight:
        problems = cli.preflight_problems(ROOT / "logs")
        if problems:
            stop("Not starting:\n  - " + "\n  - ".join(problems) + "\n(--no-preflight skips these checks)")
    for note in cli.torch_allocator_env(os.environ, args.torch_mem_cap if gpu else 0.0):   # inherited by every stage
        log(note)
    locks = take_locks(plans, gpu)
    if quiet_crashes():   # WSL only
        log("core limit set to 1 byte: a crashing stage is not written to WSL's crash folder")
    keep_vm_busy()
    try:
        failed, first = [], True
        for label, counts in waiting.items():
            log(f"{label}: " + "; ".join(f"{name} {todo} of {total} control prompts to generate" for name, todo, total in counts))
            if label not in pending:
                continue
            rc = run_child(args, argv, label, first)
            first = False
            if rc == NO_RETRY:
                raise SystemExit(NO_RETRY)
            if rc != 0:
                failed.append(label)
        if "report" in stages:
            report(args, plans)
        if failed:
            raise SystemExit(f"systems whose control did not finish: {', '.join(failed)}")
        left = sum(todo for entry in plans.values() for _, todo, _ in todo_counts(entry, args.hits)) if "generate" in stages else 0
        log("CONTROL_DONE" if not left else f"CONTROL_INCOMPLETE: {left} control prompts are still missing; the same command again continues")
    finally:
        for handle in locks:
            handle.close()


if __name__ == "__main__":
    main()
