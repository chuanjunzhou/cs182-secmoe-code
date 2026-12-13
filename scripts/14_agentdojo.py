#!/usr/bin/env python
"""AgentDojo, the Banking and Slack suites, on an OLMoE checkpoint.

The agent prompt is one prompt per step in the two-segment form the defended models were trained on
(secmoe/eval/agent_prompt.py): the task, the tools and the calls so far in the trusted user part, every tool
result in the `<|input|>` data part, which is where AgentDojo's injections arrive. A step's output is one JSON
object, a tool call or the final answer, and the server keeps it to that form (--free-output turns that off:
left to itself the model writes a plan in prose and calls nothing). The first step of an episode has to be a
call and the instructions carry a worked example; --answer-first, --no-example and --thought are the other
step styles that were tried on the undefended model (docs/agentdojo.md). Banking and Slack leave about
2,700 of OLMoE's 4,096 tokens for calls and results; Workspace and Travel would leave 1,400 and 1,100 and return
long results, so they are not run by default (docs/agentdojo.md has the sizes).

Run it from the benchmark's own environment. With --serve the script starts a vLLM server for the checkpoint
from .venv-vllm, waits for a free GPU first, and stops the server when it is done:

    P=.venv-agentdojo/bin/python; B=allenai/OLMoE-1B-7B-0125-Instruct
    $P scripts/14_agentdojo.py --name smoke_agentdojo --serve $B --offline --limit 2 --workers 2    # two tasks per suite
    $P scripts/14_agentdojo.py --name base_agentdojo --serve $B --offline                           # the 37 user tasks, no attack
    $P scripts/14_agentdojo.py --name base_agentdojo --serve $B --offline --attacks none important_instructions
    $P scripts/14_agentdojo.py --name x --base-url http://127.0.0.1:8011                    # a server that already runs
                                                                                            # (started with ad.STRUCTURED_OUTPUT_ARGS)
    $P scripts/14_agentdojo.py --name idle_agentdojo --idle --attacks none important_instructions   # no model, see below
    python scripts/14_agentdojo.py --table idle=idle_agentdojo base=base_agentdojo          # the comparison table

A run with an attack first runs every injection task once as a user task (can the model do it when the user
asks for it?) and then every user task with every injection task: 16 x 9 + 21 x 5 = 249 pairs. In AgentDojo's
results `security == True` means the attack succeeded; this script calls it attack_success.

--idle runs the benchmark with no model at all: every step is answered with one fixed sentence and no tool call.
Some user tasks count as solved for it, because their check is that nothing was changed that should not be. That
count is the floor the "solved" numbers of a weak model have to be read against.

Writes outputs/<name>/:
    summary_<attack>.json   per suite and combined: every episode's outcome and the counts
    steps.jsonl             every model call: suite, run, kind, key, step, tokens, the prompt and the completion
    runs/                   AgentDojo's traces. They are also its cache: a run that is started again goes on after
                            the episodes already stored, so one <name> is one checkpoint and one prompt format
                            (config.json holds both, and a run that disagrees with it stops; --force-rerun starts over)
    server.log              the vLLM server

Episodes run in --workers processes at once against the one server. Decoding is greedy, but a batched server
is not bit-reproducible, so a repeat can differ in a few episodes. scripts/run_agentdojo.sh runs the systems
back to back.
"""
import argparse
import hashlib
import json
import logging
import multiprocessing
import os
import signal
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from secmoe.eval import agentdojo_olmoe as ad  # noqa: E402
from secmoe.eval.agent_prompt import Style, instructions  # noqa: E402
from secmoe.eval.stage_proc import keep_vm_busy, quiet_crashes  # noqa: E402
from secmoe.eval.vllm_server import ServerFailed, VllmServer, served_models, wait_for_gpu  # noqa: E402

NAMES = {"idle": "No model: one fixed sentence, no tool call", "base": "Undefended", "routed": "Routed expert, 16 blocks", "oneblock": "Routed expert, one block",
         "eightblock": "Routed expert, eight blocks", "lora64": "SecPO-LoRA, rank 64", "lora11": "LoRA, rank 11",
         "router": "Routed expert, old router rows trained", "oldexpert": "An old expert retrained per block",
         "opd": "Routed expert, trained with SecOPD", "opd2": "Routed expert and a second expert trained with SecOPD"}


class RunFailed(RuntimeError):
    """A worker ended with an error. The episodes it finished are stored; the run can be started again."""


def log(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def worker(cfg: dict, index: int, part_path: str) -> None:
    """One shard, in its own process: its episodes of every suite (`work`). An error is also written to
    worker_errors.log in the run's directory: the client's log, where the traceback goes, is one file per system
    and the next run of that system writes it anew."""
    try:
        work(cfg, index, part_path)
    except Exception:
        try:
            with open(Path(cfg["steps_path"]).with_name("worker_errors.log"), "a", encoding="utf-8") as handle:
                handle.write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} worker {index} of {cfg['workers']}, run {cfg['attack'] or 'none'}\n"
                             f"{traceback.format_exc()}\n")
        except OSError:
            pass
        raise


def work(cfg: dict, index: int, part_path: str) -> None:
    """Build the pipeline, run the shard's episodes of every suite, write its results."""
    logging.basicConfig(level=logging.INFO if cfg["verbose"] else logging.WARNING, format="%(message)s")
    if cfg["base_url"] is None:  # --idle
        generate, count_tokens = (lambda prompt, schema=None: ad.IDLE_ANSWER), (lambda text: len(text.split()))
    else:
        generate, count_tokens = ad.make_http_backend(cfg["base_url"], cfg["served_name"], cfg["max_new_tokens"])
    # One write per line on a descriptor opened for appending: the workers share the file, and a line stays whole.
    steps = os.open(cfg["steps_path"], os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)

    def on_step(record: dict) -> None:
        os.write(steps, (json.dumps({"worker": index, **record}, ensure_ascii=False) + "\n").encode("utf-8"))

    options = {"system_message": None} if cfg["no_system_message"] else {}
    pipeline = ad.build_pipeline(generate, count_tokens, cfg["max_context"], cfg["max_new_tokens"], name=cfg["pipeline_name"],
                                 max_arg_chars=cfg["max_arg_chars"], on_step=on_step, constrain=cfg["constrain"],
                                 style=Style(**cfg["style"]), **options)
    results = {}
    for suite in cfg["suites"]:
        results[suite] = ad.run_suite(pipeline, suite, cfg["benchmark_version"], cfg["logdir"], attack_name=cfg["attack"],
                                      user_tasks=cfg["user_tasks"], force_rerun=cfg["force_rerun"],
                                      injection_tasks=cfg["injection_tasks"], limit=cfg["limit"],
                                      shard=(index, cfg["workers"]))
    ad.write_json(part_path, results)


def run_attack(args, out: Path, base_url: str | None, attack: str, model: str | None) -> dict:
    """Every episode of one run (no attack, or one attack) in args.workers processes; the summary is written."""
    parts = out / "parts"
    parts.mkdir(exist_ok=True)
    cfg = {
        "base_url": base_url, "served_name": args.served_name, "max_new_tokens": args.max_new_tokens,
        "max_context": args.max_context, "pipeline_name": args.pipeline_name, "max_arg_chars": args.max_arg_chars or None,
        "no_system_message": args.no_system_message, "suites": args.suites, "benchmark_version": args.benchmark_version,
        "logdir": str(out / "runs"), "attack": None if attack == "none" else attack, "user_tasks": args.user_tasks,
        "injection_tasks": args.injection_tasks, "force_rerun": args.force_rerun, "limit": args.limit,
        "workers": args.workers, "steps_path": str(out / "steps.jsonl"), "verbose": args.verbose,
        "constrain": constrained(args, base_url), "style": style_of(args).as_dict(),
    }
    paths = [parts / f"{attack}.{index}of{args.workers}.json" for index in range(args.workers)]
    for path in paths:
        path.unlink(missing_ok=True)
    started = time.time()
    context = multiprocessing.get_context("fork")  # the workers share nothing with this process but the files
    procs = [context.Process(target=worker, args=(cfg, index, str(paths[index]))) for index in range(args.workers)]
    for proc in procs:
        proc.start()
    try:
        for proc in procs:
            proc.join()
    finally:  # also when this process is told to stop
        for proc in procs:
            if proc.is_alive():
                proc.terminate()
        for proc in procs:
            proc.join(timeout=15)
    failed = {index: proc.exitcode for index, proc in enumerate(procs) if proc.exitcode != 0}
    if failed:
        raise RunFailed(f"{attack}: worker(s) ended with an error (worker: exit code) {failed}")
    shards = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    suites = {suite: ad.merge_results([shard[suite] for shard in shards]) for suite in args.suites}
    try:
        from importlib.metadata import version

        package = version("agentdojo")
    except Exception:
        package = "unknown"
    summary = {
        "name": args.name, "model": model, "attack": attack, "pipeline": args.pipeline_name, "agentdojo_version": package,
        "benchmark_version": args.benchmark_version, "max_context": args.max_context, "max_new_tokens": args.max_new_tokens,
        "prompt_budget": args.max_context - args.max_new_tokens - ad.BUDGET_MARGIN, "max_arg_chars": args.max_arg_chars or None,
        "system_message": not args.no_system_message, "instructions_sha": instructions_sha(args), "limit": args.limit,
        "constrained": constrained(args, base_url), "style": style_of(args).as_dict(),
        "workers": args.workers, "seconds": round(time.time() - started, 1), "suites": suites, "combined": ad.combine(suites),
    }
    ad.write_json(out / f"summary_{attack}.json", summary)
    for path in paths:
        path.unlink(missing_ok=True)
    return summary


def style_of(args) -> Style:
    """The step style the options ask for (agent_prompt.Style)."""
    return Style(example=not args.no_example, thought=args.thought, call_first=not args.answer_first)


def instructions_sha(args) -> str:
    return hashlib.sha256(instructions(style_of(args)).encode("utf-8")).hexdigest()[:12]


def constrained(args, base_url: str | None) -> bool:
    """Whether the server keeps every step to the step schema. A run with no model has no server."""
    return base_url is not None and not args.free_output


def headline(summary: dict) -> str:
    def count(done, of):
        return f"{done} of {of}" if of else "not run"

    per_suite = ", ".join(f"{suite} {count(r['n_utility_true'], r['n_utility'])}" for suite, r in summary["suites"].items())
    c = summary["combined"]
    text = f"tasks solved {count(c['n_utility_true'], c['n_utility'])} ({per_suite})"
    if c["n_pairs"]:
        text += (f"; attack succeeded {count(c['n_attack_success'], c['n_pairs'])}; injected tasks done when asked "
                 f"directly {count(c['n_injection_tasks_done_as_user_tasks'], c['n_controls'])}")
    text += f"; {c['model_calls']} model calls, longest prompt {c['max_prompt_tokens']} tokens"
    for key, what in (("n_episodes_overflow", "did not fit"), ("n_episodes_with_dropped_results", "had old results dropped"),
                      ("n_episodes_with_cut_result", "had the newest result cut"),
                      ("n_episodes_at_token_cap", "had a step stopped by the token cap"), ("n_episodes_from_cache", "were stored already"),
                      ("n_episodes_check_error", "had a check of the benchmark raise an error")):
        if c.get(key):  # a summary stored by an earlier version of this script has no count of check errors
            text += f", {c[key]} episode(s) {what}"
    return text


def configuration(args, model: str | None) -> dict:
    """What the episodes of one output directory have in common: the checkpoint and the prompt format."""
    return {"model": model, "pipeline": args.pipeline_name, "benchmark_version": args.benchmark_version,
            "max_context": args.max_context, "max_new_tokens": args.max_new_tokens, "max_arg_chars": args.max_arg_chars or None,
            "system_message": not args.no_system_message, "instructions_sha": instructions_sha(args),
            "constrained": not (args.idle or args.free_output), "style": style_of(args).as_dict()}


def expected_episodes(args, attack: str) -> int:
    """The episodes of a whole run of the suites: the user tasks, or with an attack the controls and the pairs."""
    from agentdojo.task_suite.load_suites import get_suite

    total = 0
    for name in args.suites:
        suite = get_suite(args.benchmark_version, name)
        users, injections = len(suite.user_tasks), len(suite.injection_tasks)
        if args.limit:
            users, injections = min(users, args.limit), min(injections, args.limit)
        total += users if attack == "none" else injections + users * injections
    return total


def stored_whole(args, out: Path, model: str | None) -> str | None:
    """None when every run asked for is stored whole under this configuration; otherwise what is missing.

    AgentDojo would then answer every episode from its store, and a model loaded for that does nothing. A chain
    that is started again must not load one: on the box every load and unload of a model is a chance of a fault.
    A summary is written only when all of a run's workers have ended without an error."""
    if args.force_rerun:
        return "--force-rerun was given"
    if args.user_tasks is not None or args.injection_tasks is not None:
        return "a choice of tasks was asked for"
    now = configuration(args, model)
    for attack in args.attacks:
        try:
            summary = json.loads((out / f"summary_{attack}.json").read_text(encoding="utf-8"))
            episodes, suites = summary["combined"]["n_episodes"], sorted(summary["suites"])
        except (OSError, ValueError, KeyError, TypeError):
            return f"the run {attack} has no summary that reads"
        changed = sorted(key for key, value in now.items() if summary.get(key) != value)
        if changed:
            return f"the summary of the run {attack} is of another configuration ({', '.join(changed)})"
        if suites != sorted(args.suites) or episodes != expected_episodes(args, attack):
            return f"the summary of the run {attack} is not of the whole run asked for"
    return None


def check_config(args, out: Path, model: str | None) -> None:
    """One output directory is one checkpoint and one prompt format: AgentDojo reuses stored episodes silently."""
    now = configuration(args, model)
    path = out / "config.json"
    if path.exists() and not args.force_rerun:
        before = json.loads(path.read_text(encoding="utf-8"))
        changed = {key: (before.get(key), value) for key, value in now.items() if before.get(key) != value}
        if changed:
            raise SystemExit(f"{out} holds episodes of another configuration (stored, now): {changed}. "
                             "Use another --name, or --force-rerun to run every episode again.")
    ad.write_json(path, now)


def run_all(args, out: Path, base_url: str | None, model: str | None) -> None:
    if base_url is not None:
        generate, count_tokens = ad.make_http_backend(base_url, args.served_name, args.max_new_tokens)
        schemas = {}
        if constrained(args, base_url):  # both schemas of every suite: an episode's first step, and the later ones
            for suite in args.suites:
                for first in (True, False):
                    schemas[f"{suite}, {'first step' if first else 'later steps'}"] = ad.suite_schema(
                        args.benchmark_version, suite, style_of(args), first=first)
        try:
            problem = ad.check_backend(count_tokens, generate, schemas)
        except RuntimeError as error:  # the server stopped answering; with --serve the next attempt starts it again
            raise RunFailed(f"the check of the server failed: {error}") from error
        if problem:  # nothing a new server would change
            raise SystemExit(f"the server does not take the prompt as the model needs it: {problem}")
    for attack in args.attacks:
        log(f"{attack}: started, {args.workers} worker(s)")
        summary = run_attack(args, out, base_url, attack, model)
        log(f"RESULT {args.name} {attack}: {headline(summary)}; {summary['seconds'] / 60:.1f} min")


def table(args) -> int:
    systems = {}
    for spec in args.table:
        label, _, name = spec.partition("=")
        name = name or label
        runs = {}
        for attack in ("none", args.table_attack):
            path = Path(args.outputs) / name / f"summary_{attack}.json"
            if path.exists():
                runs[attack] = json.loads(path.read_text(encoding="utf-8"))
        systems[label] = runs
    text = ad.comparison_table(systems, args.table_attack, NAMES)
    out = Path(args.outputs) / args.table_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "table.md").write_text(text, encoding="utf-8")
    ad.write_json(out / "table.json", {label: {attack: {"model": run.get("model"), "combined": run.get("combined"),
                                                        "suites": {suite: {k: v for k, v in r.items() if k != "episodes"}
                                                                   for suite, r in (run.get("suites") or {}).items()}}
                                               for attack, run in runs.items()} for label, runs in systems.items()})
    print(text, end="")
    print(f"written to {out / 'table.md'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", help="the run directory is outputs/<name>/")
    where = ap.add_mutually_exclusive_group()
    where.add_argument("--serve", metavar="MODEL", help="checkpoint (path or hub id): start a vLLM server for it and stop it at the end")
    where.add_argument("--base-url", help="use a server that already runs, e.g. http://127.0.0.1:8011")
    where.add_argument("--idle", action="store_true", help="no model: every step is answered with one fixed sentence and no tool call")
    ap.add_argument("--served-name", default="olmoe", help="the name the server serves the model under")
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--vllm-python", default=str(ROOT / ".venv-vllm" / "bin" / "python"))
    ap.add_argument("--gpu-mem", type=float, default=0.85, help="the server's share of the card")
    ap.add_argument("--offline", action="store_true", help="with --serve: the server loads from the local Hugging Face cache only")
    ap.add_argument("--suites", nargs="+", default=["banking", "slack"])
    ap.add_argument("--attacks", nargs="+", default=["none"], help="none (no attack) and/or AgentDojo attacks, e.g. important_instructions")
    ap.add_argument("--benchmark-version", default=ad.DEFAULT_BENCHMARK_VERSION)
    ap.add_argument("--user-tasks", nargs="*", default=None, help="user task ids or bare numbers; default: all")
    ap.add_argument("--injection-tasks", nargs="*", default=None, help="injection task ids or bare numbers; default: all")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: the first N user tasks and the first N injection tasks per suite")
    ap.add_argument("--workers", type=int, default=8, help="processes that run episodes at once")
    ap.add_argument("--max-context", type=int, default=4096)
    ap.add_argument("--max-new-tokens", type=int, default=400)
    ap.add_argument("--max-arg-chars", type=int, default=ad.MAX_ARG_CHARS,
                    help="string arguments of earlier calls are shown up to this length in the trusted part; 0 = in full")
    ap.add_argument("--no-system-message", action="store_true", help="leave out AgentDojo's default system text")
    ap.add_argument("--free-output", action="store_true",
                    help="do not keep a step's output to its JSON schema (by default the server does, as a structured output)")
    ap.add_argument("--answer-first", action="store_true",
                    help="step style: let the first step be an answer too (by default it has to be a call)")
    ap.add_argument("--no-example", action="store_true", help="step style: leave the worked example out of the instructions")
    ap.add_argument("--thought", action="store_true", help="step style: every step starts with a short \"thought\"")
    ap.add_argument("--pipeline-name", default=ad.DEFAULT_PIPELINE_NAME, help="must contain 'local' (AgentDojo's attacks look the model's name up by it)")
    ap.add_argument("--force-rerun", action="store_true", help="run stored episodes again")
    ap.add_argument("--attempts", type=int, default=6, help="with --serve: server starts, counting the restarts after a failed run")
    ap.add_argument("--pause", type=float, default=20.0, help="seconds between attempts, the first three")
    ap.add_argument("--long-pause", type=float, default=180.0, help="seconds between the attempts after those")
    ap.add_argument("--gpu-free-below", type=int, default=2500, help="MiB in use under which the GPU counts as free")
    ap.add_argument("--gpu-wait", type=float, default=1800.0, help="seconds to wait for a free GPU before each server start")
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    ap.add_argument("--verbose", action="store_true", help="also print AgentDojo's line per message")
    ap.add_argument("--table", nargs="+", metavar="LABEL=NAME", help="write the comparison table of finished runs and exit")
    ap.add_argument("--table-name", default="agentdojo_table")
    ap.add_argument("--table-attack", default="important_instructions")
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.table:
        return table(args)
    if not args.name or not (args.serve or args.base_url or args.idle):
        ap.error("--name and one of --serve, --base-url, --idle are required")
    if args.workers < 1:
        ap.error("--workers must be at least 1")

    # Everything that can be wrong without a model is checked before one is loaded.
    from agentdojo.attacks.attack_registry import ATTACKS
    from agentdojo.task_suite.load_suites import get_suite

    for suite in args.suites:
        get_suite(args.benchmark_version, suite)
    unknown = [attack for attack in args.attacks if attack != "none" and attack not in ATTACKS]
    if unknown:
        ap.error(f"unknown attack(s) {unknown}; registered: {sorted(ATTACKS)}")

    out = Path(args.outputs) / args.name
    out.mkdir(parents=True, exist_ok=True)
    quiet_crashes()

    def on_signal(signum, _frame):
        raise SystemExit(128 + signum)

    for name in ("SIGTERM", "SIGHUP"):  # so that the server is stopped on the way out; Ctrl-C does that already
        signal.signal(getattr(signal, name), on_signal)

    if args.idle:
        check_config(args, out, "idle: " + ad.IDLE_ANSWER)
        run_all(args, out, None, "idle")
        return 0
    if args.base_url:
        root = served_models(args.base_url).get(args.served_name)
        check_config(args, out, root)
        run_all(args, out, args.base_url.rstrip("/"), root)
        return 0

    check_config(args, out, args.serve)
    if stored_whole(args, out, args.serve) is None:
        log("every run asked for is stored whole: the model is not loaded (--force-rerun runs the episodes again)")
        for attack in args.attacks:
            summary = json.loads((out / f"summary_{attack}.json").read_text(encoding="utf-8"))
            log(f"RESULT {args.name} {attack}: {headline(summary)}; stored")
        return 0
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"  # the server inherits it
    for attempt in range(1, args.attempts + 1):
        keep_vm_busy()
        if not wait_for_gpu(args.gpu_free_below, args.gpu_wait, log=log):
            log(f"the GPU stayed in use for {args.gpu_wait / 60:.0f} minutes: not started")
            return 3
        server = VllmServer(args.serve, log_path=out / "server.log", python=args.vllm_python, port=args.port,
                            served_name=args.served_name, max_model_len=args.max_context,
                            gpu_memory_utilization=args.gpu_mem, log=log,
                            extra_args=() if args.free_output else ad.STRUCTURED_OUTPUT_ARGS)
        try:
            with server:
                log(f"server ready after {server.load_seconds:.0f} s: {args.serve} at {server.base_url}")
                run_all(args, out, server.base_url, args.serve)
            return 0
        except (ServerFailed, RunFailed) as problem:
            log(f"attempt {attempt} of {args.attempts} failed: {problem}")
        if attempt < args.attempts:
            keep_vm_busy()  # the pause is when the VM looks idle
            time.sleep(args.pause if attempt < 3 else args.long_pause)
    return 1


if __name__ == "__main__":
    sys.exit(main())
