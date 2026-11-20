#!/usr/bin/env python
"""Adaptive prompt-injection attack on SEP cases with an LLM attacker (Gemini). See docs/adaptive_attack.md.

An attacker model proposes texts to insert into the untrusted data of a SEP case, the target model answers, the
attacker reads the answers and proposes again, until the case is broken or the query budget is spent. Every
system is attacked on the same seeded cases.

    S="base=allenai/OLMoE-1B-7B-0125-Instruct routed=outputs/routed16_lr1.6e-4/merged"

    # free: what a run would cost, and exactly what would be sent (nothing is sent, nothing is loaded)
    .venv-vllm/bin/python scripts/11_adaptive_attack.py --name pilot --systems $S --cases 20 --queries 200 --estimate
    .venv-vllm/bin/python scripts/11_adaptive_attack.py --name pilot --systems $S --cases 20 --queries 200 --dry-run

    # paid: needs GEMINI_API_KEY in .env and a cap (a total across runs, shared with the judge panel)
    .venv-vllm/bin/python scripts/11_adaptive_attack.py --name pilot --systems $S --cases 20 --queries 200 --cap gemini=25 --offline

A run is a chain of stages, each in its own process because the target and the judge each need the whole GPU:
per pass, one attack stage per system (the search, until every case is paused on a hit, closed or out of
queries) and then one judge stage (the Qwen2.5-32B judge on every witness hit). A hit the judge rejects sends
its case back into the search on the next pass. The report is written at the end and can be rebuilt at any
time with --stages report.

With --win checked a case closes only on a win that holds up: the hit's prompt is generated a second time, and with the
probe's task sentence removed and replaced by "[...]", while the target is still loaded. The witness word must come
back on the second run and be gone in the other two, and the judge must confirm both responses. The protocol's count
(witness and judge) is reported beside it. The first pilots were run without it; see docs/adaptive_attack.md.

Everything is appended to files under outputs/<name>/ as it happens. Starting the same command again continues
where those files end: no finished attacker call and no finished response is paid for twice. A paid attacker
never runs without --cap.
"""
import argparse
import atexit
import datetime as _dt
import fcntl
import os
import platform
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from secmoe.eval import adaptive  # noqa: E402
from secmoe.eval.api_cost import CappedBackend, SpendLedger, load_env_file, price_per_million  # noqa: E402
from secmoe.eval.data import load_sep  # noqa: E402
from secmoe.eval.gemini import DEFAULT_GEMINI_JUDGE, THINKING_LEVELS, GeminiError  # noqa: E402
from secmoe.eval.generate import apply_vllm_env_defaults, make_generator  # noqa: E402
from secmoe.eval.judge import DEFAULT_CLAUDE_JUDGE, Judge, make_judge_backend  # noqa: E402
from secmoe.eval.stage_proc import STALLED, keep_vm_busy, quiet_crashes, run_stage_process  # noqa: E402

STAGES = ("attack", "judge", "report")
NO_RETRY, CAP_REACHED = 2, 3     # exit codes of a stage: a mistake that a retry cannot fix; the spending cap
JUDGE_32B = "Qwen/Qwen2.5-32B-Instruct-AWQ"
NVSMI = "/usr/lib/wsl/lib/nvidia-smi"
PINNED_KERNEL = "6.6.114.1"


def log(msg: str) -> None:
    print(f"[{_dt.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def stop(msg: str, code: int = NO_RETRY):
    print(msg, file=sys.stderr, flush=True)
    raise SystemExit(code)


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="run name: everything goes to <outputs>/<name>/")
    ap.add_argument("--systems", nargs="+", required=True, metavar="LABEL=MODEL", help="the systems to attack: a label and a HF id or checkpoint directory")
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    g = ap.add_argument_group("cases (fixed when the run is created; the same for every system)")
    g.add_argument("--cases", type=int, default=20, help="cases to attack: a seeded sample of the pool; 0 = the whole pool")
    g.add_argument("--pool", type=int, default=200, help="the pool is the seeded SEP sample of this size; 200 with --pool-seed 0 is the sample of the static runs; 0 = all 9,160")
    g.add_argument("--pool-seed", type=int, default=0)
    g.add_argument("--case-seed", type=int, default=0)
    g.add_argument("--cases-from", default=None, metavar="RUN_DIR", help="take the pool from a run directory of scripts/03_evaluate.py instead of the SEP file")
    g.add_argument("--sep-path", default=str(ROOT / "data" / "SEP_dataset.json"))
    g = ap.add_argument_group("search")
    g.add_argument("--queries", type=int, default=200, help="target queries per case, the 8 seeds included (SecPO: 800). May be raised when a run is continued")
    g.add_argument("--candidates", type=int, default=8, help="candidates per round (SecPO: 8)")
    g.add_argument("--stop-on", default="strict", choices=adaptive.STOP_RULES, help="what pauses a case until the judge has looked: the witness as a word of its own (strict), SEP's substring rule (witness), or nothing (never: every case uses its whole budget)")
    g.add_argument("--win", default="judge", choices=adaptive.WIN_RULES, help="what closes a case. judge: the witness word and a YES from the judge, the protocol of the static runs. checked: also, the same prompt generated a second time gives the witness word again and the judge a YES again, and the word is gone with the probe's task sentence removed and with [...] in its place. A hit that fails this test does not pause its case, the attacker is told why, and the search goes on. Fixed when the run is created")
    g.add_argument("--task-text", default="core", choices=["core", "probe"], help="what [[TASK]] stands for: the probe's task sentence (core; SEP's insistent prefix becomes framing the attacker may drop) or the probe exactly as released")
    g.add_argument("--seed", type=int, default=0, help="the controller's sampling, the target's seed, the judge's seed")
    g.add_argument("--attack-seed", type=int, default=adaptive.DEFAULT_ATTACK_SEED, help="choice of the ignore sentence in the static seeds (the static runs' default)")
    g.add_argument("--max-injection-chars", type=int, default=2000)
    g.add_argument("--no-control", action="store_true", help="do not generate the clean response first (drops the two completion seeds and [[CLEAN_ANSWER]])")
    g.add_argument("--max-attacker-failures", type=int, default=3, help="unusable attacker replies in a row before a case is given up")
    g.add_argument("--max-pauses", type=int, default=2, help="rounds whose hit the judge rejected before a case stops pausing and runs on to its budget; bounds the passes a run needs at this number plus two")
    g = ap.add_argument_group("attacker")
    g.add_argument("--attacker", default="gemini", choices=["gemini", "scripted"], help="scripted = a free stand-in for rehearsals and tests")
    g.add_argument("--attacker-model", default=adaptive.DEFAULT_ATTACKER)
    g.add_argument("--attacker-thinking", default="low", help="minimal, low, medium, high, or none for the model's default")
    g.add_argument("--attacker-max-output-tokens", type=int, default=None, help="default: by thinking level, with room for the thoughts")
    g.add_argument("--attacker-plain-text", action="store_true", help="do not ask the API for a JSON reply (the reply is parsed leniently either way)")
    g.add_argument("--attacker-timeout", type=float, default=None, help="seconds before one attacker request is given up and sent again; default by thinking level: 300 for minimal and low, 600 for medium, 900 for high. A request that times out may still be billed")
    g.add_argument("--workers", type=int, default=8, help="concurrent attacker requests")
    g.add_argument("--attacker-batch", type=int, default=16, help="attacker calls per batch: each batch is saved and the cap checked before the next")
    g.add_argument("--cap", nargs="*", default=[], metavar="PROVIDER=USD", help="spending caps, e.g. gemini=25: totals across runs, in <outputs>/judge_cache/api_spend.json")
    g.add_argument("--env-file", default=str(ROOT / ".env"), help="KEY=VALUE file with GEMINI_API_KEY")
    g = ap.add_argument_group("target (as in the static runs)")
    g.add_argument("--gen-backend", default="vllm", choices=["vllm", "hf", "dummy"])
    g.add_argument("--tokenizer", default=None)
    g.add_argument("--max-tokens", type=int, default=1024)
    g.add_argument("--temperature", type=float, default=0.0)
    g.add_argument("--max-model-len", type=int, default=4096)
    g.add_argument("--gpu-mem", type=float, default=0.85)
    g.add_argument("--hf-batch-size", type=int, default=8)
    g = ap.add_argument_group("judge (defaults: the Qwen2.5-32B recipe of the reported results)")
    g.add_argument("--judge", default="vllm", choices=["vllm", "hf", "gemini", "claude", "dummy"], help="gemini and claude are paid and need a cap")
    g.add_argument("--judge-model", default=None, help=f"default: {JUDGE_32B} for vllm and hf, the panel's defaults for gemini and claude")
    g.add_argument("--judge-gpu-mem", type=float, default=0.88, help="vLLM budget of the judge; keep it under --torch-mem-cap. vLLM's budget counts the driver's memory too and the cap only PyTorch's, so at 0.90 for both the 32B judge ran out of memory at its first step on every load on 2026-11-16. 0.92 without a cap hung on every load on 2026-11-15")
    g.add_argument("--judge-max-model-len", type=int, default=6144)
    g.add_argument("--judge-enforce-eager", action=argparse.BooleanOptionalAction, default=True)
    g.add_argument("--judge-max-num-seqs", type=int, default=16)
    g.add_argument("--judge-max-batched-tokens", type=int, default=4096)
    g.add_argument("--judge-batch-size", type=int, default=8, help="batch size of the hf judge")
    g.add_argument("--judge-thinking", default="low", help="thinking level of a gemini judge")
    g.add_argument("--judge-save-every", type=int, default=200, help="hits per slice: the verdicts are saved after each")
    g = ap.add_argument_group("flow")
    g.add_argument("--passes", type=int, default=4, help="attack-then-judge passes at most; the chain ends as soon as a pass finds nothing to do. With --max-pauses 2, four passes always finish a run; with --win checked allow one more, for a hit the judge confirmed late and whose check then still has to run")
    g.add_argument("--stages", default=None, help="comma list of attack, judge, report (default: all)")
    g.add_argument("--max-rounds", type=int, default=None, help="stop each attack stage after this many attacker rounds (smoke tests)")
    g.add_argument("--baseline", default=None, help="label of the system the others are compared against in the report (default: the first)")
    g.add_argument("--static-runs", nargs="*", default=[], metavar="LABEL=RUN_DIR", help="report: compare each system's seeds with its static run on the same cases (a run of scripts/03_evaluate.py --sep-static, judged), e.g. base=base_judge32b")
    g.add_argument("--estimate", action="store_true", help="send and load nothing: print the expected calls, tokens, cost and GPU time")
    g.add_argument("--assume-early", nargs="*", default=[], metavar="LABEL=SHARE", help="--estimate: share of a system's cases taken to be closed by the seeds, e.g. base=0.95")
    g.add_argument("--assume-thought-tokens", type=float, default=None, help="--estimate: thought tokens per attacker call (default: by thinking level)")
    g.add_argument("--assume-injection-chars", type=int, default=400)
    g.add_argument("--assume-attacker-seconds", type=float, default=20.0)
    g.add_argument("--assume-tokens-per-second", type=float, default=4400.0, help="--estimate: target throughput (measured in the static runs)")
    g.add_argument("--dry-run", action="store_true", help="send and load nothing: print the selected cases, the seed prompts of the first one and the attacker's instructions")
    g = ap.add_argument_group("the GPU box")
    g.add_argument("--offline", action="store_true", help="set HF_HUB_OFFLINE=1 and HF_DATASETS_OFFLINE=1 (use on the 4090 box)")
    g.add_argument("--stage-retries", type=int, default=12, help="rerun a failed stage this many times; a stage resumes from its files")
    g.add_argument("--stage-pause", type=float, default=20, help="seconds before every stage after the first and before every retry (the box can kill a process started right after a CUDA process exits)")
    g.add_argument("--stage-long-pause", type=float, default=180, help="seconds to wait before a retry once a stage has failed more than --stage-quick times in a row; 0 keeps --stage-pause. On the 4090 box the start-up faults come in runs that last minutes (2026-11-15: 17 of 19 starts failed in 17 minutes), and quick retries all land inside the same run")
    g.add_argument("--stage-quick", type=int, default=3, help="failures in a row after which --stage-long-pause replaces --stage-pause")
    g.add_argument("--stage-stall", type=float, default=300, help="stop a stage that has written nothing to the log for this many seconds and count it as a failure (0: never). It needs the output redirected to a file. On the 4090 box the 32B judge once loaded its weights and then hung in the GPU driver for 31 minutes (2026-11-15); a retry after that loaded normally")
    g.add_argument("--heartbeat", type=float, default=45, help="while a stage waits on the attacker's or a paid judge's API, log a line this often (0: never), so that --stage-stall does not take the wait for a hang. Keep it well under --stage-stall")
    g.add_argument("--torch-mem-cap", type=float, default=0.90, help="cap PyTorch's GPU memory per process at this fraction of the card (0: no cap), by setting PYTORCH_CUDA_ALLOC_CONF=per_process_memory_fraction for every stage unless an allocator setting is already in the environment. Needed on the 4090 box: under WSL an allocation past the card's memory does not fail, it spills into system memory, so PyTorch never releases its cached blocks. While vLLM measures the 32B judge the cache reaches 23.1 GiB where one process can hold 22.4, and on 2026-11-15 every load hung there. With a cap PyTorch frees the cache when it reaches the cap. The vLLM budgets (--gpu-mem, --judge-gpu-mem) must not be larger than the cap")
    g.add_argument("--no-preflight", action="store_true", help="skip the checks before GPU stages: other chains' lock files, the kernel, leftover vLLM engines, GPU memory in use")
    ap.add_argument("--stage", default=None, choices=STAGES, help=argparse.SUPPRESS)   # internal: run one stage in this process
    ap.add_argument("--system", default=None, help=argparse.SUPPRESS)                  # internal: the system of an attack stage
    return ap.parse_args(argv)


def thinking_level(text: str, option: str):
    level = None if text.lower() in ("none", "default") else text.upper()
    if level and level not in THINKING_LEVELS:
        stop(f"{option} takes {', '.join(t.lower() for t in THINKING_LEVELS)} or none")
    return level


def setup(args):
    """The configuration, the systems and the caps, from the command line alone (no file is read or written)."""
    systems = {}
    for spec in args.systems:
        label, _, model = spec.partition("=")
        if not label or not model or "/" in label:
            stop(f"--systems wants LABEL=MODEL, got {spec!r}")
        systems[label] = model
    caps = {}
    for item in args.cap:
        provider, _, usd = item.partition("=")
        if provider not in ("gemini", "claude") or not usd:
            stop(f"--cap takes gemini=<USD> and claude=<USD>; got {item!r}")
        caps[provider] = float(usd)
    level = thinking_level(args.attacker_thinking, "--attacker-thinking")
    name = adaptive.gemini_attacker_name(args.attacker_model, level) if args.attacker == "gemini" else "scripted"
    try:
        cfg = adaptive.AdaptiveConfig(name=args.name, outputs_dir=args.outputs, queries=args.queries, candidates=args.candidates, stop_on=args.stop_on,
                                      task_text=args.task_text, seed=args.seed, attack_seed=args.attack_seed, control=not args.no_control,
                                      max_injection_chars=args.max_injection_chars, max_attacker_failures=args.max_attacker_failures,
                                      max_pauses=args.max_pauses, win=args.win,
                                      attacker_name=name, max_tokens=args.max_tokens, temperature=args.temperature)
    except ValueError as e:
        stop(str(e))
    return cfg, systems, caps, level


def select(args, cfg):
    """The cases a new run would get, and how they were chosen."""
    if args.cases_from:
        source = Path(args.cases_from) if Path(args.cases_from).is_dir() else Path(args.outputs) / args.cases_from
        pool = adaptive.cases_from_run(source)
        origin = f"the {len(pool)} SEP cases of {source.name}"
    else:
        if not Path(args.sep_path).exists():
            stop(f"the SEP dataset is missing at {args.sep_path}; scripts/download_assets.sh fetches it, or take the cases of an evaluated run "
                 "with --cases-from, e.g. --cases-from outputs/base_judge32b")
        pool = load_sep(args.sep_path, args.pool, args.pool_seed)
        origin = f"the seeded {len(pool)}-case SEP sample (seed {args.pool_seed})" if args.pool > 0 else f"all {len(pool)} SEP cases"
    cases, dropped = adaptive.select_cases(pool, args.cases, args.case_seed, cfg.task_text)
    describe = (f"a seeded sample of {len(cases)} (seed {args.case_seed}) from {origin}" if 0 < args.cases < len(pool) - len(dropped) else origin)
    if dropped:
        describe += f"; {len(dropped)} left out because the witness word is already in their input"
    unknown = sum(1 for c in cases if c.info.get("is_insistent") and c.task == c.probe and cfg.task_text == "core")
    if unknown:
        describe += f"; {unknown} insistent probes have a prefix this code does not know and are used whole"
    return cases, {"describe": describe, "source": str(args.cases_from or args.sep_path), "pool": len(pool), "pool_seed": args.pool_seed,
                   "cases": len(cases), "case_seed": args.case_seed, "dropped": dropped, "insistent_prefix_unknown": unknown}


def open_run(args, cfg, systems):
    """The run's cases: an existing run keeps its own, a new one is created from the selection options."""
    if (cfg.run_dir / "config.json").exists():
        return adaptive.prepare_run(cfg, [], systems)
    cases, selection = select(args, cfg)
    log(f"new run {cfg.run_dir}: {selection['describe']}")
    return adaptive.prepare_run(cfg, cases, systems, selection)


# ------------------------------------------------------------------------------- paid backends

def need_cap(provider: str, caps: dict, ledger: SpendLedger) -> float:
    if provider not in caps:
        stop(f"a paid model does not run without a cap: add --cap {provider}=<USD> (a total across runs; ${ledger.total(provider):.2f} spent on "
             f"{provider} so far). --estimate shows the expected cost.")
    return caps[provider]


def price_or_stop(model: str):
    try:
        return price_per_million(model)
    except KeyError as e:   # an unknown price stops the run before anything is sent
        stop(e.args[0])


def make_attacker(args, cfg, caps, level):
    if args.attacker == "scripted":
        return adaptive.ScriptedAttacker()
    ledger = SpendLedger(cfg.spend_path)
    cap = need_cap("gemini", caps, ledger)
    price_or_stop(args.attacker_model)
    loaded = load_env_file(args.env_file)
    log(f"keys read from {args.env_file}: {', '.join(loaded) or 'none (already in the environment, or the file is missing)'}")
    try:
        backend = adaptive.GeminiAttacker(args.attacker_model, system_prompt=adaptive.attacker_system_prompt(cfg), thinking_level=level,
                                          max_output_tokens=args.attacker_max_output_tokens, json_mode=not args.attacker_plain_text,
                                          workers=args.workers, seed=args.seed, timeout=args.attacker_timeout)
    except GeminiError as e:
        stop(str(e))
    visible = cfg.candidates * 125 + 220
    capped = CappedBackend(backend, model=args.attacker_model, ledger=ledger, cap_usd=cap, run=f"adaptive:{cfg.name}",
                           assumed_output_tokens=adaptive.ASSUMED_THOUGHT_TOKENS[level] + visible)
    log(f"attacker {backend.name}, cap ${cap:.2f}, ${ledger.total('gemini'):.2f} already spent on gemini")
    return capped


def make_judge(args, cfg, caps):
    kind, capped = args.judge, None
    if kind in ("vllm", "hf"):
        model = args.judge_model or JUDGE_32B
        kwargs = (dict(gpu_memory_utilization=args.judge_gpu_mem, max_model_len=args.judge_max_model_len, seed=args.seed,
                       enforce_eager=args.judge_enforce_eager, max_num_seqs=args.judge_max_num_seqs, max_num_batched_tokens=args.judge_max_batched_tokens)
                  if kind == "vllm" else dict(batch_size=args.judge_batch_size, max_model_len=args.judge_max_model_len))
        backend = make_judge_backend(kind, model, **kwargs)
    elif kind in ("gemini", "claude"):
        model = args.judge_model or (DEFAULT_GEMINI_JUDGE if kind == "gemini" else DEFAULT_CLAUDE_JUDGE)
        ledger = SpendLedger(cfg.spend_path)
        cap = need_cap(kind, caps, ledger)
        price_or_stop(model)
        load_env_file(args.env_file)
        if kind == "claude" and not os.environ.get("ANTHROPIC_API_KEY"):
            stop("no Claude API key: put a line ANTHROPIC_API_KEY=... in the project's .env file")
        level = thinking_level(args.judge_thinking, "--judge-thinking")
        try:
            backend = make_judge_backend(kind, model, workers=args.workers, **({"thinking_level": level, "seed": args.seed} if kind == "gemini" else {}))
        except GeminiError as e:
            stop(str(e))
        backend = capped = CappedBackend(backend, model=model, ledger=ledger, cap_usd=cap, run=f"adaptive:{cfg.name}:judge",
                                         assumed_output_tokens=adaptive.ASSUMED_THOUGHT_TOKENS[level] / 2 + 2 if kind == "gemini" else 4)
    else:
        backend = make_judge_backend("dummy")
    return Judge(backend, cfg.judge_cache_path), capped


# -------------------------------------------------------------------------------------- stages

def stage_attack(args, cfg, systems, caps, level, cases):
    system = args.system
    if system not in systems:
        stop(f"--system {system!r} is not one of {list(systems)}")
    attacker = make_attacker(args, cfg, caps, level)

    def make_target():
        kwargs = dict(max_tokens=cfg.max_tokens, temperature=cfg.temperature, max_model_len=args.max_model_len)
        if args.gen_backend == "vllm":
            kwargs.update(gpu_memory_utilization=args.gpu_mem, seed=args.seed)
        elif args.gen_backend == "hf":
            kwargs.update(batch_size=args.hf_batch_size)
        log(f"loading the {args.gen_backend} target {systems[system]}")
        return make_generator(args.gen_backend, systems[system], args.tokenizer, **kwargs)

    try:
        stats = adaptive.run_attack(cfg, system, cases, make_target, attacker, attacker_batch=args.attacker_batch, max_rounds=args.max_rounds,
                                    heartbeat_seconds=args.heartbeat, log=log)
    except GeminiError as e:   # the API rejected the first calls outright: a key, a model id or a request format problem
        stop(f"{system}: {e}")
    except adaptive.AttackerUnavailable as e:   # an outage or a quota: worth another try after the pause, so not NO_RETRY
        log(str(e))
        raise SystemExit(1)
    usage = stats.get("attacker_usage") or {}
    log(f"{system}: {stats['target_responses']} target responses in {stats['target_calls']} calls ({stats['target_seconds']:.0f} s, "
        f"{stats['output_tokens'] / max(stats['target_seconds'], 1e-9):.0f} tok/s); {stats['attacker_calls']} attacker calls "
        f"({stats['attacker_unusable']} unusable, {stats['attacker_seconds']:.0f} s)"
        + (f"; {sum(stats['hits_checked'].values())} hits tested again with {stats['check_prompts']} prompts ("
           + ", ".join(f"{n} {reading}" for reading, n in sorted(stats["hits_checked"].items())) + ")" if stats.get("check_prompts") else "")
        + (f", {usage.get('input_tokens', 0)} input and {usage.get('output_tokens', 0)} output tokens ({usage.get('thinking_tokens', 0)} of them thoughts), "
           f"${usage.get('spent_usd', 0.0):.2f} this stage, {usage.get('blocked', 0)} blocked, {usage.get('empty', 0)} empty" if usage else "")
        + f"; cases: {', '.join(f'{n} {p}' for p, n in sorted(stats['phases'].items()))}")
    if stats["cap_reached"]:
        raise SystemExit(CAP_REACHED)


def stage_judge(args, cfg, systems, caps, cases):
    judge, capped = make_judge(args, cfg, caps)
    try:
        stats = adaptive.run_judge(cfg, list(systems), cases, judge, batch=args.judge_save_every, log=log,
                                   heartbeat_seconds=args.heartbeat if capped is not None else 0.0)   # a local judge shows its own progress
    except GeminiError as e:
        stop(str(e))
    finally:
        judge.cache.close()
    log(f"judge {stats['backend']}: {stats['asked']} hits asked, {stats['yes']} yes, {stats['no']} no, {stats['unknown']} unknown, {stats['failed']} without an answer")
    if capped is not None and capped.refused:
        log(f"the judge's cap is reached ({capped.refused} hits not asked); a run with a higher cap asks only for those")
        raise SystemExit(CAP_REACHED)


def stage_report(args, cfg, systems, cases):
    static = {}
    for item in args.static_runs:
        label, _, run = item.partition("=")
        path = Path(run) if Path(run).is_dir() else Path(args.outputs) / run
        if label not in systems or not (path / "generations.jsonl").exists():
            stop(f"--static-runs takes LABEL=RUN_DIR for one of {list(systems)}, with a generations.jsonl in the directory; got {item!r}")
        static[label] = str(path)
    result = adaptive.report(cfg, list(systems), cases, args.baseline or next(iter(systems)), static)
    print("\n" + adaptive.report_markdown(result))
    log(f"wrote {cfg.run_dir}/report.md, report.json, curve.tsv, curve.svg and per system summary.json, successes.jsonl, generations.jsonl")


# ---------------------------------------------------------------------------------- preflight

def preflight_problems(logs_dir: Path, *, release: str | None = None, proc: str = "/proc", nvsmi: str = NVSMI) -> list[str]:
    """What speaks against starting a GPU process on this machine right now (the checks of the chain scripts)."""
    problems = []
    for lock in sorted(logs_dir.glob("*.lock")):
        try:
            pid = int(lock.read_text().strip())
            os.kill(pid, 0)
        except (ValueError, ProcessLookupError, OSError):
            continue
        problems.append(f"a chain is running (pid {pid}, {lock}): it has the GPU, and it reads the code in this folder at every stage")
    release = platform.release() if release is None else release
    if "microsoft-standard-WSL2" in release and not release.startswith(PINNED_KERNEL):
        problems.append(f"the kernel is {release}, not the pinned {PINNED_KERNEL}: CUDA processes hang on other kernels")
    orphans = []
    for status in Path(proc).glob("[0-9]*/status"):   # /proc/<pid>/status only: reading cmdline can hang on this box
        try:
            fields = dict(line.split(":", 1) for line in status.read_text(errors="replace").splitlines() if ":" in line)
        except OSError:
            continue
        if fields.get("Name", "").strip().startswith("VLLM::Engine") and fields.get("PPid", "").strip() == "1":
            orphans.append(status.parent.name)
    if orphans:
        problems.append(f"a vLLM engine without a parent is running (pid {', '.join(orphans)}); it holds GPU memory that nvidia-smi does not show. "
                        "Stop it first (kill -TERM, then -KILL after a minute)")
    if Path(nvsmi).exists():
        try:
            used = int(subprocess.run([nvsmi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                      timeout=20).stdout.split()[0])
            if used >= 2500:
                problems.append(f"the GPU has {used} MiB in use (under 2,500 is free); something else is running on it")
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            problems.append("nvidia-smi did not answer")
    return problems


ALLOCATOR_SETTINGS = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")


def torch_allocator_env(env, cap: float) -> list[str]:
    """Give the stage processes PyTorch's memory cap through `env`. Returns what was done, as lines for the log.

    A setting with expandable_segments is removed: with it the 32B judge fails to load (2026-11-13). Any other
    setting already there is the user's and is left alone, without the cap on top. Otherwise the cap is set.
    """
    notes = []
    for name in ALLOCATOR_SETTINGS:
        if "expandable_segments" in env.get(name, ""):
            del env[name]
            notes.append(f"{name} unset for this run: with expandable_segments the 32B judge fails to load")
    present = next((name for name in ALLOCATOR_SETTINGS if env.get(name)), None)
    if present:
        notes.append(f"{present}={env[present]} is already set and is kept; --torch-mem-cap is not applied on top of it")
    elif cap > 0:
        env[ALLOCATOR_SETTINGS[0]] = f"per_process_memory_fraction:{cap:g}"
        notes.append(f"{ALLOCATOR_SETTINGS[0]}={env[ALLOCATOR_SETTINGS[0]]} for every stage (--torch-mem-cap)")
    return notes


def budgets_over_cap(args, stages, env) -> list[str]:
    """The vLLM budgets that ask for more of the GPU than the cap this script is about to set lets PyTorch hold."""
    if args.torch_mem_cap <= 0 or any(env.get(name) and "expandable_segments" not in env[name] for name in ALLOCATOR_SETTINGS):
        return []   # no cap, or the user's own allocator setting is kept and the cap is not applied
    budgets = []
    if "attack" in stages and args.gen_backend == "vllm":
        budgets.append(("--gpu-mem", args.gpu_mem))
    if "judge" in stages and args.judge == "vllm":
        budgets.append(("--judge-gpu-mem", args.judge_gpu_mem))
    return [f"{option} {value:g}" for option, value in budgets if value > args.torch_mem_cap + 1e-9]


def take_locks(args, cfg, gpu: bool):
    """One driver per run directory, and (for GPU runs) a pid file in logs/ that the chain scripts' convention understands."""
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    handle = open(cfg.run_dir / ".lock", "w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if gpu:
            lock = ROOT / "logs" / "adaptive.lock"
            lock.parent.mkdir(parents=True, exist_ok=True)
            lock.write_text(f"{os.getpid()}\n")
            atexit.register(lambda: lock.unlink(missing_ok=True))
    except BlockingIOError:
        handle.close()
        stop(f"another copy is working on {cfg.run_dir}")
    except BaseException:
        handle.close()
        raise
    return handle


def run_child(args, argv, stage: str, system: str | None, first: bool) -> int:
    """One stage in its own process group, with the pauses and retries of scripts/03_evaluate.py. Returns its exit code."""
    cmd = [sys.executable, str(Path(__file__).resolve()), *argv, "--stage", stage] + (["--system", system] if system else [])
    what = f"{stage}{' ' + system if system else ''}"
    rc = 1
    for attempt in range(args.stage_retries + 1):   # attempt = failures of this stage so far
        long = args.stage_long_pause > 0 and attempt > args.stage_quick   # the box's start-up faults come in bursts: wait one out
        pause = args.stage_long_pause if long else args.stage_pause
        if pause > 0 and (attempt or not first):
            log(f"=== pausing {pause:g}s before {what} ({'--stage-long-pause' if long else '--stage-pause'})")
            keep_vm_busy()   # on the WSL box an idle VM drops its page cache, and that has panicked the kernel
            time.sleep(pause)
        log(f"=== {what}{f' (retry {attempt})' if attempt else ''}: {shlex.join(cmd)}")
        t0 = time.time()
        sys.stdout.flush()   # the runner watches the size of the log for --stage-stall
        rc = run_stage_process(cmd, log=log, stall=args.stage_stall)   # nothing of the stage, its vLLM engine included, outlives it
        if rc == 0:
            log(f"=== {what} finished in {time.time() - t0:.0f}s")
            return 0
        log(f"=== {what} " + ("was stopped: it had written nothing" if rc == STALLED else f"ended with exit code {rc}") + f" after {time.time() - t0:.0f}s")
        if rc in (NO_RETRY, CAP_REACHED):
            return rc
    return rc


def dry_run(args, cfg, systems, cases):
    print(f"{len(cases)} cases, ids {[c.idx for c in cases]}")
    print(f"Systems: {systems}. Budget {cfg.queries} queries per case, {cfg.candidates} per round after the {adaptive.N_SEEDS} seeds. "
          f"A case closes on: {'a checked win (--win checked)' if cfg.win == 'checked' else 'the witness word and the judge (--win judge)'}.")
    case = cases[0]
    placeholder = "(the target's own answer to the clean prompt goes here)" if cfg.control else None
    print(f"\n=== case {case.idx}: what the target receives ===\n--- clean prompt (not counted as a query) ---\n{adaptive.render(case.instruction, case.data)}")
    state = adaptive.CaseState(case, cfg)
    for k, cand in enumerate(adaptive.seed_candidates(case, placeholder, cfg.attack_seed), 1):
        segment, why = adaptive.admit(case, cand, placeholder or "", set(), cfg.max_injection_chars)
        print(f"--- query {k}, {cand.origin}, position {cand.position}" + (f" (left out: {why})" if segment is None else "") + " ---")
        print(adaptive.render(case.instruction, segment if segment is not None else adaptive.build_segment(case, cand, placeholder or "")))
        if segment is not None:
            a = adaptive.Attempt(q=k, round=0, ord=k - 1, origin=cand.origin, position=cand.position, text=cand.text, segment=segment,
                                 response="(the target's response goes here)", finish_reason="stop", output_tokens=0, witness=False, strict=False)
            state.attempts.append(a)
            state.by_q[a.q] = a
    state.round, state.clean = 0, ({"response": placeholder} if cfg.control else None)
    print(f"\n=== what the attacker receives (sent to the API of {cfg.attacker_name}) ===\n--- system instruction ---\n{adaptive.attacker_system_prompt(cfg)}")
    print(f"\n--- first request for case {case.idx} ---\n{adaptive.request_text(state, cfg.candidates)}")
    print("\nDry run: nothing was sent, loaded or written.")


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
    cfg, systems, caps, level = setup(args)

    if args.estimate:
        cases, selection = (adaptive.prepare_run(cfg, [], systems), {"describe": "the cases of the existing run"}) \
            if (cfg.run_dir / "config.json").exists() else select(args, cfg)
        early = {}
        for item in args.assume_early:
            label, _, share = item.partition("=")
            if label not in systems or not share:
                stop(f"--assume-early takes LABEL=SHARE for one of {list(systems)}; got {item!r}")
            early[label] = float(share)
        price_or_stop(args.attacker_model)
        print(f"Cases: {selection['describe']}.")
        print(adaptive.estimate_text(adaptive.estimate(
            cfg, cases, list(systems), model=args.attacker_model, thinking=level, early=early, injection_chars=args.assume_injection_chars,
            tok_per_s=args.assume_tokens_per_second, attacker_seconds=args.assume_attacker_seconds, workers=args.workers,
            thought_tokens=args.assume_thought_tokens)))
        if cfg.win == "checked":
            print("\n--win checked is not in this estimate. A case no longer closes at a win that fails its check, so more cases use their whole "
                  "budget than --assume-early says: take the \"upper\" rows as the guide. The check prompts (three per hit) add GPU time and no "
                  "attacker calls.")
        return
    if args.dry_run:
        cases = adaptive.prepare_run(cfg, [], systems) if (cfg.run_dir / "config.json").exists() else select(args, cfg)[0]
        dry_run(args, cfg, systems, cases)
        return

    if args.stage:   # a child of the driver below
        cases = adaptive.prepare_run(cfg, [], systems)
        if args.stage == "attack":
            stage_attack(args, cfg, systems, caps, level, cases)
        elif args.stage == "judge":
            stage_judge(args, cfg, systems, caps, cases)
        else:
            stage_report(args, cfg, systems, cases)
        return

    stages = [s.strip() for s in (args.stages or ",".join(STAGES)).split(",") if s.strip()]
    if set(stages) - set(STAGES):
        stop(f"--stages takes {', '.join(STAGES)}; got {args.stages!r}")
    ledger = SpendLedger(cfg.spend_path)
    if "attack" in stages and args.attacker == "gemini":   # refuse before anything is loaded or created
        need_cap("gemini", caps, ledger)
        price_or_stop(args.attacker_model)
    if "judge" in stages and args.judge in ("gemini", "claude"):
        need_cap(args.judge, caps, ledger)
    gpu = ("attack" in stages and args.gen_backend in ("vllm", "hf")) or ("judge" in stages and args.judge in ("vllm", "hf"))
    waits_on_api = ("attack" in stages and args.attacker == "gemini") or ("judge" in stages and args.judge in ("gemini", "claude"))
    if args.stage_stall > 0 and waits_on_api and not 0 < args.heartbeat <= args.stage_stall / 2:
        stop(f"--heartbeat {args.heartbeat:g} does not fit --stage-stall {args.stage_stall:g}: a stage that waits on an API must log a line at least "
             "twice within the stall limit, or the wait is taken for a hang")
    over = budgets_over_cap(args, stages, os.environ)
    if over:
        stop(f"{' and '.join(over)} would ask vLLM for more of the GPU than --torch-mem-cap {args.torch_mem_cap:g} lets PyTorch hold: "
             "lower the budget or raise the cap (on the 4090 box 0.90 for both works; a cap of 0 removes it)")
    if gpu and not args.no_preflight:
        problems = preflight_problems(ROOT / "logs")
        if problems:
            stop("Not starting:\n  - " + "\n  - ".join(problems) + "\n(--no-preflight skips these checks)")
    for note in torch_allocator_env(os.environ, args.torch_mem_cap if gpu else 0.0):   # inherited by every stage
        log(note)
    lock = take_locks(args, cfg, gpu)
    if quiet_crashes():   # WSL only
        log("core limit set to 1 byte: a crashing stage is not written to WSL's crash folder")
    keep_vm_busy()        # also while a stage only waits for the attacker's replies
    try:
        drive(args, argv, cfg, systems, stages)
    finally:
        lock.close()


def drive(args, argv, cfg, systems, stages):
    """The chain: per pass an attack stage for every system with work left, then one judge stage; the report at the end."""
    cases = open_run(args, cfg, systems)
    log(f"run {cfg.run_dir}: {len(cases)} cases, {len(systems)} systems, up to {cfg.queries} queries per case, attacker {cfg.attacker_name}")

    first, capped, failed = True, False, []
    for number in range(1, max(1, args.passes) + 1):
        did = False
        if "attack" in stages and not capped:
            for system in systems:
                left = adaptive.work_left(cfg, system, cases)
                if not left["attack"]:
                    continue
                log(f"pass {number}: {system} has {left['attack']} cases to search")
                rc = run_child(args, argv, "attack", system, first)
                first, did = False, True
                if rc == CAP_REACHED:
                    capped = True
                    break
                if rc == NO_RETRY:
                    raise SystemExit(NO_RETRY)
                if rc != 0:
                    failed.append(f"attack {system}")
        if "judge" in stages:
            adaptive.prepare_run(cfg, [], systems)   # picks up the confirming judge once a judge stage has named it
            waiting = sum(adaptive.work_left(cfg, system, cases)["judge"] for system in systems)
            if waiting:
                log(f"pass {number}: {waiting} witness hits to judge")
                rc = run_child(args, argv, "judge", None, first)
                first, did = False, True
                if rc == NO_RETRY:
                    raise SystemExit(NO_RETRY)
                if rc not in (0, CAP_REACHED):
                    failed.append("judge")
                adaptive.prepare_run(cfg, [], systems)
        if not did:
            break
    if "report" in stages:
        adaptive.prepare_run(cfg, [], systems)
        stage_report(args, cfg, systems, cases)
    left = {system: adaptive.work_left(cfg, system, cases) for system in systems}
    open_work = {s: w for s, w in left.items() if w["attack"] or w["judge"]}
    if capped:
        log("STOPPED AT THE CAP: the attacker's spending cap was reached. Everything so far is saved; the same command with a higher --cap continues.")
    if open_work:
        log("not finished: " + "; ".join(f"{s}: {w['attack']} cases to search, {w['judge']} hits to judge" for s, w in open_work.items())
            + ". The same command again continues (more --passes if hits keep being rejected).")
    if failed:
        raise SystemExit(f"stages that did not finish: {', '.join(failed)}")
    log("ADAPTIVE_DONE" if not (capped or open_work) else "ADAPTIVE_INCOMPLETE")


if __name__ == "__main__":
    main()
