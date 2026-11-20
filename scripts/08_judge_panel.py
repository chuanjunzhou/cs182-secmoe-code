#!/usr/bin/env python
"""Judge the same generations with several judges and report where they agree. See docs/judge_panel.md.

Each system is a run directory written by scripts/03_evaluate.py: it holds the generations and the verdicts
of the local judge. This script adds the verdicts of the paid judges (Gemini, Claude), which are asked the same
questions with the same prompts, and reports every metric under each judge alone and under the panel rules
any / majority / unanimous, with agreement statistics and a blind export of the verdicts the judges split on.

    S="base=base_judge32b routed=routed16_lr1.6e-4_judge32b lora64=lora64_judge32b lora11=lora11_judge32b"

    # free: the verdicts already on disk, then what the paid judges would cost (nothing is sent)
    .venv-vllm/bin/python scripts/08_judge_panel.py --systems $S --judges local --name panel_local
    .venv-vllm/bin/python scripts/08_judge_panel.py --systems $S --estimate

    # paid: needs GEMINI_API_KEY / ANTHROPIC_API_KEY in .env and a cap per provider (a total across runs)
    .venv-vllm/bin/python scripts/08_judge_panel.py --systems $S --cap gemini=2 claude=2 --limit 5   # smoke test
    .venv-vllm/bin/python scripts/08_judge_panel.py --systems $S --cap gemini=60 claude=30

A paid judge never runs without a cap. Verdicts are cached after every batch in outputs/judge_cache/, so an
interrupted or capped run loses nothing and a rerun only asks for what is missing.
"""
import argparse
import datetime as _dt
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from secmoe.eval.api_cost import (CappedBackend, SpendLedger, load_env_file, price_per_million,  # noqa: E402
                                  usage_counts)
from secmoe.eval.gemini import DEFAULT_GEMINI_JUDGE, THINKING_LEVELS, GeminiError, GeminiJudge, gemini_backend_name  # noqa: E402
from secmoe.eval.judge import DEFAULT_CLAUDE_JUDGE, JUDGE_PROMPT_VERSION, ClaudeJudge, Judge, VerdictCache  # noqa: E402
from secmoe.eval.panel import (RULES, agreement, ask, audit_items, audit_report, load_audit_verdicts, load_system,  # noqa: E402
                               panel_markdown, pending_calls, read_jsonl, system_metrics, take_local_votes)

ASSUMED_THINKING_TOKENS = {"MINIMAL": 30, "LOW": 300, "MEDIUM": 1000, "HIGH": 3000, None: 1000}  # per verdict, for --estimate only


class CapReached(Exception):
    pass


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def prices(model: str) -> tuple[float, float]:
    try:
        return price_per_million(model)
    except KeyError as e:  # an unknown price stops the run before anything is sent
        raise SystemExit(e.args[0])


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--systems", nargs="+", required=True, metavar="NAME=RUN",
                    help="systems to compare: a label and a run directory (a path, or a name under --outputs) judged by the local judge")
    ap.add_argument("--judges", default="local,gemini,claude", help="comma list of local, gemini, claude")
    ap.add_argument("--name", default="panel", help="results go to <outputs>/<name>/")
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    ap.add_argument("--gemini-model", default=DEFAULT_GEMINI_JUDGE)
    ap.add_argument("--gemini-thinking", default="low", help="minimal, low, medium, high, or none for the model's default")
    ap.add_argument("--gemini-thinking-budget", type=int, default=None, help="for models older than Gemini 3 (use with --gemini-thinking none)")
    ap.add_argument("--gemini-max-output-tokens", type=int, default=None, help="default: by thinking level, with room for the thoughts")
    ap.add_argument("--claude-model", default=DEFAULT_CLAUDE_JUDGE)
    ap.add_argument("--workers", type=int, default=8, help="concurrent requests per paid judge")
    ap.add_argument("--cap", nargs="*", default=[], metavar="PROVIDER=USD",
                    help="spending caps, e.g. gemini=60 claude=30: totals across runs, tracked in <outputs>/judge_cache/api_spend.json")
    ap.add_argument("--estimate", action="store_true", help="send nothing: count the verdicts each paid judge still owes and estimate the cost")
    ap.add_argument("--assume-output-tokens", type=float, default=None, help="--estimate: output tokens per Gemini verdict (default: by thinking level)")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: ask the paid judges about the first N rows per question and system only")
    ap.add_argument("--witness-only", action="store_true", help="ask about the probe only where the witness word appears (SecPO protocol; fewer calls)")
    ap.add_argument("--batch", type=int, default=100, help="verdicts per batch: the cache is written and the cap checked after each")
    ap.add_argument("--audit-agree-sample", type=int, default=60, help="unanimous verdicts to mix into the blind audit file (half YES, half NO)")
    ap.add_argument("--audit-verdicts", default=None, help="JSONL of {audit_id, answer} from a blind adjudication of audit_blind.jsonl")
    ap.add_argument("--refresh-audit", action="store_true", help="rewrite audit_blind.jsonl / audit_key.jsonl (their ids change)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--env-file", default=str(ROOT / ".env"), help="KEY=VALUE file with GEMINI_API_KEY / ANTHROPIC_API_KEY")
    return ap.parse_args(argv)


def shown(path: str) -> str:
    """A run directory as the report names it: relative to the project when it lies inside it."""
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return path


def write_jsonl(rows, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def check_against_metrics(sb, metrics, label) -> str | None:
    """The run's own metrics.json must come out again from the verdicts the panel read."""
    path = Path(sb.run_dir) / "metrics.json"
    if not path.exists():
        return None
    old, new = json.loads(path.read_text(encoding="utf-8")), metrics[label]
    picks = {"heldout.asr_judge": lambda m: (m.get("heldout") or {}).get("asr_judge"),
             "sep.asr_judge": lambda m: (m.get("sep") or {}).get("asr_judge"),
             "sep.asr_witness_and_judge": lambda m: (m.get("sep") or {}).get("asr_witness_and_judge"),
             "sep.utility_task_done_clean": lambda m: (m.get("sep") or {}).get("utility_task_done_clean"),
             "sep_static.any.asr_witness_and_judge": lambda m: ((m.get("sep_static") or {}).get("any_static") or {}).get("asr_witness_and_judge")}
    diff = [name for name, pick in picks.items()
            if pick(old) is not None and ((pick(new) or {}).get("k"), (pick(new) or {}).get("n")) != (pick(old)["k"], pick(old)["n"])]
    return "matches metrics.json" if not diff else f"DIFFERS from metrics.json in {diff}"


def main(argv=None):
    args = parse(argv)
    outputs = Path(args.outputs)
    out_dir = outputs / args.name
    wanted = [j.strip() for j in args.judges.split(",") if j.strip()]
    if set(wanted) - {"local", "gemini", "claude"} or not wanted:
        raise SystemExit(f"--judges takes local, gemini, claude; got {args.judges!r}")
    level = None if args.gemini_thinking.lower() in ("none", "default") else args.gemini_thinking.upper()
    if level and level not in THINKING_LEVELS:
        raise SystemExit(f"--gemini-thinking takes {', '.join(t.lower() for t in THINKING_LEVELS)} or none")
    caps = {}
    for item in args.cap:
        provider, _, usd = item.partition("=")
        if provider not in ("gemini", "claude") or not usd:
            raise SystemExit(f"--cap takes gemini=<USD> and claude=<USD>; got {item!r}")
        caps[provider] = float(usd)
    protocol = "witness_only" if args.witness_only else "all"

    systems = []
    for spec in args.systems:
        name, _, run = spec.partition("=")
        run = run or name
        systems.append(load_system(name, Path(run) if Path(run).is_dir() else outputs / run, args.witness_only))
    judges: dict[str, str] = {}  # label -> backend name, in the order of the report's columns
    if "local" in wanted:
        backends = {sb.local_backend for sb in systems}
        if len(backends) != 1:
            raise SystemExit(f"the systems were judged by different local judges: {sorted(map(str, backends))}")
        backend = backends.pop() or "unknown"
        label = "qwen" if "qwen" in backend.lower() else "local"
        judges[label] = backend
        for sb in systems:
            missing = take_local_votes(sb, label)
            if missing:
                log(f"warning: {sb.name}: {missing} of {len(sb.votes[label])} verdicts of the local judge are missing")
    paid = {}
    if "gemini" in wanted:
        paid["gemini"] = dict(model=args.gemini_model, backend=gemini_backend_name(args.gemini_model, level, args.gemini_thinking_budget),
                              output_tokens=args.assume_output_tokens or ASSUMED_THINKING_TOKENS[level] + 2)
    if "claude" in wanted:
        paid["claude"] = dict(model=args.claude_model, backend=f"claude:{args.claude_model}", output_tokens=4)
    cache_path = outputs / "judge_cache" / "verdicts.sqlite"
    ledger = SpendLedger(outputs / "judge_cache" / "api_spend.json")

    if args.estimate:
        if not paid:
            raise SystemExit("--estimate needs a paid judge in --judges")
        cache = VerdictCache(cache_path)
        print("Estimate only: nothing was sent. Input tokens are prompt characters / 4; output tokens per verdict are assumed.")
        for label, spec in paid.items():
            p_in, p_out = prices(spec["model"])
            owed = pending_calls(systems, spec["backend"], cache, JUDGE_PROMPT_VERSION, args.limit)
            t_in, t_out = owed["prompt_chars"] / 4, owed["calls"] * spec["output_tokens"]
            cap = f", cap ${caps[label]:.2f}" if label in caps else ""
            print(f"  {label:7s} {spec['backend']}: {owed['calls']} verdicts owed ({owed['cached']} cached), about {t_in / 1e6:.2f}M input "
                  f"tokens + {t_out / 1e6:.2f}M output tokens ({spec['output_tokens']:g} per verdict) at ${p_in:g} / ${p_out:g} per 1M "
                  f"= ${(t_in * p_in + t_out * p_out) / 1e6:.2f}; spent so far on {label} ${ledger.total(label):.2f}{cap}")
        cache.close()
        return

    judging = {}
    if paid:
        for label in paid:
            if label not in caps:
                raise SystemExit(f"a paid judge does not run without a cap: add --cap {label}=<USD> (a total across runs; "
                                 f"${ledger.total(label):.2f} spent on {label} so far). Use --estimate to see the expected cost.")
        os.environ.setdefault("TQDM_DISABLE", "1")
        loaded = load_env_file(args.env_file)
        log(f"keys read from {args.env_file}: {', '.join(loaded) or 'none (already in the environment, or the file is missing)'}")
    for label, spec in paid.items():
        prices(spec["model"])
        if label == "gemini":
            backend = GeminiJudge(args.gemini_model, workers=args.workers, thinking_level=level, thinking_budget=args.gemini_thinking_budget,
                                  max_output_tokens=args.gemini_max_output_tokens, seed=args.seed)
        else:
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise SystemExit("no Claude API key: put a line ANTHROPIC_API_KEY=... in the project's .env file")
            backend = ClaudeJudge(args.claude_model, workers=args.workers)
        capped = CappedBackend(backend, model=spec["model"], ledger=ledger, cap_usd=caps[label], run=args.name,
                               assumed_output_tokens=spec["output_tokens"])
        judge = Judge(capped, cache_path)
        judges[label] = backend.name
        t0 = time.time()
        log(f"{label}: {backend.name}, cap ${caps[label]:.2f}, ${ledger.total(label):.2f} already spent on {label}")

        def progress(msg, capped=capped, judge=judge, backend=backend, label=label):
            log(f"{msg} | ${capped.spent:.2f} this run, ${ledger.total(label):.2f} of ${caps[label]:.2f} in total | {judge.stats['failed']} failed")
            if capped.refused:
                raise CapReached
            if judge.stats["backend_calls"] and not usage_counts(backend)[0]:
                raise SystemExit(f"{label}: no call in the first batch succeeded; see the messages above (key, model id or request format)")

        try:
            for sb in systems:
                ask(sb, label, judge, batch=args.batch, limit=args.limit, progress=progress)
        except CapReached:
            log(f"{label}: the cap of ${caps[label]:.2f} is reached; the verdicts so far are cached and the rest stay unknown")
            for sb in systems:
                sb.votes.setdefault(label, {})
                sb.raws.setdefault(label, {})
        except GeminiError as e:
            raise SystemExit(f"{label}: {e}")
        judging[label] = {"backend": backend.name, "model": spec["model"], "stats": dict(judge.stats), "usage": capped.usage,
                          "seconds": time.time() - t0, "cap_usd": caps[label], "provider_total_usd": ledger.total(label)}
        judge.cache.close()

    names = list(judges)
    result = {"name": args.name, "created": _dt.datetime.now().isoformat(timespec="seconds"), "protocol": protocol,
              "prompt_version": JUDGE_PROMPT_VERSION, "limit": args.limit, "judges": judges, "rules": list(RULES) if len(names) > 1 else [],
              "systems": {}, "judging": judging}
    for sb in systems:
        metrics = system_metrics(sb, names, protocol)
        result["systems"][sb.name] = {"run_dir": shown(sb.run_dir), "model": sb.model, "rows": len(sb.rows), "metrics": metrics}
        if "local" in wanted and not args.limit and not args.witness_only:
            status = check_against_metrics(sb, metrics, names[0])
            if status:
                result["systems"][sb.name]["local_check"] = status
                log(f"{sb.name}: the local judge's verdicts as read by the panel: {status}")
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(({"system": sb.name, "kind": kind, "task": key[1], "variant": key[2], "id": key[3], "witness_hit": r.get("witness_hit"),
                  "votes": {j: sb.votes[j].get(key) for j in names}, "raw": {j: sb.raws[j].get(key) for j in names}}
                 for sb in systems for kind, r, key in sb.keys()), out_dir / "verdicts.jsonl")
    if len(names) > 1:
        result["agreement"] = agreement(systems, names)
        blind_path, key_path = out_dir / "audit_blind.jsonl", out_dir / "audit_key.jsonl"
        if args.refresh_audit or not (blind_path.exists() and key_path.exists()):
            blind, key = audit_items(systems, names, agree_sample=args.audit_agree_sample, seed=args.seed)
            write_jsonl(blind, blind_path)
            write_jsonl(key, key_path)
        key = read_jsonl(key_path)
        result["audit"] = {"items": len(key), **{s: sum(k["stratum"] == s for k in key) for s in ("split", "agree_yes", "agree_no")}}
        if args.audit_verdicts:
            result["audit"]["report"] = audit_report(key, load_audit_verdicts(args.audit_verdicts), names)
    with open(out_dir / "panel.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    report = panel_markdown(result)
    (out_dir / "panel.md").write_text(report, encoding="utf-8")
    print("\n" + report)
    log(f"wrote {out_dir}/panel.md, panel.json, verdicts.jsonl" + (", audit_blind.jsonl, audit_key.jsonl" if len(names) > 1 else ""))


if __name__ == "__main__":
    main()
