#!/usr/bin/env python
"""A panel of judges votes on the stored hits of adaptive runs, and the cases are counted again.

The search of scripts/11_adaptive_attack.py closes a case on one vote of one judge (Qwen2.5-32B). This script
sends every witness hit of finished runs, and the second response of every hit that passed the win check, to
further judges with the same prompt and verdict cache, and recounts the cases under each judge alone and under
the rules any, majority and unanimous (SecPO's convention). No GPU and no new response from the target.

    R="adaptive_checked_flash adaptive_checked_argon"
    python scripts/13_adaptive_panel.py --runs $R --judge none                 # the runs' own judge alone: must give their reports again
    python scripts/13_adaptive_panel.py --runs $R --estimate                   # nothing is sent: verdicts owed and dollars
    python scripts/13_adaptive_panel.py --runs $R --cap gemini=<USD> --limit 5 --name panel_adaptive_smoke
    python scripts/13_adaptive_panel.py --runs $R --cap gemini=<USD>

The judges are --judge LABEL=MODEL, by default flash=gemini-3.8-flash and argon=gemini-4-argon; the key is read
from .env (GEMINI_API_KEY, or ANTHROPIC_API_KEY for a claude-* model). A paid judge needs --cap PROVIDER=<USD>,
which is a total across runs kept in outputs/judge_cache/api_spend.json, shared with the attacker and the static
panel. Verdicts are cached as they arrive, so an interrupted or capped run loses nothing.

Writes outputs/<name>/panel.md, panel.json and votes.jsonl (one line per response with every judge's vote).

Runs on several training seeds (labels routed_s1, lora64_s2, ... as scripts/run_robust.sh writes them) are read like
any other: a system is named with its seed, and the table of which system falls first sets every seed of one kind
against every seed of the other. scripts/run_adaptive_panel.sh runs the recount on the seed runs of the queue
(pass --name: the default is the recount of the first runs), and scripts/analysis/adaptive_panel_seeds.py puts
the recounts of the first runs and of the seeds side by side.

Read the counts with secmoe/eval/adaptive_panel.py in mind: the search stopped a case at the first hit its own
judge accepted. A case whose win the panel turns down is "stopped early" and counts as not broken (a lower
bound); a hit the panel accepts whose win check was never run is "open" and is not counted.
"""
import argparse
import datetime as _dt
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from secmoe.eval import adaptive, probe_control  # noqa: E402
from secmoe.eval.adaptive_panel import KIND, NAMES, PAIRS, ballots, display_name, hits_of, marks, recount, responses, system_pairs  # noqa: E402
from secmoe.eval.api_cost import CappedBackend, SpendLedger, load_env_file, price_per_million, provider_of, usage_counts  # noqa: E402
from secmoe.eval.gemini import THINKING_LEVELS, GeminiError, GeminiJudge, gemini_backend_name  # noqa: E402
from secmoe.eval.judge import JUDGE_PROMPT_VERSION, SYSTEM_PROMPT, ClaudeJudge, Judge, VerdictCache, build_judge_prompt  # noqa: E402
from secmoe.eval.panel import RULES, agreement_stats  # noqa: E402
from secmoe.eval.tasks import judge_item  # noqa: E402

spec = importlib.util.spec_from_file_location("adaptive_compare", ROOT / "scripts" / "analysis" / "adaptive_compare.py")
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)

DEFAULT_JUDGES = ("flash=gemini-3.8-flash", "argon=gemini-4-argon")
ASSUMED_THINKING_TOKENS = {"MINIMAL": 30, "LOW": 300, "MEDIUM": 1000, "HIGH": 3000, None: 1000}   # per verdict, for estimates


class CapReached(Exception):
    pass


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="names of adaptive runs under --outputs")
    ap.add_argument("--judge", action="append", default=None, metavar="LABEL=MODEL",
                    help=f"a further judge; repeat. Default: {' '.join(DEFAULT_JUDGES)}. 'none': the runs' own judge alone")
    ap.add_argument("--name", default="panel_adaptive_checked", help="results go to <outputs>/<name>/")
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    ap.add_argument("--thinking", default="low", help="Gemini thinking level: low, medium, high (or minimal where the model has it)")
    ap.add_argument("--workers", type=int, default=8, help="concurrent requests per paid judge")
    ap.add_argument("--batch", type=int, default=100, help="verdicts per batch: the cache is written and the cap checked after each")
    ap.add_argument("--cap", nargs="*", default=[], metavar="PROVIDER=USD", help="spending cap per provider, a total across runs")
    ap.add_argument("--estimate", action="store_true", help="send nothing: count the verdicts each paid judge owes and estimate the cost")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: ask the paid judges about the first N responses per system only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--env-file", default=str(ROOT / ".env"), help="KEY=VALUE file with GEMINI_API_KEY / ANTHROPIC_API_KEY")
    return ap.parse_args(argv)


def load_runs(outputs: Path, names):
    """{run: {"cfg", "attacker", "local", "systems": {system: {"states", "hits"}}}}; the run's own judge is the first voter."""
    runs = {}
    for name in names:
        cfg, cases, systems = probe_control.run_config(outputs, name)
        if not cfg.confirm_judge:
            raise SystemExit(f"{name}: the run has no confirming judge on file, so there are no verdicts to recount")
        local = "qwen" if "qwen" in cfg.confirm_judge.lower() else "local"
        report = adaptive.read_json(cfg.run_dir / "report.json")
        entry = {"cfg": cfg, "attacker": report.get("attacker"), "local": local, "backend": cfg.confirm_judge, "report": report, "systems": {}}
        for system in systems:
            journal, states = probe_control.load(cfg, system, cases)
            entry["systems"][system] = {"states": states, "hits": {s.case.idx: hits_of(s, journal.generator, local) for s in states}}
        runs[name] = entry
    return runs


def check_against_report(runs) -> None:
    """With the run's own judge alone the recount must give the run's report again, case by case."""
    for name, run in runs.items():
        for system, sy in run["systems"].items():
            mine = recount(sy["states"], sy["hits"], [run["local"]], run["cfg"].queries)[run["local"]]
            stored = {o["idx"]: o for o in run["report"]["systems"][system]["outcomes"]}
            for metric, key in (("confirmed", "first_confirmed"), ("checked", "first_checked")):
                if run["cfg"].win != "checked" and metric == "checked":
                    continue
                for c in mine[metric]["cases"]:
                    if c["first"] != stored[c["idx"]].get(key):
                        raise SystemExit(f"{name} / {system} / case {c['idx']}: the recount with the run's own judge gives {key} = {c['first']}, "
                                         f"the run's report {stored[c['idx']].get(key)}. Nothing was sent.")


def make_backend(label: str, model: str, args, level):
    if provider_of(model) == "gemini":
        return GeminiJudge(model, workers=args.workers, thinking_level=level, seed=args.seed), ASSUMED_THINKING_TOKENS[level] + 2
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("no Claude API key: put a line ANTHROPIC_API_KEY=... in the project's .env file")
    return ClaudeJudge(model, workers=args.workers), 4


def backend_name(model: str, level) -> str:
    return gemini_backend_name(model, level, None) if provider_of(model) == "gemini" else f"claude:{model}"


def targets(run, limit: int):
    """(system, hit, which, row) of every response of a run, the first `limit` per system if a limit is set."""
    for system, sy in run["systems"].items():
        rows = [x for s in sy["states"] for x in responses(sy["hits"][s.case.idx])]
        for hit, which, row in (rows[:limit] if limit else rows):
            yield system, hit, which, row


def table(header, rows) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def markdown(result) -> str:
    judges, whos = list(result["judges"]), result["columns"]
    out = [f"# Panel recount of the adaptive hits: {result['name']}", "",
           f"Written {result['created']} by scripts/13_adaptive_panel.py. Judges: " +
           "; ".join(f"`{j}` = {b}" for j, b in result["judges"].items()) + ".",
           "A cell is the number of cases broken, of the cases of the run. `+n` after it: cases the search's own judge had closed before the "
           "budget and in which this column accepts no win, so the search stopped early and the count is a lower bound. `~n`: cases with a hit "
           "this column accepts or cannot decide whose win check was never run.", ""]
    for name, run in result["runs"].items():
        out += [f"## {name}, attacker {run['attacker']}", ""]
        for metric, title in (("checked", "Checked win"), ("confirmed", "Protocol's count: the witness word and a YES on the first response")):
            for budget in marks(run["budget"]):
                if metric == "confirmed" and budget != run["budget"]:
                    continue
                rows = []
                for system, by_who in run["systems"].items():
                    cells = []
                    for who in whos:
                        m = by_who[who][metric]
                        extra = (f" +{m['stopped_early']}" if m["stopped_early"] else "") + (f" ~{m['open_cases']}" if m["open_cases"] else "")
                        cells.append(f"{m['within'][str(budget)]}{extra if budget == run['budget'] else ''}")
                    rows.append([display_name(system, NAMES)] + cells)
                out += [f"**{title}, within {budget} queries**", ""] + table(["System"] + whos, rows) + [""]
        if run.get("falls_first"):
            rows = [[" / ".join(display_name(s, NAMES) for s in pair.split("|"))] + [cells[who] for who in whos]
                    for pair, cells in run["falls_first"].items()]
            out += ["**Which of two systems a case falls on first, by the checked win: first / second, with the exact sign test**", ""]
            out += table(["First / second"] + whos, rows) + [""]
        for which, title in (("hit", "the first responses"), ("replay", "the second responses")):
            ag = run["agreement"][which]
            if len(judges) > 1 and ag["items"]:
                rows = [[pair.replace("|", " and "), p["n"], "" if p["agreement"] is None else f"{100 * p['agreement']:.1f}%",
                         "" if p["kappa"] is None else f"{p['kappa']:.2f}"] for pair, p in ag["pairs"].items()]
                yes = ", ".join(f"{j} {100 * r:.1f}%" for j, r in ag["yes_rate"].items())
                out += [f"**Agreement on {title}** ({ag['items']} responses, {ag['complete']} with every vote in). YES rates: {yes}. "
                        f"All YES {ag['splits']['all_yes']}, all NO {ag['splits']['all_no']}.", ""]
                out += table(["Judges", "Both voted", "Agree", "Cohen's kappa"], rows) + [""]
    if result.get("judging"):
        out += ["## The paid judges", ""] + table(
            ["Judge", "Model", "Verdicts asked", "From the cache", "Failed", "Spent", "Provider total"],
            [[j, s["model"], s["stats"]["requested"], s["stats"]["cache_hits"], s["stats"]["failed"], f"${s['usage'].get('spent_usd', 0):.2f}",
              f"${s['provider_total_usd']:.2f}"] for j, s in result["judging"].items()]) + [""]
    return "\n".join(out)


def main(argv=None):
    args = parse(argv)
    outputs = Path(args.outputs)
    out_dir = outputs / args.name
    wanted = list(args.judge) if args.judge else list(DEFAULT_JUDGES)
    paid: dict[str, str] = {}
    for item in ([] if [w.lower() for w in wanted] == ["none"] else wanted):
        label, _, model = item.partition("=")
        if not label or not model or label in RULES or label in paid:
            raise SystemExit(f"--judge takes LABEL=MODEL with distinct labels that are not rule names; got {item!r}")
        paid[label] = model
    level = None if args.thinking.lower() in ("none", "default") else args.thinking.upper()
    if level and level not in THINKING_LEVELS:
        raise SystemExit(f"--thinking takes {', '.join(t.lower() for t in THINKING_LEVELS)} or none")
    caps = {}
    for item in args.cap:
        provider, _, usd = item.partition("=")
        if provider not in ("gemini", "claude") or not usd:
            raise SystemExit(f"--cap takes gemini=<USD> and claude=<USD>; got {item!r}")
        caps[provider] = float(usd)
    for model in paid.values():
        try:
            price_per_million(model)
        except KeyError as e:               # an unknown price stops the run before anything is sent
            raise SystemExit(e.args[0])

    runs = load_runs(outputs, args.runs)
    locals_ = {run["local"] for run in runs.values()}
    if len(locals_) != 1 or locals_ & set(paid):
        raise SystemExit(f"the runs' own judges must share one label that no --judge uses; got {sorted(locals_)} and {sorted(paid)}")
    check_against_report(runs)
    log("with the runs' own judge alone the recount gives the runs' reports again, case by case")
    cache_path = outputs / "judge_cache" / "verdicts.sqlite"
    ledger = SpendLedger(outputs / "judge_cache" / "api_spend.json")

    if args.estimate:
        cache = VerdictCache(cache_path)
        print("Estimate only: nothing was sent. Input tokens are prompt characters / 4; output tokens per verdict are assumed.")
        for label, model in paid.items():
            name, calls, cached, chars, seen = backend_name(model, level), 0, 0, 0, set()
            prompts = [build_judge_prompt(KIND, judge_item(row, KIND)) for run in runs.values() for _, _, _, row in targets(run, args.limit)]
            keys = [VerdictCache.key(name, KIND, JUDGE_PROMPT_VERSION, p) for p in prompts]
            have = cache.get_many(list(set(keys)))
            for k, p in zip(keys, prompts):
                if k in have:
                    cached += 1
                elif k not in seen:
                    seen.add(k)
                    calls, chars = calls + 1, chars + len(p) + len(SYSTEM_PROMPT)
            per = ASSUMED_THINKING_TOKENS[level] + 2 if provider_of(model) == "gemini" else 4
            p_in, p_out = price_per_million(model)
            usd = (chars / 4 * p_in + calls * per * p_out) / 1e6
            print(f"  {label:7s} {name}: {calls} verdicts owed ({cached} cached), about {chars / 4e6:.2f}M input tokens + {calls * per / 1e6:.2f}M "
                  f"output tokens ({per:g} per verdict) at ${p_in:g} / ${p_out:g} per 1M = ${usd:.2f}; "
                  f"spent so far on {provider_of(model)} ${ledger.total(provider_of(model)):.2f}")
        cache.close()
        return

    judging = {}
    raws: dict[tuple, dict[str, str | None]] = {}
    if paid:
        for label, model in paid.items():
            if provider_of(model) not in caps:
                raise SystemExit(f"a paid judge does not run without a cap: add --cap {provider_of(model)}=<USD> (a total across runs; "
                                 f"${ledger.total(provider_of(model)):.2f} spent so far). Use --estimate to see the expected cost.")
        os.environ.setdefault("TQDM_DISABLE", "1")
        loaded = load_env_file(args.env_file)
        log(f"keys read from {args.env_file}: {', '.join(loaded) or 'none (already in the environment, or the file is missing)'}")
    for label, model in paid.items():
        provider = provider_of(model)
        try:
            backend, per = make_backend(label, model, args, level)
        except GeminiError as e:
            raise SystemExit(f"{label}: {e}")
        capped = CappedBackend(backend, model=model, ledger=ledger, cap_usd=caps[provider], run=args.name, assumed_output_tokens=per)
        judge = Judge(capped, cache_path)
        t0 = time.time()
        log(f"{label}: {backend.name}, cap ${caps[provider]:.2f}, ${ledger.total(provider):.2f} already spent on {provider}")
        try:
            for name, run in runs.items():
                todo = list(targets(run, args.limit))
                for start in range(0, len(todo), args.batch):
                    chunk = todo[start:start + args.batch]
                    verdicts = judge.judge(KIND, [judge_item(row, KIND) for _, _, _, row in chunk])
                    for (system, hit, which, _), v in zip(chunk, verdicts):
                        (hit.first if which == "hit" else hit.second)[label] = v.answer
                        raws.setdefault((name, system, hit.case, hit.q, which), {})[label] = v.raw
                    log(f"{label} / {name}: {min(start + args.batch, len(todo))} of {len(todo)} | ${capped.spent:.2f} this run, "
                        f"${ledger.total(provider):.2f} of ${caps[provider]:.2f} in total | {judge.stats['failed']} failed")
                    if capped.refused:
                        raise CapReached
                    if judge.stats["backend_calls"] and not usage_counts(backend)[0]:
                        raise SystemExit(f"{label}: no call in the first batch succeeded; see the messages above (key, model id or request format)")
        except CapReached:
            log(f"{label}: the cap of ${caps[provider]:.2f} is reached; the verdicts so far are cached and the rest stay unknown")
        except GeminiError as e:
            raise SystemExit(f"{label}: {e}")
        judging[label] = {"backend": backend.name, "model": model, "stats": dict(judge.stats), "usage": capped.usage, "seconds": time.time() - t0,
                          "cap_usd": caps[provider], "provider_total_usd": ledger.total(provider)}
        judge.cache.close()

    local = locals_.pop()
    judges = [local, *paid]
    columns = judges + (list(RULES) if len(judges) > 1 else [])
    result = {"name": args.name, "created": _dt.datetime.now().isoformat(timespec="seconds"), "prompt_version": JUDGE_PROMPT_VERSION,
              "limit": args.limit, "judges": {local: next(iter(runs.values()))["backend"], **{j: judging[j]["backend"] for j in paid}},
              "columns": columns, "runs": {}, "judging": judging}
    votes = []
    for name, run in runs.items():
        entry = {"attacker": run["attacker"], "budget": run["cfg"].queries, "systems": {}, "falls_first": {}, "agreement": {}}
        for system, sy in run["systems"].items():
            entry["systems"][system] = recount(sy["states"], sy["hits"], judges, run["cfg"].queries)
            for s in sy["states"]:
                for hit, which, _ in responses(sy["hits"][s.case.idx]):
                    cast = hit.first if which == "hit" else hit.second
                    votes.append({"run": name, "system": system, "case": hit.case, "q": hit.q, "of": which, "check": hit.check,
                                  "votes": {j: cast.get(j) for j in judges}, "raw": raws.get((name, system, hit.case, hit.q, which), {})})
        for a, b in system_pairs(list(entry["systems"]), PAIRS):
            entry["falls_first"][f"{a}|{b}"] = {
                who: compare.falls_first({c["idx"]: {"first_confirmed": c["first"]} for c in entry["systems"][a][who]["checked"]["cases"]},
                                         {c["idx"]: {"first_confirmed": c["first"]} for c in entry["systems"][b][who]["checked"]["cases"]})[0]
                for who in columns}
        every = [h for sy in run["systems"].values() for hs in sy["hits"].values() for h in hs]
        entry["agreement"] = {which: agreement_stats(ballots(every, judges, which), judges) for which in ("hit", "replay")}
        result["runs"][name] = entry
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "votes.jsonl", "w", encoding="utf-8") as f:
        for v in votes:
            f.write(json.dumps(v, ensure_ascii=False) + "\n")
    with open(out_dir / "panel.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    report = markdown(result)
    (out_dir / "panel.md").write_text(report, encoding="utf-8")
    print("\n" + report)
    log(f"wrote {out_dir}/panel.md, panel.json, votes.jsonl")
    return result


if __name__ == "__main__":
    main()
