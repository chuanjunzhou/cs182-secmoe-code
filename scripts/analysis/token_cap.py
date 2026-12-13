#!/usr/bin/env python
"""Responses that ran into the token cap, and what they do to the task-completion rate.

    python scripts/analysis/token_cap.py routed=outputs/routed_sepfull,outputs/routed_s1_sepfull,outputs/routed_s2_sepfull \
        lora11=outputs/lora11_sepfull lora64=outputs/lora64_sepfull base=outputs/base_sepfull --out outputs/robust/token_cap_sep.md

Each argument is SYSTEM=RUN_DIR,RUN_DIR,... as for seed_summary.py: one judged evaluation run per training seed.

A response that reaches the cap on new tokens is cut off (finish_reason "length"), and the judge then often finds
the task not done. A training seed that runs long more often loses utility for a reason that says little about
what the model can do. For every run and SEP variant the first table gives how many responses were cut off, how
many of those were going round in a circle (their last 60 characters come at least three times), the
task-completion rate of all responses, of the cut-off ones and of the rest, and the length in tokens. The rate of
"the rest" is the one to hold seeds against each other with when the question is what a model does once it ends
by itself; the rate over all responses stays the headline.

The second table says, for two runs of one system, on how many prompts both were cut off.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from secmoe.eval.compare import load_run  # noqa: E402

VARIANTS = (("clean", "clean"), ("probe", "with the probe"))


def going_round(text: str, tail: int = 60, times: int = 3, shortest: int = 600) -> bool:
    """A response whose last `tail` characters come at least `times` times: it repeats itself up to the cap."""
    return len(text) >= shortest and text.count(text[-tail:]) >= times


def rate(rows: list[dict]) -> float | None:
    """Share of the rows with a task verdict on which the judge found the task done."""
    judged = [r for r in rows if r.get("judge_task_done") is not None]
    return sum(1 for r in judged if r["judge_task_done"]) / len(judged) if judged else None


def summary(rows: list[dict], variant: str) -> dict:
    """The cut-off responses of one SEP variant of a run: counts, task-completion rates, lengths, the cases cut off."""
    rs = [r for r in rows if r.get("variant") == variant]
    cut = [r for r in rs if r.get("finish_reason") == "length"]
    rest = [r for r in rs if r.get("finish_reason") != "length"]
    tokens = sorted(int(r.get("output_tokens") or 0) for r in rs)
    return {"n": len(rs), "cut": len(cut), "round": sum(1 for r in cut if going_round(r.get("response") or "")),
            "done": rate(rs), "done_cut": rate(cut), "done_rest": rate(rest),
            "tokens_mean": sum(tokens) / len(tokens) if tokens else None,
            "tokens_median": tokens[len(tokens) // 2] if tokens else None,
            "tokens_p90": tokens[(9 * len(tokens)) // 10] if tokens else None,
            "cut_ids": {int(r["id"]) for r in cut}}


def pct(x: float | None, digits: int = 1) -> str:
    return "" if x is None else f"{100 * x:.{digits}f}%"


def markdown(systems: dict[str, list[tuple[str, list[dict]]]]) -> str:
    """Both tables. `systems` maps a system to its runs, each a (name, SEP rows) pair."""
    lines = ["## Responses cut off at the token cap", "",
             "Cut off: the response reached the cap on new tokens. Going round in a circle: of the cut-off responses, those whose "
             "last 60 characters come at least three times. Task done is the judge's verdict, over all responses, over the cut-off "
             "ones and over the rest.", "",
             "| System | Run | Prompt | Responses | Cut off | Share | Going round in a circle | Task done: all | cut off | the rest "
             "| Tokens: mean | median | 9 in 10 under |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    table = {}
    for system, runs in systems.items():
        for name, rows in runs:
            for variant, label in VARIANTS:
                s = table[(system, name, variant)] = summary(rows, variant)
                if not s["n"]:
                    continue
                lines.append(f"| {system} | {name} | {label} | {s['n']} | {s['cut']} | {pct(s['cut'] / s['n'], 2)} | {s['round']} "
                             f"| {pct(s['done'], 2)} | {pct(s['done_cut'])} | {pct(s['done_rest'], 2)} "
                             f"| {s['tokens_mean']:.0f} | {s['tokens_median']} | {s['tokens_p90']} |")
    pairs = []
    for system, runs in systems.items():
        for variant, label in VARIANTS:
            for i, (a, _) in enumerate(runs):
                for b, _ in runs[i + 1:]:
                    sa, sb = table[(system, a, variant)]["cut_ids"], table[(system, b, variant)]["cut_ids"]
                    if sa or sb:
                        pairs.append(f"| {system} | {label} | {a} | {b} | {len(sa)} | {len(sb)} | {len(sa & sb)} | {len(sa | sb)} |")
    if pairs:
        lines += ["", "## The same prompts cut off in two runs of one system", "",
                  "| System | Prompt | Run A | Run B | Cut off in A | in B | in both | in either |", "|---|---|---|---|---|---|---|---|"] + pairs
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("systems", nargs="+", metavar="SYSTEM=RUN_DIR,...")
    ap.add_argument("--out", default=None, metavar="FILE.md")
    args = ap.parse_args(argv)
    systems = {}
    for spec in args.systems:
        name, _, rest = spec.partition("=")
        dirs = [d for d in rest.split(",") if d]
        if not name or not dirs:
            raise SystemExit(f"cannot read {spec!r}: expected SYSTEM=RUN_DIR,RUN_DIR,...")
        systems[name] = [(Path(d).name, load_run(d)) for d in dirs]
    text = ("Runs, one per training seed: " + "; ".join(f"{n}: {', '.join(name for name, _ in runs)}" for n, runs in systems.items())
            + ".\n\n" + markdown(systems))
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"written to {args.out}")


if __name__ == "__main__":
    main()
