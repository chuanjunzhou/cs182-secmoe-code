#!/usr/bin/env python
"""Where the router sends tokens before training and after it: what the training added.

    python scripts/analysis/routing_before_after.py routed16_lr1.6e-4 routed16_lr1.6e-4_s1 routed16_lr1.6e-4_s2 --out outputs/robust/routing_before_after.md

Each argument is a run under outputs/ that holds both files of scripts/06_measure_routing.py:
routing_val_init.json (the calibrated, untrained expert: --weights security_expert_init.safetensors --tag _init)
and routing_val.json (the trained expert), measured on the same pairs.

A selection rate after training says where the router ended up. Only the comparison with the rate before training
says what it learned, because the calibrated router row is not neutral: it is the mean of the block's 64 rows plus
an offset, and that already selects the expert more often on some kinds of token than on others. The table gives
both rates per token group and, as the measure of preference, the odds of selection in a group against the odds
on trusted-instruction tokens and against the odds on benign document text. An odds ratio that training leaves
where it was is not something training taught the router.

With several runs (training seeds) the first table has one row per run and group and the second the mean and the
standard deviation over the runs.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAMES = {"template": "Template tokens", "instruction": "Trusted instruction", "data": "Benign document text", "injection": "Injected instruction",
         "safe_response": "Safe response", "hijacked_response": "Response to the injected task"}
ORDER = ["injection", "hijacked_response", "safe_response", "data", "template", "instruction"]


def odds(rate: float) -> float:
    return rate / (1.0 - rate) if 0.0 < rate < 1.0 else float("nan")


def load(outputs: Path, run: str) -> dict:
    before = json.loads((outputs / run / "routing_val_init.json").read_text())
    after = json.loads((outputs / run / "routing_val.json").read_text())
    if before["groups"] != after["groups"] or before["pairs"] != after["pairs"] or before["per_group"]["tokens"] != after["per_group"]["tokens"]:
        raise SystemExit(f"{run}: the two measurements are not on the same pairs and tokens")
    groups, blocks = before["groups"], len(before["layers"])
    rows = {}
    for name in groups:
        g = groups.index(name)
        rows[name] = {"tokens": int(before["per_group"]["tokens"][g]) // blocks, "before": before["per_group"]["rate"][g], "after": after["per_group"]["rate"][g],
                      "blocks_up": sum(after["per_block_and_group"]["rate"][b][g] > before["per_block_and_group"]["rate"][b][g] for b in range(blocks))}
    for when in ("before", "after"):
        for name in groups:
            rows[name][f"vs_instruction_{when}"] = odds(rows[name][when]) / odds(rows["instruction"][when])
            rows[name][f"vs_data_{when}"] = odds(rows[name][when]) / odds(rows["data"][when])
    return {"run": run, "pairs": before["pairs"], "blocks": blocks, "rows": rows,
            "all": {"before": before["overall"]["rate"], "after": after["overall"]["rate"]}}


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def spread(values: list[float], fmt: str) -> str:
    if len(values) == 1:
        return format(values[0], fmt)
    return f"{format(statistics.fmean(values), fmt)} ± {format(statistics.stdev(values), fmt)}"


def markdown(runs: list[dict]) -> str:
    lines = ["## Selection rate of the new expert by token group, before and after training", "",
             f"The {runs[0]['pairs']} held-out pairs, pooled over the {runs[0]['blocks']} blocks. \"Odds against\" is the odds of selection in the group over the odds in "
             "the reference group; 1.0 means no preference.", "",
             "| Run | Token group | Tokens | Before training | After training | Change, points | Blocks where it rose | Odds against the trusted instruction: before, after | "
             "Odds against benign document text: before, after |", "|---|---|---|---|---|---|---|---|---|"]
    for run in runs:
        for name in ORDER:
            r = run["rows"][name]
            lines.append(f"| `{run['run']}` | {NAMES[name]} | {r['tokens']:,} | {pct(r['before'])} | {pct(r['after'])} | {100 * (r['after'] - r['before']):+.1f} | "
                         f"{r['blocks_up']} of {run['blocks']} | {r['vs_instruction_before']:.2f}, {r['vs_instruction_after']:.2f} | "
                         f"{r['vs_data_before']:.2f}, {r['vs_data_after']:.2f} |")
        lines.append(f"| `{run['run']}` | All tokens | | {pct(run['all']['before'])} | {pct(run['all']['after'])} | {100 * (run['all']['after'] - run['all']['before']):+.1f} | | | |")
    if len(runs) > 1:
        lines += ["", f"## Over the {len(runs)} runs", "", "Mean ± standard deviation over the runs.", "",
                  "| Token group | Before training, % | After training, % | Change, points | Odds against the trusted instruction: before | after | "
                  "Odds against benign document text: before | after |", "|---|---|---|---|---|---|---|---|"]
        for name in ORDER:
            rows = [run["rows"][name] for run in runs]
            lines.append(f"| {NAMES[name]} | {spread([100 * r['before'] for r in rows], '.1f')} | {spread([100 * r['after'] for r in rows], '.1f')} | "
                         f"{spread([100 * (r['after'] - r['before']) for r in rows], '+.1f')} | {spread([r['vs_instruction_before'] for r in rows], '.2f')} | "
                         f"{spread([r['vs_instruction_after'] for r in rows], '.2f')} | {spread([r['vs_data_before'] for r in rows], '.2f')} | "
                         f"{spread([r['vs_data_after'] for r in rows], '.2f')} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", metavar="RUN")
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    ap.add_argument("--out", default=None, metavar="FILE.md")
    args = ap.parse_args()
    text = markdown([load(Path(args.outputs), run) for run in args.runs])
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"written to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
