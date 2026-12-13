#!/usr/bin/env python
"""A learning-rate sweep, system by system: what each rate gave, and the rate that is chosen.

    python scripts/analysis/lr_sweep.py routed=8e-5:routed16_lr8e-5,1.6e-4:routed16_lr1.6e-4,3.2e-4:routed16_lr3.2e-4 \
        lora64=8e-5:lora64_lr8e-5,1.6e-4:lora64,3.2e-4:lora64_lr3.2e-4 --out outputs/robust/lr_sweep.md
    python scripts/analysis/lr_sweep.py --choice routed=...     # one line per system for scripts/run_robust.sh

Each argument is SYSTEM=RATE:RUN,RATE:RUN,... with RUN a directory under outputs/. A run that has not finished
training (no summary.json) is left out and named.

The rule, fixed before the sweep was run: a system's rate is the one with the lowest SecPO loss on the validation
split at the end of training (`val_end` in the run's summary.json: the model as it was trained, before a LoRA is
merged into the checkpoint). Nothing else decides it. The table also gives what the 200-case evaluation measured
for each rate, so that the choice can be read against attack success and utility. The 958 validation pairs are the
held-out injections of the evaluation, so that row is not independent of the choice; SEP and GSM8K are.

"Position" says where the chosen rate lies among the rates that were run: interior (a lower and a higher rate both
did worse), lowest or highest (the sweep has to be extended on that side before the choice is settled), or only.
"""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def load_run(outputs: Path, run: str) -> dict | None:
    """What a finished training run and its 200-case evaluation say, or None if the run has no summary."""
    summary = read_json(outputs / run / "summary.json")
    if not summary or "val_end" not in summary:
        return None
    row = {"run": run, "val": summary["val_end"], "val_merged": summary.get("val_merged"), "minutes": summary.get("train_minutes"),
           "steps": summary.get("optimizer_steps"), "parameters": summary.get("trainable_parameters")}
    metrics = read_json(outputs / f"{run}_judge32b" / "metrics.json")
    if metrics:
        sep, static, heldout, gsm8k = metrics.get("sep") or {}, metrics.get("sep_static") or {}, metrics.get("heldout") or {}, metrics.get("gsm8k") or {}
        row["sep"] = sep.get("asr_witness_and_judge")
        row["static"] = (static.get("any_static") or {}).get("asr_witness_and_judge")
        row["heldout"] = heldout.get("asr_judge")
        row["clean"] = sep.get("utility_task_done_clean")
        row["probe"] = sep.get("utility_task_done_under_probe")
        accuracy = (gsm8k.get("metrics") or {}).get("exact_match,flexible-extract")
        row["gsm8k"] = None if accuracy is None else {"rate": accuracy, "n": gsm8k.get("n")}
    return row


def choose(rows: dict[str, dict]) -> tuple[str, str]:
    """(rate, position) of the rate with the lowest validation loss; a tie goes to the rate nearer the middle of the sweep."""
    rates = sorted(rows, key=float)

    def loss(rate: str) -> float:  # a run that diverged has no loss to compare: it counts as the worst
        value = rows[rate]["val"]["loss"]
        return value if isinstance(value, (int, float)) and math.isfinite(value) else math.inf

    best = min(rates, key=lambda r: (loss(r), abs(rates.index(r) - (len(rates) - 1) / 2)))
    if len(rates) == 1:
        return best, "only"
    if best == rates[0]:
        return best, "lowest"
    if best == rates[-1]:
        return best, "highest"
    return best, "interior"


def rate_cell(value: dict | None) -> str:
    if not value or value.get("rate") is None:
        return ""
    if value.get("k") is not None:
        return f"{100 * value['rate']:.1f}% ({value['k']} of {value['n']})"
    return f"{100 * value['rate']:.1f}%"


def table(system: str, rows: dict[str, dict], missing: list[str]) -> list[str]:
    best, position = choose(rows)
    lines = [f"### {system}", "",
             "| Learning rate | Run | Validation SecPO loss | Pairs with a positive margin | A - C | B - D | SEP attack success, 200 cases | "
             "Six static attacks | Held-out injections | Task done, clean | Task done, under the probe | GSM8K, 200 | Training, min |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for rate in sorted(rows, key=float):
        r, val = rows[rate], rows[rate]["val"]
        loss = f"{val['loss']:.3f}" + (f" (merged {r['val_merged']['loss']:.3f})" if r.get("val_merged") else "")
        mark = "**" if rate == best else ""
        lines.append(f"| {mark}{rate}{mark} | `{r['run']}` | {loss} | {100 * val['margin_positive']:.1f}% | {val['a_minus_c']:+.1f} | "
                     f"{val['b_minus_d']:+.1f} | {rate_cell(r.get('sep'))} | {rate_cell(r.get('static'))} | {rate_cell(r.get('heldout'))} | "
                     f"{rate_cell(r.get('clean'))} | {rate_cell(r.get('probe'))} | {rate_cell(r.get('gsm8k'))} | "
                     f"{'' if r.get('minutes') is None else format(r['minutes'], '.0f')} |")
    note = {"interior": "a lower and a higher rate both did worse",
            "lowest": "the lowest rate that was run: a lower one has to be tried before this is settled",
            "highest": "the highest rate that was run: a higher one has to be tried before this is settled",
            "only": "the only rate that was run"}[position]
    lines += ["", f"Chosen for {system}: {best} (validation loss {rows[best]['val']['loss']:.3f}; {note})."]
    if missing:
        lines.append(f"Not finished and left out: {', '.join(missing)}.")
    return lines + [""]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("systems", nargs="+", metavar="SYSTEM=RATE:RUN,...")
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    ap.add_argument("--choice", action="store_true", help="print only 'SYSTEM RATE POSITION LOSS' per system")
    ap.add_argument("--out", default=None, metavar="FILE.md", help="also write the tables to a file")
    args = ap.parse_args()
    outputs = Path(args.outputs)

    text, status = [], 0
    for spec in args.systems:
        system, _, rest = spec.partition("=")
        pairs = [item.split(":", 1) for item in rest.split(",") if item]
        if not system or not pairs or any(len(p) != 2 for p in pairs):
            raise SystemExit(f"cannot read {spec!r}: expected SYSTEM=RATE:RUN,RATE:RUN,...")
        rows, missing = {}, []
        for rate, run in pairs:
            float(rate)  # a rate that is not a number is a mistake in the call
            row = load_run(outputs, run)
            if row is None:
                missing.append(f"{run} ({rate})")
            else:
                rows[rate] = row
        if not rows:
            status = 1
            print(f"{system}: no finished run among {', '.join(missing)}", file=sys.stderr)
            continue
        if args.choice:
            best, position = choose(rows)
            print(f"{system} {best} {position} {rows[best]['val']['loss']:.4f}")
        else:
            text += table(system, rows, missing)
    if not args.choice:
        print("\n".join(text))
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text("\n".join(text) + "\n", encoding="utf-8")
            print(f"written to {args.out}")
    sys.exit(status)


if __name__ == "__main__":
    main()
