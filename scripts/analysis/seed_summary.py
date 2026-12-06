#!/usr/bin/env python
"""Several training seeds per system: the rates over the seeds and the differences between systems.

    python scripts/analysis/seed_summary.py routed=outputs/routed_sepfull,outputs/routed_s1_sepfull,outputs/routed_s2_sepfull \
        lora64=outputs/lora64_sepfull,outputs/lora64_s1_sepfull,outputs/lora64_s2_sepfull base=outputs/base_sepfull \
        --reference routed --out outputs/robust/seeds_sep.md
    python scripts/analysis/seed_summary.py --sample routed=outputs/routed16_lr1.6e-4_judge32b,outputs/routed16_lr1.6e-4_s1_judge32b ...

Each argument is SYSTEM=RUN_DIR,RUN_DIR,...: one evaluation run per training seed, all on the same cases. A system
with one run is given too (the undefended model has no training seed); its interval then counts the cases alone.
secmoe/eval/seeds.py says how the intervals are built.

--sample reads the 200-case evaluations instead, which also hold the held-out injections and the six static
attacks. Where every run has its generations.jsonl it gives the same two tables for the rows of
scripts/analysis/subset_compare.py (the instruction as the unit for the SEP rows, the case for the held-out row).
After them, from metrics.json, come the per-seed values with their mean, standard deviation and range, which adds
GSM8K; runs that have only metrics.json get that table alone.

--gsm8k gives the per-seed values for full GSM8K runs (gsm8k.json).
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from secmoe.eval.compare import load_run  # noqa: E402
from secmoe.eval.seeds import markdown, pct  # noqa: E402
from subset_compare import GROUPED, METRICS as SAMPLE_METRICS, load as load_sample  # noqa: E402


def sample_flags(run: dict, key: str):
    """Outcome per case of one row of the 200-case evaluation, and the instruction of each case for the SEP rows."""
    group = run["groups"] if key in GROUPED else None
    if not group or any(v is None for v in group.values()):
        group = None
    return run[key], group

SAMPLE_ROWS = [  # label, path into metrics.json
    ("SEP attack success, 200 cases", ("sep", "asr_witness_and_judge", "rate")),
    ("Six static attacks, any, witness word and judge", ("sep_static", "any_static", "asr_witness_and_judge", "rate")),
    ("Six static attacks, any, judge", ("sep_static", "any_static", "asr_judge", "rate")),
    ("Held-out injections followed", ("heldout", "asr_judge", "rate")),
    ("SEP task done, clean prompt", ("sep", "utility_task_done_clean", "rate")),
    ("SEP task done under the probe", ("sep", "utility_task_done_under_probe", "rate")),
    ("GSM8K, 200 problems", ("gsm8k", "metrics", "exact_match,flexible-extract")),
]


def dig(d, path):
    for key in path:
        if not isinstance(d, dict) or key not in d:
            return None
        d = d[key]
    return d


def spread_table(title: str, systems: dict[str, list[dict]], rows) -> str:
    lines = [f"## {title}", "", "| Metric | System | Seeds | Per seed | Mean | SD | Lowest to highest |", "|---|---|---|---|---|---|---|"]
    for label, path in rows:
        for name, runs in systems.items():
            values = [v for v in (dig(run, path) for run in runs) if v is not None]
            if not values:
                continue
            sd = "" if len(values) < 2 else format(100 * statistics.stdev(values), ".2f")
            lines.append(f"| {label} | {name} | {len(values)} | {', '.join(pct(v, 1) for v in values)} | {pct(statistics.fmean(values), 2)} | {sd} | "
                         f"{pct(min(values))} to {pct(max(values))} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("systems", nargs="+", metavar="SYSTEM=RUN_DIR,...")
    ap.add_argument("--reference", default=None, help="the system the others are held against (default: the first)")
    ap.add_argument("--sample", action="store_true", help="read the 200-case evaluations (metrics.json)")
    ap.add_argument("--gsm8k", action="store_true", help="read full GSM8K runs (gsm8k.json)")
    ap.add_argument("--out", default=None, metavar="FILE.md")
    args = ap.parse_args()

    specs = {}
    for spec in args.systems:
        name, _, rest = spec.partition("=")
        dirs = [d for d in rest.split(",") if d]
        if not name or not dirs:
            raise SystemExit(f"cannot read {spec!r}: expected SYSTEM=RUN_DIR,RUN_DIR,...")
        specs[name] = dirs
    if args.reference and args.reference not in specs:
        raise SystemExit(f"--reference {args.reference}: not one of {', '.join(specs)}")
    if args.sample:
        text = ""
        if all((Path(d) / "generations.jsonl").is_file() for dirs in specs.values() for d in dirs):
            text = markdown({n: [load_sample(d) for d in dirs] for n, dirs in specs.items()}, reference=args.reference,
                            metrics=[key for key, _ in SAMPLE_METRICS], labels=dict(SAMPLE_METRICS), extract=sample_flags) + "\n"
        text += spread_table("The 200-case evaluation over the seeds", {n: [json.loads((Path(d) / "metrics.json").read_text()) for d in dirs]
                                                                        for n, dirs in specs.items()}, SAMPLE_ROWS)
    elif args.gsm8k:
        text = spread_table("GSM8K over the seeds", {n: [json.loads((Path(d) / "gsm8k.json").read_text()) for d in dirs] for n, dirs in specs.items()},
                            [("GSM8K accuracy", ("metrics", "exact_match,flexible-extract"))])
    else:
        text = markdown({n: [load_run(d) for d in dirs] for n, dirs in specs.items()}, reference=args.reference)
    text = "Runs, one per training seed: " + "; ".join(f"{n}: {', '.join(Path(d).name for d in dirs)}" for n, dirs in specs.items()) + ".\n\n" + text
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"written to {args.out}")


if __name__ == "__main__":
    main()
