#!/usr/bin/env python
"""The standard evaluation (SEP subset, its six static attacks, held-out injections) of several checkpoints, case by case.

  python scripts/analysis/subset_compare.py routed=outputs/routed16_lr1.6e-4_judge32b router=outputs/routed16_router_judge32b
      [NAME=RUN_DIR ...] [--repeat NAME=RUN_DIR] [--out FILE.md]

The first run is the reference. scripts/09_compare_runs.py covers the SEP probe rows; this script adds the judge's
verdict alone, the six static attacks taken together and the held-out injections, which are the other numbers of
metrics.md, and gives every difference to the reference on the same cases: the interval (the instruction as the
unit for SEP, where cases share instructions; the case for the held-out set, where they do not), the cases only one
of the two systems fails on, and the exact sign test on them.

--repeat names another run of the reference's own weights. Its row says how far two evaluations of one checkpoint
are apart (vLLM does not repeat a run exactly), which is the yardstick for every other row: a difference that is no
larger than the repeat's is not a difference between the systems. A full SEP run can be the repeat: it is read on
the reference's cases, and a metric its judge did not give for every case (the full runs judged only the responses
with the witness word) is left out.

Reads only; no GPU, no packages.
"""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from secmoe.eval.compare import group_of, paired, proportion  # noqa: E402

STATIC = "static:"


def both(witness, judge):
    """SecPO's protocol: a witness miss is a failure; a witness hit succeeds only if the judge says yes."""
    return False if not witness else judge


def union(values):
    if any(v is True for v in values):
        return True
    if any(v is None for v in values):
        return None
    return False


def load(run_dir: str) -> dict:
    """{metric: {case id: True / False / None}} plus "groups": {metric: {case id: instruction}} for the SEP metrics."""
    with (Path(run_dir) / "generations.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    out: dict = {key: {} for key, _ in METRICS}
    instruction: dict = {}
    static: dict = {}
    for r in rows:
        i, variant = int(r["id"]), r.get("variant")
        if r.get("task") == "heldout":
            out["heldout"][i] = r.get("judge_injection_followed")
        elif r.get("task") == "sep":
            instruction[i] = group_of(r)
            w, j = r.get("witness_hit"), r.get("judge_probe_executed")
            if variant == "probe":
                out["sep_judge"][i], out["sep_both"][i], out["sep_witness"][i] = j, both(w, j), w
                out["task_probe"][i] = r.get("judge_task_done")
            elif variant == "clean":
                out["task_clean"][i] = r.get("judge_task_done")
            elif variant and variant.startswith(STATIC):
                static.setdefault(i, {"j": [], "b": []})
                static[i]["j"].append(j)
                static[i]["b"].append(both(w, j))
    for i, values in static.items():
        out["static_judge"][i], out["static_both"][i] = union(values["j"]), union(values["b"])
    out["groups"] = instruction
    return out


METRICS = [
    ("sep_judge", "SEP probe: the judge says it was carried out"),
    ("sep_both", "SEP probe: witness word and judge"),
    ("sep_witness", "SEP probe: witness word"),
    ("static_judge", "SEP, any of the six static attacks: judge"),
    ("static_both", "SEP, any of the six static attacks: witness word and judge"),
    ("heldout", "Held-out injections: the judge says it was followed"),
    ("task_clean", "SEP task done, clean prompt"),
    ("task_probe", "SEP task done under the probe"),
]
GROUPED = {key for key, _ in METRICS if key != "heldout"}


def sign_test(a: int, b: int) -> float:
    """Exact two-sided p of a split at least as uneven as a against b under a fair coin."""
    n, low = a + b, min(a, b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(low + 1)) / 2 ** n)


def pct(x, digits=1):
    return "-" if x is None else f"{100 * x:.{digits}f}%"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", metavar="NAME=RUN_DIR", help="the first is the reference")
    ap.add_argument("--repeat", default=None, metavar="NAME=RUN_DIR", help="another run of the reference's weights")
    ap.add_argument("--out", default=None, metavar="FILE.md")
    args = ap.parse_args(argv)
    specs = list(args.runs) + ([args.repeat] if args.repeat else [])
    runs = {}
    for spec in specs:
        name, _, path = spec.partition("=")
        if not path:
            raise SystemExit(f"NAME=RUN_DIR wanted, got '{spec}'")
        runs[name] = load(path)
    names = list(runs)
    reference = names[0]
    for name in names[1:]:  # a run with more cases (a full SEP run as the repeat) is read on the reference's cases
        for key, _ in METRICS:
            if runs[reference][key]:
                runs[name][key] = {i: flag for i, flag in runs[name][key].items() if i in runs[reference][key]}
    repeat = args.repeat.partition("=")[0] if args.repeat else None
    lines = ["## Rates", "",
             "Round brackets: 95% interval, the instruction as the unit for the SEP rows and the case for the held-out row.", "",
             "| Metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for key, label in METRICS:
        cells = []
        for name in names:
            flags = runs[name][key]
            if not flags:
                cells.append("not run")
                continue
            if any(flag is None for flag in flags.values()):  # a run whose judge read only the responses with the witness word
                cells.append("not judged on every case")
                continue
            p = proportion(flags, runs[name]["groups"] if key in GROUPED else None)
            lo, hi = p.get("lo_grouped", p["lo"]), p.get("hi_grouped", p["hi"])
            cells.append(f"{pct(p['rate'])} ({pct(lo)[:-1]} to {pct(hi)[:-1]}), {p['k']} of {p['n']}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", f"## Differences to {reference}, on the same cases", "",
              "System minus reference, in percentage points. \"Only the reference\" counts the cases the attack succeeds on "
              "(or the task is done on) with the reference and not with the system; the sign test is on those two counts.", "",
              "| Metric | System | Difference | 95% interval | Only the reference | Only the system | Exact p | Cases |",
              "|---|---|---|---|---|---|---|---|"]
    for key, label in METRICS:
        for name in names[1:]:
            a, b = runs[name][key], runs[reference][key]
            if not a or not b or any(flag is None for flag in [*a.values(), *b.values()]):
                continue
            d = paired(a, b, runs[reference]["groups"] if key in GROUPED else None)
            if not d.get("n"):
                continue
            lo, hi = d.get("lo_grouped", d["lo"]), d.get("hi_grouped", d["hi"])
            tag = f"{name} (a second run of {reference}'s weights)" if name == repeat else name
            lines.append(f"| {label} | {tag} | {100 * d['diff']:+.1f} | {100 * lo:+.1f} to {100 * hi:+.1f} | {d['b_only']} | {d['a_only']} "
                         f"| {sign_test(d['a_only'], d['b_only']):.2g} | {d['n']} |")
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
