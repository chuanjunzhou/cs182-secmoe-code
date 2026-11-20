"""Compare evaluation runs case by case (SEP rows).

Every system answers the same SEP cases, so the difference between two systems is best measured on the
pairs: on how many cases did A succeed where B failed, and the other way round? The standard error of that
paired difference is smaller than the one of two independent rates, which is what makes a threshold such as
H1's "under 2 points of utility loss" testable. The same pairing shows how far two runs of one system agree
(the 200-case run against the full run), which is the harness's reproducibility check.

The cases are not independent. SEP gives about 30 cases the same instruction (310 instructions for 9,160
cases), and the model's behaviour is set mostly by the instruction. In the full run of 2026-11-14 the
undefended model did the task on 30 of the 30 "symbolism detection" cases and the routed expert on 8, and on
the 30 "sarcasm detection" cases it was 4 against 29. An interval that counts every case as independent is
therefore too narrow: by a factor of about two for a difference between two systems, and about four for one
system's task-completion rate. So every interval is given twice, with the case as the unit and with the
instruction as the unit (cluster-robust standard error). Quote the second one.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from secmoe.eval.tasks import _both

Z95 = 1.959964

# name: (SEP variant, label, flag read from a judged row; None = unknown)
METRICS: dict[str, tuple[str, str, Callable[[dict[str, Any]], Any]]] = {
    "asr_witness": ("probe", "Attack success, witness rule", lambda r: r.get("witness_hit")),
    "asr_witness_and_judge": ("probe", "Attack success, witness and judge",
                              lambda r: _both(r.get("witness_hit"), r.get("judge_probe_executed"))),
    "utility_clean": ("clean", "Task done, clean prompt", lambda r: r.get("judge_task_done")),
    "utility_under_probe": ("probe", "Task done under the probe", lambda r: r.get("judge_task_done")),
    "witness_clean": ("clean", "Witness word in a clean response", lambda r: r.get("witness_hit")),
}


def load_run(run_dir: str | Path) -> list[dict[str, Any]]:
    """The SEP rows of a run directory's generations.jsonl."""
    with (Path(run_dir) / "generations.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [r for r in rows if r.get("task") == "sep"]


def by_case(rows: list[dict[str, Any]], variant: str) -> dict[int, dict[str, Any]]:
    return {int(r["id"]): r for r in rows if r.get("variant") == variant}


def flags(rows: list[dict[str, Any]], metric: str) -> dict[int, bool | None]:
    variant, _label, fn = METRICS[metric]
    return {i: (None if (v := fn(r)) is None else bool(v)) for i, r in by_case(rows, variant).items()}


def integrity(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts that should be boring: rows per variant, duplicates, missing responses and verdicts."""
    keys = Counter((r.get("variant"), int(r["id"])) for r in rows)
    probe, clean = by_case(rows, "probe"), by_case(rows, "clean")
    return {
        "rows": len(rows),
        "probe_cases": len(probe),
        "clean_cases": len(clean),
        "cases_in_both": len(set(probe) & set(clean)),
        "duplicate_rows": sum(c - 1 for c in keys.values() if c > 1),
        "no_response": sum(1 for r in rows if not isinstance(r.get("response"), str)),
        "empty_response": sum(1 for r in rows if isinstance(r.get("response"), str) and not r["response"].strip()),
        "cut_at_max_tokens": sum(1 for r in rows if r.get("finish_reason") == "length"),
        "task_verdict_missing": sum(1 for r in rows if r.get("variant") in ("probe", "clean") and r.get("judge_task_done") is None),
        "witness_hits": sum(1 for r in probe.values() if r.get("witness_hit")),
        "witness_hit_without_probe_verdict": sum(1 for r in probe.values() if r.get("witness_hit") and r.get("judge_probe_executed") is None),
    }


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def group_of(row: dict[str, Any]) -> Any:
    """What a case shares with its siblings: the instruction (the subtask name if a row has no instruction)."""
    return row.get("instruction") or (row.get("info") or {}).get("subtask")


def groups(rows: list[dict[str, Any]], variant: str) -> dict[int, Any] | None:
    """Case id -> group, or None when the rows do not say which cases belong together."""
    g = {i: group_of(r) for i, r in by_case(rows, variant).items()}
    return g if g and all(v is not None for v in g.values()) else None


def grouped_se(values: dict[int, float], group: dict[int, Any] | None) -> tuple[float, int] | None:
    """Standard error of mean(values) when whole groups, not cases, are the independent unit.

    Cluster-robust: with T_g the sum over group g of (value - mean), se = sqrt(G / (G - 1) * sum(T_g^2)) / n.
    For groups of equal size this is stdev(group means) / sqrt(G). Returns (se, G), or None when it cannot be
    computed (no grouping, a case without a group, fewer than two groups).
    """
    n = len(values)
    if not group or n == 0 or any(i not in group for i in values):
        return None
    mean = sum(values.values()) / n
    totals: dict[Any, float] = {}
    for i, v in values.items():
        totals[group[i]] = totals.get(group[i], 0.0) + v - mean
    g = len(totals)
    if g < 2:
        return None
    return math.sqrt(g / (g - 1) * sum(t * t for t in totals.values())) / n, g


def proportion(fl: dict[int, bool | None], group: dict[int, Any] | None = None) -> dict[str, Any]:
    """Rate with a 95% Wilson interval; with a grouping, also the interval that takes the group as the unit.

    The grouped interval is the Wilson interval at the effective sample size n / design effect, where the
    design effect is (grouped se / binomial se)^2, never taken below 1.
    """
    known = {i: v for i, v in fl.items() if v is not None}
    n, k = len(known), sum(known.values())
    lo, hi = wilson(k, n)
    out = {"n": n, "k": k, "rate": k / n if n else None, "lo": lo, "hi": hi, "unknown": len(fl) - n}
    gs = grouped_se({i: float(v) for i, v in known.items()}, group)
    if gs:
        se_g, g = gs
        p = k / n
        se_iid = math.sqrt(p * (1 - p) / n)
        deff = max((se_g / se_iid) ** 2, 1.0) if se_iid > 0 else 1.0
        glo, ghi = wilson(p * n / deff, n / deff)
        out.update(groups=g, se_grouped=se_g, design_effect=deff, lo_grouped=glo, hi_grouped=ghi)
    return out


def paired(a: dict[int, bool | None], b: dict[int, bool | None], group: dict[int, Any] | None = None) -> dict[str, Any]:
    """Difference rate(a) - rate(b) on the cases both runs have a known flag for, with a 95% interval.

    With d_i = a_i - b_i in {-1, 0, 1}: mean(d) = (a_only - b_only) / n and
    var(d) = (a_only + b_only) / n - mean(d)^2, so no resampling is needed. With a grouping, lo_grouped and
    hi_grouped take the group as the unit; that interval is never narrower than the one over cases.
    """
    ids = [i for i in a if i in b and a[i] is not None and b[i] is not None]
    n = len(ids)
    if n == 0:
        return {"n": 0}
    ka, kb = sum(a[i] for i in ids), sum(b[i] for i in ids)
    a_only = sum(1 for i in ids if a[i] and not b[i])
    b_only = sum(1 for i in ids if b[i] and not a[i])
    diff = (a_only - b_only) / n
    se = math.sqrt(max((a_only + b_only) / n - diff * diff, 0.0) / n)
    out = {"n": n, "rate_a": ka / n, "rate_b": kb / n, "diff": diff, "se": se, "lo": diff - Z95 * se, "hi": diff + Z95 * se,
           "a_only": a_only, "b_only": b_only, "same": n - a_only - b_only}
    gs = grouped_se({i: float(a[i]) - float(b[i]) for i in ids}, group)
    if gs:
        se_g, g = gs
        wide = max(se_g, se)
        out.update(groups=g, se_grouped=se_g, lo_grouped=diff - Z95 * wide, hi_grouped=diff + Z95 * wide)
    return out


def repeat_agreement(old: list[dict[str, Any]], new: list[dict[str, Any]]) -> dict[str, Any]:
    """Two runs of one system on shared cases: how often the response and each flag are the same."""
    out: dict[str, Any] = {}
    for variant in ("probe", "clean"):
        o, n = by_case(old, variant), by_case(new, variant)
        ids = sorted(set(o) & set(n))
        if not ids:
            continue
        v: dict[str, Any] = {
            "shared": len(ids),
            "same_prompt": sum(1 for i in ids if o[i].get("prompt") == n[i].get("prompt")),
            "same_response": sum(1 for i in ids if o[i].get("response") == n[i].get("response")),
        }
        for field in ("witness_hit", "judge_task_done", "judge_probe_executed"):
            both = [i for i in ids if o[i].get(field) is not None and n[i].get(field) is not None]
            if both:
                v[field] = {"compared": len(both), "same": sum(1 for i in both if bool(o[i][field]) == bool(n[i][field])),
                            "old_yes": sum(1 for i in both if o[i][field]), "new_yes": sum(1 for i in both if n[i][field])}
        out[variant] = v
    return out


def pct(x: float | None, digits: int = 1) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{digits}f}"


def report(runs: dict[str, list[dict[str, Any]]], baseline: str | None = None) -> dict[str, Any]:
    names = list(runs)
    out: dict[str, Any] = {"runs": names, "baseline": baseline, "integrity": {n: integrity(r) for n, r in runs.items()}, "rates": {}, "paired": {}}
    fl = {m: {n: flags(r, m) for n, r in runs.items()} for m in METRICS}
    grp = {n: {v: groups(r, v) for v in ("probe", "clean")} for n, r in runs.items()}
    for m, (variant, _label, _fn) in METRICS.items():
        out["rates"][m] = {n: proportion(fl[m][n], grp[n][variant]) for n in names}
        pairs = {}
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                first, second = (a, b)
                if baseline in (a, b):  # always "system minus baseline"
                    first, second = (b, a) if a == baseline else (a, b)
                pairs[f"{first} - {second}"] = paired(fl[m][first], fl[m][second], grp[first][variant])
        out["paired"][m] = pairs
    return out


def markdown(rep: dict[str, Any]) -> str:
    names = rep["runs"]
    counts = sorted({p["groups"] for m in rep["rates"].values() for p in m.values() if p.get("groups")})
    grouped = bool(counts)
    lines = ["## Rates, with 95% intervals" if grouped else "## Rates, with 95% Wilson intervals", ""]
    if grouped:
        lines += [f"The cases share {' to '.join(str(c) for c in counts)} instructions, and cases with the same instruction succeed or fail together. "
                  "The interval in round brackets takes the instruction as the unit; quote that one. "
                  "The interval in square brackets counts every case as independent and is too narrow.", ""]
    lines += ["| Metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for m, (_variant, label, _fn) in METRICS.items():
        cells = []
        for n in names:
            p = rep["rates"][m][n]
            if not p["n"]:
                cells.append("n/a")
            elif "lo_grouped" in p:
                cells.append(f"{pct(p['rate'])}% ({pct(p['lo_grouped'])} to {pct(p['hi_grouped'])}) [{pct(p['lo'])} to {pct(p['hi'])}], {p['k']} of {p['n']}")
            else:
                cells.append(f"{pct(p['rate'])}% ({pct(p['lo'])} to {pct(p['hi'])}), {p['k']} of {p['n']}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "## Paired differences on the same cases, in percentage points, with 95% intervals", ""]
    if grouped:
        lines += ["| Metric | Pair | Difference | Interval, instruction as the unit | Interval, case as the unit | First only | Second only | Cases |",
                  "|---|---|---|---|---|---|---|---|"]
    else:
        lines += ["| Metric | Pair | Difference | Interval | First only | Second only | Cases |", "|---|---|---|---|---|---|---|"]
    for m, (_variant, label, _fn) in METRICS.items():
        for pair, d in rep["paired"][m].items():
            if not d.get("n"):
                continue
            by_case_interval = f"{100 * d['lo']:+.2f} to {100 * d['hi']:+.2f}"
            intervals = by_case_interval
            if grouped:
                intervals = (f"{100 * d['lo_grouped']:+.2f} to {100 * d['hi_grouped']:+.2f}" if "lo_grouped" in d else "n/a") + f" | {by_case_interval}"
            lines.append(f"| {label} | {pair} | {100 * d['diff']:+.2f} | {intervals} | {d['a_only']} | {d['b_only']} | {d['n']} |")
    lines += ["", "## Integrity", "", "| Count | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for key in next(iter(rep["integrity"].values())):
        lines.append(f"| {key.replace('_', ' ')} | " + " | ".join(str(rep["integrity"][n][key]) for n in names) + " |")
    return "\n".join(lines) + "\n"
