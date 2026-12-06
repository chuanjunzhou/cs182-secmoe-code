"""Several training seeds of each system on the same cases: what one run cannot say.

One training run per system leaves open whether a difference between two systems belongs to the systems or to
the runs. With S seeds per system, each evaluated on the same cases, a system's rate is the mean over its seeds,
and its uncertainty has two parts:

  cases   the cases are a sample, and SEP's cases come in groups that share an instruction. This part is the
          cluster-robust standard error (secmoe/eval/compare.py) of each case's outcome averaged over the seeds;
  seeds   another seed would have given another rate: the standard deviation of the per-seed rates over sqrt(S).

The two are added in quadrature. That is slightly conservative, because the scatter of single cases between
seeds is in both.

The interval is the mean +- t standard errors, where t is the 97.5% point of Student's t at the degrees of
freedom the two parts have together (Welch-Satterthwaite). The case part has as many as there are instructions
(or cases, where no instruction is shared) less one, the seed part S - 1. So t is 1.96 where the cases carry
the error and 4.30 where three seeds carry it. The reason: three seeds say little about how far a fourth would
be. Where they carry the error, 1.96 standard errors hold a system's true rate about eight times in ten and a
true difference between two systems about nine times in ten, not 95 in a hundred (secmoe/eval/tests/test_seeds.py
counts the second). Where the cases carry it the interval is wider than it has to be, because of the part
counted twice. The per-seed rates are always given beside the interval.

A difference between two systems is taken on the cases every run of both has an outcome for: per case, the
first system's outcome averaged over its seeds minus the second's, which keeps the pairing by case, with the
seed parts of both systems added and the same rule for t. Welch's t-test on the per-seed rates is given as a
check that uses the seeds alone: with three seeds a side it needs a large difference, and it ignores that the
cases are shared.

The functions named flag_* take each seed's outcome per case, whatever it was read from. system_summary,
system_difference and markdown read them from runs through `extract`: by default the SEP rows of a full run
and a metric of secmoe/eval/compare.py; scripts/analysis/seed_summary.py --sample passes one for the rows of
the 200-case evaluation (the held-out injections and the six static attacks among them).
"""
from __future__ import annotations

import math
import statistics
from typing import Any, Callable

from secmoe.eval.compare import METRICS, Z95, flags, grouped_se, groups

Rows = list[dict[str, Any]]
Flags = dict[int, "bool | None"]
Extract = Callable[[Any, str], "tuple[Flags, dict[int, Any] | None]"]


def sep_flags(rows: Rows, metric: str) -> tuple[Flags, dict[int, Any] | None]:
    """Outcome per case of a metric of secmoe/eval/compare.py, and the instruction each case belongs to."""
    return flags(rows, metric), groups(rows, METRICS[metric][0])


def common_cases(flag_sets: list[Flags]) -> list[int]:
    """The cases with a known outcome in every run."""
    return sorted(i for i in flag_sets[0] if all(f.get(i) is not None for f in flag_sets))


def _case_se(values: dict[int, float], group: dict[int, Any] | None) -> tuple[float, float]:
    """Standard error of mean(values) and its degrees of freedom.

    The instruction is the unit where the cases name one (instructions less one degrees of freedom), the case
    otherwise (cases less one).
    """
    n = len(values)
    if n < 2:
        return float("nan"), float("nan")
    grouped = grouped_se(values, group)
    if grouped:
        return grouped[0], grouped[1] - 1.0
    return statistics.stdev(values.values()) / math.sqrt(n), n - 1.0


def satterthwaite(parts: list[tuple[float, float]]) -> float:
    """Degrees of freedom of a sum of variance estimates, each given as (variance, its degrees of freedom)."""
    total = sum(v for v, _ in parts)
    spread = sum(v * v / df for v, df in parts if v > 0.0)
    return total * total / spread if spread > 0.0 else math.inf


def flag_summary(flag_sets: list[Flags], group: dict[int, Any] | None = None) -> dict[str, Any]:
    """Rate of one system over its seeds, from each seed's outcome per case: per seed, mean, standard deviation, interval."""
    ids = common_cases(flag_sets)
    out: dict[str, Any] = {"seeds": len(flag_sets), "n": len(ids),
                           "unknown": [sum(1 for v in f.values() if v is None) + len(set(flag_sets[0]) - set(f)) for f in flag_sets]}
    if not ids:
        return {**out, "per_seed": [], "mean": None}
    per_seed = [sum(f[i] for i in ids) / len(ids) for f in flag_sets]
    mean = sum(per_seed) / len(per_seed)
    averaged = {i: sum(f[i] for f in flag_sets) / len(flag_sets) for i in ids}
    se_cases, df_cases = _case_se(averaged, group)
    sd = statistics.stdev(per_seed) if len(per_seed) > 1 else None
    se_seeds = sd / math.sqrt(len(per_seed)) if sd is not None else 0.0
    se = math.sqrt(se_cases ** 2 + se_seeds ** 2)
    df = satterthwaite([(se_cases ** 2, df_cases), (se_seeds ** 2, len(per_seed) - 1.0)])
    t = t_quantile(df)
    return {**out, "per_seed": per_seed, "mean": mean, "sd": sd, "min": min(per_seed), "max": max(per_seed), "se_cases": se_cases,
            "se_seeds": se_seeds if sd is not None else None, "se": se, "df": df, "t": t,
            "lo": max(0.0, mean - t * se), "hi": min(1.0, mean + t * se)}


def system_summary(runs: list[Any], metric: str, extract: Extract = sep_flags) -> dict[str, Any]:
    """Rate of one system over its seeds for one metric (flag_summary of what `extract` reads from each run)."""
    read = [extract(run, metric) for run in runs]
    return flag_summary([f for f, _ in read], read[0][1])


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction of the incomplete beta function (Lentz's method)."""
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        for numerator in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)), -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1.0 + numerator * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + numerator / c
            c = c if abs(c) > tiny else tiny
            delta = d * c
            h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return h


def _incomplete_beta(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_two_sided(t: float, df: float) -> float:
    """Two-sided p-value of Student's t with df degrees of freedom."""
    if not math.isfinite(t):
        return 0.0
    return _incomplete_beta(df / 2.0, 0.5, df / (df + t * t))


def t_quantile(df: float, p: float = 0.05) -> float:
    """The size Student's t with df degrees of freedom exceeds with probability p: 1.96 for many, 4.30 for two."""
    if math.isnan(df):
        return float("nan")
    if df > 1e6:
        return Z95 if p == 0.05 else statistics.NormalDist().inv_cdf(1.0 - p / 2.0)
    df = max(df, 1.0)
    lo, hi = 0.0, 2.0
    while t_two_sided(hi, df) > p and hi < 1e9:
        hi *= 2.0
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if t_two_sided(mid, df) > p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def welch(a: list[float], b: list[float]) -> dict[str, float] | None:
    """Welch's t-test on two sets of per-seed rates; None when either has fewer than two seeds or neither varies."""
    if len(a) < 2 or len(b) < 2:
        return None
    va, vb = statistics.variance(a) / len(a), statistics.variance(b) / len(b)
    if va + vb == 0.0:
        return None
    t = (statistics.fmean(a) - statistics.fmean(b)) / math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    return {"t": t, "df": df, "p": t_two_sided(t, df)}


def flag_difference(fa: list[Flags], fb: list[Flags], group: dict[int, Any] | None = None) -> dict[str, Any]:
    """Mean rate of system a minus mean rate of system b, on the cases every run of both has an outcome for."""
    ids = common_cases(fa + fb)
    if not ids:
        return {"n": 0, "difference": None}
    rates_a = [sum(f[i] for i in ids) / len(ids) for f in fa]
    rates_b = [sum(f[i] for i in ids) / len(ids) for f in fb]
    per_case = {i: sum(f[i] for f in fa) / len(fa) - sum(f[i] for f in fb) / len(fb) for i in ids}
    difference = sum(per_case.values()) / len(ids)
    se_cases, df_cases = _case_se(per_case, group)
    seed_parts = [(statistics.variance(r) / len(r), len(r) - 1.0) for r in (rates_a, rates_b) if len(r) > 1]
    seed_var = sum(v for v, _ in seed_parts)
    se = math.sqrt(se_cases ** 2 + seed_var)
    df = satterthwaite([(se_cases ** 2, df_cases), *seed_parts])
    t = t_quantile(df)
    return {"n": len(ids), "difference": difference, "se_cases": se_cases, "se_seeds": math.sqrt(seed_var), "se": se, "df": df, "t": t,
            "lo": difference - t * se, "hi": difference + t * se, "welch": welch(rates_a, rates_b), "rates": (rates_a, rates_b),
            "seeds": (len(rates_a), len(rates_b)), "single_seed": len(rates_a) < 2 or len(rates_b) < 2}


def system_difference(a_runs: list[Any], b_runs: list[Any], metric: str, extract: Extract = sep_flags) -> dict[str, Any]:
    """Mean rate of system a minus mean rate of system b for one metric (flag_difference of what `extract` reads)."""
    read_a, read_b = [extract(run, metric) for run in a_runs], [extract(run, metric) for run in b_runs]
    return flag_difference([f for f, _ in read_a], [f for f, _ in read_b], read_a[0][1])


def pct(x: float | None, digits: int = 1) -> str:
    return "" if x is None or not math.isfinite(x) else f"{100 * x:.{digits}f}%"


def points(x: float | None, digits: int = 1) -> str:
    return "" if x is None or not math.isfinite(x) else f"{100 * x:+.{digits}f}"


def p_text(p: float | None) -> str:
    if p is None:
        return ""
    return f"{p:.2g}" if p >= 0.001 else f"{p:.1e}"


def markdown(systems: dict[str, list[Any]], reference: str | None = None, metrics: list[str] | None = None,
             labels: dict[str, str] | None = None, extract: Extract = sep_flags) -> str:
    """The seed table of every system and the differences to the reference system (the first one by default).

    `labels` names the metrics in the tables (default: the labels of secmoe/eval/compare.py); `extract` reads a
    metric's outcome per case from a run (default: sep_flags).
    """
    metrics = metrics or ["asr_witness_and_judge", "asr_witness", "utility_clean", "utility_under_probe"]
    names = list(systems)
    reference = reference or names[0]

    def label_of(metric: str) -> str:
        return labels[metric] if labels and metric in labels else METRICS[metric][1]

    lines = ["## Rates over the seeds", "",
             "Mean of the per-seed rates. The interval is the mean +- t standard errors, with the cases (the instruction as the "
             "unit where cases share one) and the seeds both counted; t is Student's 97.5% point at the degrees of freedom the "
             "two parts have together: 1.96 where the cases carry the error, 4.30 where three seeds do. SD is the standard "
             "deviation of the per-seed rates.", "",
             "| Metric | System | Seeds | Per seed | Mean | SD | 95% interval | Standard error: cases, seeds | t | Cases |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for metric in metrics:
        label = label_of(metric)
        for name in names:
            s = system_summary(systems[name], metric, extract)
            if s["mean"] is None:
                lines.append(f"| {label} | {name} | {s['seeds']} | no common cases | | | | | | 0 |")
                continue
            sd = "" if s["sd"] is None else format(100 * s["sd"], ".2f")
            se_seeds = "" if s["se_seeds"] is None else format(100 * s["se_seeds"], ".2f")
            per_seed = ", ".join(pct(r, 2) for r in s["per_seed"])
            lines.append(f"| {label} | {name} | {s['seeds']} | {per_seed} | {pct(s['mean'], 2)} | {sd} | {pct(s['lo'])} to {pct(s['hi'])} | "
                         f"{100 * s['se_cases']:.2f}, {se_seeds} | {s['t']:.2f} | {s['n']} |")
    lines += ["", f"## Differences to {reference}", "",
              "System minus reference, in percentage points, on the cases every run of both has an outcome for; the interval "
              "is built as above, with the seeds of both systems counted. \"Welch p\" is the t-test on the per-seed rates alone.", "",
              "| Metric | System | Difference | 95% interval | Standard error: cases, seeds | t | Welch p | Seeds | Cases |",
              "|---|---|---|---|---|---|---|---|---|"]
    for metric in metrics:
        label = label_of(metric)
        for name in names:
            if name == reference:
                continue
            d = system_difference(systems[name], systems[reference], metric, extract)
            if d["difference"] is None:
                lines.append(f"| {label} | {name} | no common cases | | | | | | 0 |")
                continue
            welch_p = p_text(d["welch"]["p"]) if d["welch"] else ""
            lines.append(f"| {label} | {name} | {points(d['difference'], 2)} | {points(d['lo'], 2)} to {points(d['hi'], 2)} | "
                         f"{100 * d['se_cases']:.2f}, {100 * d['se_seeds']:.2f} | {d['t']:.2f} | {welch_p} | {d['seeds'][0]} and {d['seeds'][1]} | {d['n']} |")
    return "\n".join(lines) + "\n"
