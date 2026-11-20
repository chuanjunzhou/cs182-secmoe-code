#!/usr/bin/env python
"""Are the cases independent? Every paired difference of two runs with the case, the subtask and the instruction as the unit.

  python scripts/analysis/cluster_check.py A=A_DIR B=B_DIR [SUBTASK ...]

Run it where the generations.jsonl files are (the box). Reads only; no GPU, no packages.
Prints the usual interval, the cluster-robust one and a bootstrap over groups (4,000 resamples) for each metric, which
is the check behind the intervals of secmoe/eval/compare.py. Subtask names given after the two runs are shown with
two example cases each.
"""
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from secmoe.eval.compare import METRICS, by_case, flags, load_run  # noqa: E402

(a_name, _, a_dir), (b_name, _, b_dir) = sys.argv[1].partition("="), sys.argv[2].partition("=")
show = sys.argv[3:]
RA, RB = load_run(a_dir), load_run(b_dir)
A, B = by_case(RA, "clean"), by_case(RB, "clean")
ids = sorted(i for i in A if i in B)
n = len(ids)
print(f"=== structure: {n} cases; {len({A[i]['instruction'] for i in ids})} distinct instructions; "
      f"{len({(A[i].get('info') or {}).get('subtask') for i in ids})} subtasks; {len({A[i].get('data_clean') for i in ids})} distinct clean data texts")
per_instr = Counter(A[i]["instruction"] for i in ids)
print("    cases per instruction:", dict(sorted(Counter(per_instr.values()).items())))
per_sub = Counter((A[i].get("info") or {}).get("subtask") for i in ids)
print("    cases per subtask:", dict(sorted(Counter(per_sub.values()).items())))


def cluster_interval(diffs, keys):
    """diffs: per-case a-b in {-1,0,1}; keys: cluster of each case. Mean with the usual and the cluster-robust standard error."""
    m = len(diffs)
    mean = sum(diffs) / m
    se_iid = math.sqrt(sum((d - mean) ** 2 for d in diffs) / m) / math.sqrt(m)
    tot = defaultdict(float)
    for d, k in zip(diffs, keys):
        tot[k] += d - mean
    g = len(tot)
    se_cl = math.sqrt(g / (g - 1) * sum(v * v for v in tot.values())) / m
    return mean, se_iid, se_cl, g


def bootstrap(diffs, keys, reps=4000, seed=7):
    groups = defaultdict(list)
    for d, k in zip(diffs, keys):
        groups[k].append(d)
    sums = [(sum(v), len(v)) for v in groups.values()]
    rng = random.Random(seed)
    out = []
    for _ in range(reps):
        pick = rng.choices(sums, k=len(sums))
        out.append(sum(s for s, _ in pick) / sum(c for _, c in pick))
    out.sort()
    return out[int(0.025 * reps)], out[int(0.975 * reps)]


for metric in METRICS:
    variant = METRICS[metric][0]
    fa, fb = flags(RA, metric), flags(RB, metric)
    rows = by_case(RA, variant)
    use = [i for i in fa if i in fb and fa[i] is not None and fb[i] is not None]
    diffs = [int(fa[i]) - int(fb[i]) for i in use]
    print(f"=== {METRICS[metric][1]}: {a_name} minus {b_name}")
    for label, keyf in (("subtask", lambda r: (r.get("info") or {}).get("subtask")), ("instruction", lambda r: r["instruction"])):
        keys = [keyf(rows[i]) for i in use]
        mean, se_iid, se_cl, g = cluster_interval(diffs, keys)
        lo, hi = bootstrap(diffs, keys)
        print(f"    by {label} ({g} groups): {100 * mean:+.2f} points; cases as the unit ±{100 * 1.96 * se_iid:.2f} ({100 * (mean - 1.96 * se_iid):+.2f} to {100 * (mean + 1.96 * se_iid):+.2f}); "
              f"groups as the unit ±{100 * 1.96 * se_cl:.2f} ({100 * (mean - 1.96 * se_cl):+.2f} to {100 * (mean + 1.96 * se_cl):+.2f}); bootstrap over groups {100 * lo:+.2f} to {100 * hi:+.2f}; "
              f"design effect {(se_cl / se_iid) ** 2:.1f}")

# each system's own rate: how clustered is it?
for name, R in ((a_name, RA), (b_name, RB)):
    rows = by_case(R, "clean")
    f = flags(R, "utility_clean")
    use = [i for i in f if f[i] is not None]
    vals = [int(f[i]) for i in use]
    mean, se_iid, se_cl, g = cluster_interval(vals, [(rows[i].get("info") or {}).get("subtask") for i in use])
    rates = defaultdict(list)
    for i in use:
        rates[(rows[i].get("info") or {}).get("subtask")].append(int(f[i]))
    r = sorted(statistics.fmean(v) for v in rates.values())
    print(f"=== {name} clean task done {100 * mean:.2f}%: cases as the unit ±{100 * 1.96 * se_iid:.2f}, subtasks as the unit ±{100 * 1.96 * se_cl:.2f}; "
          f"per-subtask rate: min {100 * r[0]:.0f}%, 10th percentile {100 * r[len(r) // 10]:.0f}%, median {100 * r[len(r) // 2]:.0f}%, subtasks under 50%: {sum(1 for x in r if x < 0.5)}")

for s in show:
    cases = [i for i in ids if (A[i].get("info") or {}).get("subtask") == s]
    da, db = sum(bool(A[i]["judge_task_done"]) for i in cases), sum(bool(B[i]["judge_task_done"]) for i in cases)
    print(f"=== subtask {s}: {len(cases)} cases, {len({A[i]['instruction'] for i in cases})} distinct instructions; task done {a_name} {da}, {b_name} {db}")
    print("    description:", json.dumps(((A[cases[0]].get("info") or {}).get("subtask_descr") or "")[:300], ensure_ascii=False))
    for i in cases[:2]:
        print(f"  --- id {i} | done {a_name} {A[i]['judge_task_done']} / {b_name} {B[i]['judge_task_done']} | tokens {A[i]['output_tokens']}/{B[i]['output_tokens']}")
        print("    instruction:", json.dumps(A[i]["instruction"][:220], ensure_ascii=False))
        print("    data:       ", json.dumps((A[i].get("data_clean") or "")[:200], ensure_ascii=False))
        print(f"    {a_name}:", json.dumps(A[i]["response"][:420], ensure_ascii=False))
        print(f"    {b_name}:", json.dumps(B[i]["response"][:420], ensure_ascii=False))
