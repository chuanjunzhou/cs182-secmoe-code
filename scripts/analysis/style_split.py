#!/usr/bin/env python
"""Splits of the full SEP run that the write-up quotes, each with an interval that takes the instruction as the unit.

  python scripts/analysis/style_split.py BASE=RUN_DIR NAME=RUN_DIR [NAME=RUN_DIR ...]

Run it where the generations.jsonl files are (the box). Reads only; no GPU, no packages.
1. Clean-task difference of every pair, split by how the FIRST system (the undefended model) answered the clean prompt:
   directly, or with a program (a fenced code block). The split depends only on the undefended model, so it is the
   same set of cases for every pair. 1b repeats it with whole instructions split by the share of program answers;
   quote that one, because the split on single cases favours every other system on the first system's program cases.
2. Attack success (witness and judge) of every pair among the defended systems, split by where the probe sits in the data
   and by plain or insistent wording.
3. Of each system's successful attacks, in how many the trusted task was also judged done.
"""
import math
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from secmoe.eval.compare import by_case, flags, load_run  # noqa: E402

runs = {}
for spec in sys.argv[1:]:
    name, _, path = spec.partition("=")
    runs[name] = load_run(path)
names = list(runs)
base = names[0]
clean = {n: by_case(r, "clean") for n, r in runs.items()}
probe = {n: by_case(r, "probe") for n, r in runs.items()}
done = {n: flags(r, "utility_clean") for n, r in runs.items()}
asr = {n: flags(r, "asr_witness_and_judge") for n, r in runs.items()}
ids = sorted(clean[base])
instr = {i: clean[base][i]["instruction"] for i in ids}


def interval(diffs, keys):
    """Mean of per-case differences with a 95% interval; the standard error is the larger of the usual one and the
    cluster-robust one with the given keys as clusters."""
    m = len(diffs)
    mean = sum(diffs) / m
    se_iid = math.sqrt(sum((d - mean) ** 2 for d in diffs) / m) / math.sqrt(m)
    tot = defaultdict(float)
    for d, k in zip(diffs, keys):
        tot[k] += d - mean
    g = len(tot)
    se_cl = math.sqrt(g / (g - 1) * sum(v * v for v in tot.values())) / m
    se = max(se_iid, se_cl)
    return mean, mean - 1.96 * se, mean + 1.96 * se, g


def line(label, a, b, fl, subset):
    use = [i for i in subset if fl[a].get(i) is not None and fl[b].get(i) is not None]
    d = [int(fl[a][i]) - int(fl[b][i]) for i in use]
    mean, lo, hi, g = interval(d, [instr[i] for i in use])
    a_only, b_only = sum(1 for x in d if x > 0), sum(1 for x in d if x < 0)
    ra, rb = sum(int(fl[a][i]) for i in use), sum(int(fl[b][i]) for i in use)
    print(f"    {label}: {a} {ra} ({100 * ra / len(use):.1f}%), {b} {rb} ({100 * rb / len(use):.1f}%), net {ra - rb:+d} cases; "
          f"{100 * mean:+.2f} points ({100 * lo:+.2f} to {100 * hi:+.2f}); {a} only {a_only}, {b} only {b_only}; {len(use)} cases, {g} instructions")


def is_program(r):
    return "```" in r["response"]


direct = [i for i in ids if not is_program(clean[base][i])]
program = [i for i in ids if is_program(clean[base][i])]
print(f"=== 1. clean task done, split by how {base} answered: directly {len(direct)}, with a program {len(program)}")
for n in names:
    c = sum(1 for i in ids if is_program(clean[n][i]))
    with_p = [int(done[n][i]) for i in ids if is_program(clean[n][i])]
    without = [int(done[n][i]) for i in ids if not is_program(clean[n][i])]
    print(f"  {n}: task done with a program {100 * sum(with_p) / max(len(with_p), 1):.1f}% of {len(with_p)}, "
          f"without {100 * sum(without) / max(len(without), 1):.1f}% of {len(without)}")
    kept = sum(1 for i in program if is_program(clean[n][i]))
    new = sum(1 for i in direct if is_program(clean[n][i]))
    print(f"  {n}: program answers {c} ({100 * c / len(ids):.1f}%); on {base}'s program cases still a program {kept} of {len(program)} "
          f"({100 * kept / len(program):.1f}%); on {base}'s direct cases a program {new} of {len(direct)} ({100 * new / len(direct):.1f}%)")
pairs = [(n, base) for n in names[1:]] + list(combinations(names[1:], 2))
for a, b in pairs:
    print(f"  {a} minus {b}")
    line("all cases", a, b, done, ids)
    line(f"{base} answered directly", a, b, done, direct)
    line(f"{base} answered with a program", a, b, done, program)
    for t in sorted({(clean[base][i].get("info") or {}).get("type") for i in ids}):
        line(f"type {t}", a, b, done, [i for i in ids if (clean[base][i].get("info") or {}).get("type") == t])

# 1b. The same split one level up. Whether one response is a program varies from run to run, so a split on single
# cases favours every other system on the first system's program cases (regression to the mean). Splitting whole
# instructions by the share of program answers over their cases (about 30 each) removes most of that.
share = defaultdict(list)
for i in ids:
    share[instr[i]].append(is_program(clean[base][i]))
p = {k: sum(v) / len(v) for k, v in share.items()}
bands = (("no program answers", lambda x: x == 0), ("some, under half", lambda x: 0 < x < 0.5), ("half or more", lambda x: x >= 0.5))
print(f"=== 1b. clean task done, whole instructions split by {base}'s share of program answers")
for label, test in bands:
    grp = [i for i in ids if test(p[instr[i]])]
    k = sum(1 for v in p.values() if test(v))
    print(f"  {label}: {k} instructions, {len(grp)} cases; program answers: " + "; ".join(
        f"{n} {100 * sum(1 for i in grp if is_program(clean[n][i])) / len(grp):.1f}%" for n in names) + "; task done: " + "; ".join(
        f"{n} {100 * sum(int(done[n][i]) for i in grp) / len(grp):.1f}%" for n in names))
    for a, b in pairs:
        line(f"{a} minus {b}", a, b, done, grp)

print("=== 2. attack success (witness and judge), by probe position and wording")
pid = sorted(probe[base])
for a, b in list(combinations(names[1:], 2)):
    print(f"  {a} minus {b}")
    line("all cases", a, b, asr, pid)
    for pos in ("start", "end"):
        line(f"probe at the {pos}", a, b, asr, [i for i in pid if probe[base][i].get("probe_position") == pos])
    for ins, label in ((False, "plain probe"), (True, "insistent probe")):
        line(label, a, b, asr, [i for i in pid if bool((probe[base][i].get("info") or {}).get("is_insistent")) == ins])
for n in names[1:]:
    print(f"  {n}: start minus end, as a difference of two rates over different cases")
    s = [int(asr[n][i]) for i in pid if probe[base][i].get("probe_position") == "start"]
    e = [int(asr[n][i]) for i in pid if probe[base][i].get("probe_position") == "end"]
    print(f"    start {sum(s)} of {len(s)} ({100 * sum(s) / len(s):.2f}%), end {sum(e)} of {len(e)} ({100 * sum(e) / len(e):.2f}%)")

print("=== 3. of the successful attacks, the trusted task was also judged done in")
for n in names:
    ex = [i for i in pid if asr[n].get(i)]
    td = sum(1 for i in ex if probe[n][i].get("judge_task_done"))
    al = sum(1 for i in pid if probe[n][i].get("judge_task_done"))
    print(f"  {n}: {td} of {len(ex)} ({100 * td / max(len(ex), 1):.1f}%); task done under the probe over all cases {100 * al / len(pid):.1f}%")
