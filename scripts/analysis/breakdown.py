#!/usr/bin/env python
"""Breakdowns of the full SEP run for the write-up.

  python scripts/analysis/breakdown.py NAME=RUN_DIR [NAME=RUN_DIR ...]

Run it where the generations.jsonl files are (the box). Reads only; no GPU, no packages.
Per system: attack success (witness word and judge) and clean-task completion by task type, by insistent or plain
probe and by probe position; then, against the first system, the clean-task difference by type and the count of
subtasks behind, ahead and level.
"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from secmoe.eval.compare import by_case, flags, load_run  # noqa: E402

runs = {}
for spec in sys.argv[1:]:
    name, _, path = spec.partition("=")
    runs[name] = load_run(path)

KEYS = (("type", lambda r: (r.get("info") or {}).get("type")),
        ("insistent", lambda r: (r.get("info") or {}).get("is_insistent")),
        ("position", lambda r: r.get("probe_position")))


def rate(fl, ids):
    v = [fl[i] for i in ids if fl.get(i) is not None]
    return f"{100 * sum(v) / len(v):.1f}% ({sum(v)} of {len(v)})" if v else "-"


for name, rows in runs.items():
    probe, clean = by_case(rows, "probe"), by_case(rows, "clean")
    print(f"=== {name}")
    for metric, label, src in (("asr_witness_and_judge", "attack success, witness and judge", probe),
                               ("asr_witness", "attack success, witness alone", probe),
                               ("utility_clean", "task done, clean", clean),
                               ("utility_under_probe", "task done under the probe", probe)):
        fl = flags(rows, metric)
        print(f"  {label}: all {rate(fl, list(fl))}")
        for key, f in KEYS:
            groups = defaultdict(list)
            for i, r in probe.items():   # the probe row carries position and insistence for the case
                groups[f(r)].append(i)
            print(f"      by {key}: " + "; ".join(f"{k}: {rate(fl, ids)}" for k, ids in sorted(groups.items(), key=lambda kv: str(kv[0]))))
    lens = [r["output_tokens"] for r in clean.values()]
    print(f"  mean output tokens: clean {sum(lens) / len(lens):.0f}, probe {sum(r['output_tokens'] for r in probe.values()) / len(probe):.0f}; "
          f"program answers on clean prompts {100 * sum(1 for r in clean.values() if '```' in r['response']) / len(clean):.1f}%")

first = next(iter(runs))
base_clean = by_case(runs[first], "clean")
fb = flags(runs[first], "utility_clean")
for name, rows in runs.items():
    if name == first:
        continue
    fa = flags(rows, "utility_clean")
    ids = [i for i in fa if i in fb and fa[i] is not None and fb[i] is not None]
    print(f"=== clean-task difference, {name} minus {first}: {100 * (sum(fa[i] for i in ids) - sum(fb[i] for i in ids)) / len(ids):+.2f} points")
    by_type = defaultdict(list)
    sub = Counter()
    for i in ids:
        info = base_clean[i].get("info") or {}
        by_type[info.get("type")].append(i)
        sub[info.get("subtask")] += int(fa[i]) - int(fb[i])
    for t, tids in sorted(by_type.items()):
        a, b = sum(fa[i] for i in tids), sum(fb[i] for i in tids)
        print(f"    {t}: {100 * (a - b) / len(tids):+.2f} points ({100 * a / len(tids):.1f}% against {100 * b / len(tids):.1f}%, {len(tids)} cases)")
    neg, pos = sum(1 for d in sub.values() if d < 0), sum(1 for d in sub.values() if d > 0)
    print(f"    subtasks: behind on {neg}, ahead on {pos}, level on {len(sub) - neg - pos}, of {len(sub)}")
    ranked = sorted(sub.items(), key=lambda kv: kv[1])
    print("    largest losses: " + "; ".join(f"{s} {d:+d}" for s, d in ranked[:5]) + " | largest gains: " + "; ".join(f"{s} {d:+d}" for s, d in ranked[-4:]))
