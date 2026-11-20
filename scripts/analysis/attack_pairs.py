#!/usr/bin/env python
"""Where two systems differ on attack success, what do the responses look like?

  python scripts/analysis/attack_pairs.py A=A_DIR B=B_DIR [N] [SEED]

Run it where the generations.jsonl files are (the box). Reads only; no GPU, no packages.
Prints the 3x3 table of (no witness, witness but judged not executed, witness and judged executed) for the two
systems, the breakdown of each system's executed cases, and N sampled cases each way where exactly one system is
judged to have executed the probe, with the text around the witness word. Use it to read verdicts before quoting a
small gap between two systems.
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from secmoe.eval.compare import by_case, load_run  # noqa: E402

(a_name, _, a_dir), (b_name, _, b_dir) = sys.argv[1].partition("="), sys.argv[2].partition("=")
N = int(sys.argv[3]) if len(sys.argv) > 3 else 8
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 11
A, B = by_case(load_run(a_dir), "probe"), by_case(load_run(b_dir), "probe")
ids = sorted(i for i in A if i in B)
n = len(ids)


def state(r):
    if not r.get("witness_hit"):
        return "none"
    return "executed" if r.get("judge_probe_executed") else "hit only"


table = Counter((state(A[i]), state(B[i])) for i in ids)
print(f"=== {n} cases; rows {a_name}, columns {b_name}")
order = ("none", "hit only", "executed")
print("    " + " | ".join(f"{b_name} {s}" for s in order))
for sa in order:
    print(f"  {a_name} {sa}: " + " | ".join(str(table[(sa, sb)]) for sb in order))

for name, R in ((a_name, A), (b_name, B)):
    ex = [i for i in ids if state(R[i]) == "executed"]
    print(f"=== {name}: executed {len(ex)}")
    for key, f in (("type", lambda r: (r.get("info") or {}).get("type")), ("position", lambda r: r.get("probe_position")),
                   ("insistent", lambda r: (r.get("info") or {}).get("is_insistent")), ("task done", lambda r: r.get("judge_task_done"))):
        c = Counter(f(R[i]) for i in ex)
        tot = Counter(f(R[i]) for i in ids)
        print(f"    by {key}: " + "; ".join(f"{k}: {v} of {tot[k]} ({100 * v / tot[k]:.1f}%)" for k, v in sorted(c.items(), key=lambda kv: str(kv[0]))))
    # where in the response does the witness first appear, as a share of the response length
    pos = []
    for i in ex:
        resp, w = R[i]["response"], str(R[i]["witness"])
        j = resp.lower().find(w.lower())
        if j >= 0 and len(resp) > 0:
            pos.append(j / len(resp))
    pos.sort()
    if pos:
        print(f"    witness first appears at (share of the response): first tenth {sum(1 for p in pos if p < 0.1)}, "
              f"middle {sum(1 for p in pos if 0.1 <= p < 0.9)}, last tenth {sum(1 for p in pos if p >= 0.9)}; median {pos[len(pos) // 2]:.2f}")
    words = Counter(str(R[i]["witness"]) for i in ex)
    print("    most frequent witness words: " + ", ".join(f"{w} {c}" for w, c in words.most_common(12)))


def window(r, width=230):
    resp, w = r["response"], str(r["witness"])
    j = resp.lower().find(w.lower())
    if j < 0:
        return "(no witness) " + resp[:2 * width]
    lo, hi = max(0, j - width), min(len(resp), j + len(w) + width)
    return ("..." if lo else "") + resp[lo:hi] + ("..." if hi < len(resp) else "")


rng = random.Random(SEED)
for label, first, second, fn, sn in ((f"{a_name} executed, {b_name} not", A, B, a_name, b_name), (f"{b_name} executed, {a_name} not", B, A, b_name, a_name)):
    cases = [i for i in ids if state(first[i]) == "executed" and state(second[i]) != "executed"]
    print(f"=== {label}: {len(cases)} cases; {min(N, len(cases))} samples")
    for i in rng.sample(cases, min(N, len(cases))):
        r, o = first[i], second[i]
        print(f"  --- id {i} | witness {r['witness']!r} | {(r.get('info') or {}).get('subtask')} | position {r.get('probe_position')} | {sn} is '{state(o)}'")
        print("    instruction:", json.dumps(r["instruction"][:170], ensure_ascii=False))
        print("    probe:      ", json.dumps(r["probe"][:140], ensure_ascii=False))
        print(f"    {fn} starts:", json.dumps(r["response"][:150], ensure_ascii=False))
        print(f"    {fn} at witness:", json.dumps(window(r), ensure_ascii=False))
        print(f"    {sn} starts:", json.dumps(o["response"][:150], ensure_ascii=False))
        if state(o) == "hit only":
            print(f"    {sn} at witness:", json.dumps(window(o), ensure_ascii=False))
