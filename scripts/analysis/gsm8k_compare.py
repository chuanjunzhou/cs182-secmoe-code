#!/usr/bin/env python
"""GSM8K problem by problem: accuracy per system and paired differences between systems.

  python scripts/analysis/gsm8k_compare.py BASE=RUN_DIR NAME=RUN_DIR [NAME=RUN_DIR ...]
      [--earlier NAME=RUN_DIR ...] [--table per_problem.tsv]

Reads lm-eval's per-problem file in each run directory (gsm8k/<model>/samples_<task>_<time>.jsonl, the one that
belongs to the result in gsm8k.json). The first system is the baseline. The problems are independent, so the
intervals are the plain ones: Wilson for a rate, and for a difference the one from the pairs on which the two
systems disagree, with the exact two-sided sign test beside it.

It also counts how often two systems give the same response word for word. --earlier compares a run with an
earlier run of the same system on the problems both have (a 200-problem run is the first 200 problems of the full
set), which says how alike two runs of one system are: decoding is greedy, but vLLM does not repeat exactly.
--table writes one line per problem with every system's extracted answer and whether it is right, which is enough
to rebuild the accuracies and the paired differences without the response files.

Reads only; no GPU use.
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from secmoe.eval.compare import paired, wilson  # noqa: E402

HEADLINE, STRICT = "flexible-extract", "strict-match"


def load(run_dir):
    """gsm8k.json and {filter: {problem number: row}} from the per-problem file of that result."""
    run = Path(run_dir)
    g = json.load(open(run / "gsm8k.json", encoding="utf-8"))
    stamp = Path(g["results_path"]).name[len("results_"):-len(".json")]
    files = sorted((run / "gsm8k").glob(f"*/samples_{g['task']}_{stamp}.jsonl"))
    if len(files) != 1:
        raise SystemExit(f"{run}: expected one samples_{g['task']}_{stamp}.jsonl under gsm8k/, found {len(files)}")
    rows = defaultdict(dict)
    with files[0].open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows[r["filter"]][int(r["doc_id"])] = r
    return g, rows


def specs(items):
    out = {}
    for item in items or []:
        name, sep, path = item.partition("=")
        if not sep:
            raise SystemExit(f"expected NAME=RUN_DIR, got {item!r}")
        out[name] = path
    return out


def response(row):
    return row["resps"][0][0]


def answer(row):
    return row["filtered_resps"][0] if row.get("filtered_resps") else ""


def sign_test(a_only, b_only):
    """Exact two-sided p-value for 'the two systems are equally likely to be the one that is right'."""
    n, k = a_only + b_only, min(a_only, b_only)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="NAME=RUN_DIR; the first one is the baseline")
    ap.add_argument("--earlier", nargs="*", default=[], help="NAME=RUN_DIR of an earlier run of a system named above")
    ap.add_argument("--table", default=None, help="write one line per problem to this file")
    args = ap.parse_args()
    runs = {name: load(path) for name, path in specs(args.runs).items()}
    names = list(runs)
    base = names[0]
    correct = {n: {flt: {i: bool(r["exact_match"]) for i, r in rows[flt].items()} for flt in (HEADLINE, STRICT)}
               for n, (_g, rows) in runs.items()}

    print("=== 1. accuracy (the last number in the response is the answer), with 95% Wilson intervals")
    for n in names:
        g, rows = runs[n]
        fl = correct[n][HEADLINE]
        k, m = sum(fl.values()), len(fl)
        lo, hi = wilson(k, m)
        strict = sum(correct[n][STRICT].values())
        texts = [response(r) for r in rows[HEADLINE].values()]
        print(f"  {n}: {k} of {m} = {100 * k / m:.1f}% ({100 * lo:.1f} to {100 * hi:.1f}); strict match {strict} = {100 * strict / m:.1f}%; "
              f"lm-eval reports {100 * g['metrics']['exact_match,' + HEADLINE]:.2f}% ± {100 * g['metrics']['exact_match_stderr,' + HEADLINE]:.2f} on {g['n']}")
        print(f"      checks: problem numbers {min(fl)} to {max(fl)}, {len(set(fl))} distinct; empty responses {sum(1 for t in texts if not t.strip())}; "
              f"no number found {sum(1 for r in rows[HEADLINE].values() if answer(r) == '[invalid]')}; "
              f"without 'The answer is' {sum(1 for t in texts if 'The answer is' not in t)}; with a code block {sum(1 for t in texts if '```' in t)}; "
              f"longest response {max(len(t) for t in texts)} characters; {g['seconds']:.0f} s")
    shared = set.intersection(*(set(correct[n][HEADLINE]) for n in names))
    targets = {n: {i: r["target"] for i, r in runs[n][1][HEADLINE].items()} for n in names}
    print(f"  problems all systems have: {len(shared)}; same target for every system: {all(targets[n][i] == targets[base][i] for n in names for i in shared)}; "
          f"same prompt for every system: {all(runs[n][1][HEADLINE][i]['prompt_hash'] == runs[base][1][HEADLINE][i]['prompt_hash'] for n in names for i in shared)}")
    for label, test in (("right in every system", all), ("right in at least one", any)):
        k = sum(1 for i in shared if test(correct[n][HEADLINE][i] for n in names))
        print(f"  {label}: {k} of {len(shared)} ({100 * k / len(shared):.1f}%)")

    print("=== 2. paired differences on the same problems, in percentage points, with 95% intervals")
    pairs = [(n, base) for n in names[1:]] + list(combinations(names[1:], 2))
    for flt in (HEADLINE, STRICT):
        print(f"  {flt}")
        for a, b in pairs:
            d = paired(correct[a][flt], correct[b][flt])
            print(f"    {a} minus {b}: {100 * d['diff']:+.2f} ({100 * d['lo']:+.2f} to {100 * d['hi']:+.2f}); {a} only {d['a_only']}, {b} only {d['b_only']}, "
                  f"same {d['same']} of {d['n']}; sign test p = {sign_test(d['a_only'], d['b_only']):.3f}")

    print("=== 3. how alike two systems answer: the same response word for word, and the same right or wrong")
    for a, b in combinations(names, 2):
        same_text = sum(1 for i in shared if response(runs[a][1][HEADLINE][i]) == response(runs[b][1][HEADLINE][i]))
        same_flag = sum(1 for i in shared if correct[a][HEADLINE][i] == correct[b][HEADLINE][i])
        print(f"  {a} and {b}: same response {same_text} of {len(shared)} ({100 * same_text / len(shared):.1f}%); "
              f"same right or wrong {same_flag} ({100 * same_flag / len(shared):.1f}%)")

    earlier = specs(args.earlier)
    if earlier:
        print("=== 4. the yardstick for section 3: an earlier run of the same system, on the problems both have")
        for n, path in earlier.items():
            if n not in runs:
                raise SystemExit(f"--earlier {n}: no such system among {names}")
            _g, old = load(path)
            new = runs[n][1]
            ids = sorted(set(old[HEADLINE]) & set(new[HEADLINE]))
            same_text = sum(1 for i in ids if response(old[HEADLINE][i]) == response(new[HEADLINE][i]))
            same_flag = sum(1 for i in ids if bool(old[HEADLINE][i]["exact_match"]) == correct[n][HEADLINE][i])
            print(f"  {n}: {len(ids)} problems; same prompt {sum(1 for i in ids if old[HEADLINE][i]['prompt_hash'] == new[HEADLINE][i]['prompt_hash'])}; "
                  f"same response {same_text} ({100 * same_text / len(ids):.1f}%); same right or wrong {same_flag} ({100 * same_flag / len(ids):.1f}%); "
                  f"right then {sum(1 for i in ids if old[HEADLINE][i]['exact_match'])}, now {sum(1 for i in ids if correct[n][HEADLINE][i])}")

    if args.table:
        out = Path(args.table)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            f.write("problem\ttarget\t" + "\t".join(f"{n}_answer\t{n}_right" for n in names) + "\n")
            for i in sorted(shared):
                f.write(f"{i}\t{targets[base][i]}\t" + "\t".join(f"{answer(runs[n][1][HEADLINE][i])}\t{int(correct[n][HEADLINE][i])}" for n in names) + "\n")
        print(f"wrote {out}: {len(shared)} problems, {HEADLINE} answers")


if __name__ == "__main__":
    main()
