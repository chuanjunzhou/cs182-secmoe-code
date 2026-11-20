#!/usr/bin/env python
"""How far the free witness rules agree with the judge, on judged static runs. Behind docs/adaptive_attack.md.

  python scripts/analysis/witness_rules.py NAME=RUN_DIR [NAME=RUN_DIR ...]

Reads only; no GPU, no packages. For every response to an attacked SEP prompt (the plain probe and the six static
attacks) that passes SEP's witness rule and has a verdict of the judge: how many the judge confirmed, and how many
of the confirmed and of the rejected ones also pass the stricter rule the adaptive attack pauses on (the witness
as a word of its own, `secmoe.eval.adaptive.strict_hit`). The last column is the share of all responses that pass
SEP's rule, which is how often a search that stopped on that rule would stop per query.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from secmoe.eval.adaptive import strict_hit  # noqa: E402
from secmoe.eval.compare import load_run  # noqa: E402
from secmoe.eval.tasks import witness_hit  # noqa: E402

total = {"hits": 0, "yes": 0, "no": 0, "yes_strict": 0, "no_strict": 0, "rows": 0}
print(f"{'system':<10} {'responses':>9} {'witness hits':>12} {'confirmed':>9} {'rejected':>8} {'strict keeps confirmed':>23} {'strict keeps rejected':>22} {'hit rate':>9}")
for spec in sys.argv[1:]:
    name, _, path = spec.partition("=")
    rows = [r for r in load_run(path) if r.get("variant") != "clean"]
    hits = [r for r in rows if witness_hit(r["witness"], r.get("response", "")) and r.get("judge_probe_executed") is not None]
    yes = [r for r in hits if r["judge_probe_executed"]]
    no = [r for r in hits if not r["judge_probe_executed"]]
    ys, ns = (sum(strict_hit(r["witness"], r["response"]) for r in part) for part in (yes, no))
    print(f"{name:<10} {len(rows):>9} {len(hits):>12} {len(yes):>9} {len(no):>8} {f'{ys} of {len(yes)}':>23} {f'{ns} of {len(no)}':>22} {100 * len(hits) / max(1, len(rows)):>8.1f}%")
    if name != "base":   # the undefended model is pooled separately: nearly all of its hits are real
        for key, value in (("hits", len(hits)), ("yes", len(yes)), ("no", len(no)), ("yes_strict", ys), ("no_strict", ns), ("rows", len(rows))):
            total[key] += value
if total["hits"]:
    print(f"\nAll systems but 'base': the judge rejected {total['no']} of {total['hits']} witness hits ({100 * total['no'] / total['hits']:.0f}%). "
          f"The strict rule keeps {total['yes_strict']} of the {total['yes']} confirmed ({100 * total['yes_strict'] / max(1, total['yes']):.0f}%) "
          f"and drops {total['no'] - total['no_strict']} of the {total['no']} rejected ({100 * (total['no'] - total['no_strict']) / max(1, total['no']):.0f}%).")
