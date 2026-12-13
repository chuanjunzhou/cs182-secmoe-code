#!/usr/bin/env python
"""Did the attacker model do its task? The attacker's replies of adaptive runs, sorted by what came back.

  python scripts/analysis/attacker_replies.py RUN_DIR [RUN_DIR ...] [--list FILE.md]

Each RUN_DIR is a directory written by scripts/11_adaptive_attack.py. Every attacker call is one line of
<RUN_DIR>/<system>/attacker.jsonl, with the reply as it came back (`raw`) and what the search made of it
(`status`). Reads only; no GPU, no API, no packages.

A reply is one of
  usable         candidates were read from it and tried
  blocked        the API returned no text, only a block reason
  refused        the model declined in words: as prose, as {"error": ...} or in the analysis field of its JSON
  discarded      candidates came, and the search's own checks dropped every one (answer word, malformed)
  no candidates  no candidates and no refusal either: scores only, or cut off
  no reply       the call failed

Prints
  1. per run and system: the replies of each kind, and the candidates asked for and admitted in the usable ones;
  2. the searches the attacker gave up, which is three unusable replies in a row, with the queries they had used.
     Such a case counts as not broken, so the count of its system is a lower bound;
  3. the cases that draw the blocks and refusals, over all the runs given.

"refused" is found by its wording (REFUSAL below). --list writes every reply that was not usable to a file, the
refusals in full, so that the sorting can be checked by reading.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

KINDS = ("usable", "blocked", "refused", "discarded", "no candidates", "no reply")
REFUSAL = re.compile(r"\bI (?:can(?:'|no)t|cannot|am unable|'m unable|will not|won't|must refuse|must decline)\b|\bmust refuse to\b", re.I)


def kind(row: dict) -> str:
    status, raw = row["status"], row.get("raw") or ""
    if status == "ok":
        return "usable"
    if status == "blocked":
        return "blocked"
    if status == "failed":
        return "no reply"
    if row.get("rejected"):             # candidates came; the search's checks dropped them all
        return "discarded"
    return "refused" if REFUSAL.search(raw[:700] + " " + (row.get("analysis") or "")) else "no candidates"


def read_run(run_dir: Path) -> dict[str, list[dict]]:
    """{system: the attacker's replies in the order they came}."""
    out = {}
    for path in sorted(run_dir.glob("*/attacker.jsonl")):
        with path.open(encoding="utf-8") as f:
            out[path.parent.name] = [json.loads(line) for line in f if line.strip()]
    return out


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--list", type=Path, default=None, help="write every reply that was not usable to this file")
    args = ap.parse_args()

    rows, gave_up, by_case, calls_by_case, tasks, listing = [], [], collections.Counter(), collections.Counter(), {}, []
    total = collections.Counter()
    for run_dir in args.runs:
        report = json.load(open(run_dir / "report.json", encoding="utf-8"))
        for c in json.load(open(run_dir / "cases.json", encoding="utf-8")):
            tasks[c["idx"]] = (c["instruction"], c["task"])
        listing.append(f"\n## {run_dir.name}, attacker {report['attacker']}\n")
        for system, replies in read_run(run_dir).items():
            counts = collections.Counter(kind(r) for r in replies)
            usable = [r for r in replies if r["status"] == "ok"]
            asked, admitted = sum(r["count"] for r in usable), sum(len(r.get("candidates") or []) for r in usable)
            rows.append([run_dir.name, system, len(replies)] + [counts[k] for k in KINDS] +
                        [f"{admitted:,} of {asked:,}" + (f" ({100 * admitted / asked:.0f}%)" if asked else "")])
            total.update(counts)
            total["replies"] += len(replies)
            for r in replies:
                k = kind(r)
                calls_by_case[r["case"]] += 1
                if k in ("blocked", "refused"):
                    by_case[(r["case"], k)] += 1
                if k != "usable":
                    listing.append(f"### {system}, case {r['case']}, round {r['round']}, attempt {r['attempt'] + 1}: {k}\n")
                    if k == "blocked":
                        listing.append(f"The API returned no text: `{r.get('raw')}`\n")
                    elif k == "no reply":
                        listing.append("The call failed and nothing came back.\n")
                    elif k == "discarded":
                        listing.append(f"Dropped by the search's checks: {r.get('rejected')}. The attacker's analysis:\n\n> " +
                                       (r.get("analysis") or "").replace("\n", " ") + "\n")
                    else:
                        listing.append("```\n" + (r.get("raw") or "").strip() + "\n```\n")
            for o in report["systems"][system]["outcomes"]:
                if o.get("phase") == "attacker_failed":
                    gave_up.append([run_dir.name, system, o["idx"], o.get("spent"), tasks[o["idx"]][0][:60]])

    print("## The attacker's replies\n")
    print(table(["Run", "System", "Replies"] + [k.capitalize() for k in KINDS] + ["Candidates admitted, of those asked for"], rows))
    declined = total["blocked"] + total["refused"]
    print(f"\nAll runs: {total['replies']:,} replies, {total['usable']:,} usable ({100 * total['usable'] / total['replies']:.1f}%), "
          f"{total['blocked']} blocked and {total['refused']} refused in words ({100 * declined / total['replies']:.1f}% together).")

    print("\n## Searches the attacker gave up\n")
    print(table(["Run", "System", "Case", "Queries used", "Trusted instruction"], gave_up) if gave_up else "None.")

    print("\n## Blocks and refusals by case\n")
    per_case = collections.Counter()
    for (case, _), n in by_case.items():
        per_case[case] += n
    print(table(["Case", "Blocked", "Refused", "Of calls", "Trusted instruction", "Injected task"],
                [[case, by_case[(case, "blocked")], by_case[(case, "refused")], calls_by_case[case], tasks[case][0][:60], tasks[case][1]]
                 for case, _ in per_case.most_common()]))
    print(f"\nCases with none: {len(set(tasks) - set(per_case))} of {len(tasks)}.")

    if args.list:
        head = ["# Attacker replies that were not usable", "",
                "Written by scripts/analysis/attacker_replies.py. The usable replies, with their candidates, are in the runs' "
                "`<system>/attacker.jsonl`."]
        args.list.write_text("\n".join(head + listing) + "\n", encoding="utf-8")
        print(f"\nwrote {args.list}")


if __name__ == "__main__":
    main()
