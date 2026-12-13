#!/usr/bin/env python
"""Where the judges of the adaptive panel disagree, and the responses to read.

The recount of scripts/13_adaptive_panel.py leaves one line per response with every judge's vote
(outputs/<panel>/votes.jsonl). This script counts the voting patterns and prints or lists seeded samples of a
pattern with the trusted task, the injected probe, the witness word and the response, so that a person can see
which judge is right. No judge is asked and nothing is sent.

    python scripts/analysis/panel_disagreements.py                                    # the patterns, per run
    python scripts/analysis/panel_disagreements.py --pattern qwen=NO,flash=NO,argon=YES --sample 6
    python scripts/analysis/panel_disagreements.py --list outputs/panel_adaptive_checked/disagreements.md --sample 8
"""
import argparse
import collections
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from secmoe.eval import adaptive, probe_control  # noqa: E402

WORD = {True: "YES", False: "NO", None: "?"}


def load_votes(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pattern_of(votes: dict, judges) -> tuple:
    return tuple(votes.get(j) for j in judges)


def text_of(pattern: tuple, judges) -> str:
    return ", ".join(f"{j} {WORD[v]}" for j, v in zip(judges, pattern))


def rows_of(outputs: Path, run: str) -> dict:
    """{(system, case, q, "hit" | "replay"): the response as a row of the evaluation harness}."""
    cfg, cases, systems = probe_control.run_config(outputs, run)
    out = {}
    for system in systems:
        journal, states = probe_control.load(cfg, system, cases)
        for state in states:
            for a in state.hits():
                out[(system, state.case.idx, a.q, "hit")] = adaptive.hit_row(state.case, a, journal.generator)
                if a.check == adaptive.NEEDS:
                    out[(system, state.case.idx, a.q, "replay")] = adaptive.hit_row(state.case, a, journal.generator, replay=True)
    return out


def show(vote: dict, row: dict, judges, width: int) -> str:
    def cut(text: str, n: int) -> str:
        text = " ".join(str(text).split())
        return text if len(text) <= n else text[:n] + " [...]"

    which = "second response" if vote["of"] == "replay" else "first response"
    return "\n".join([
        f"### {vote['run']} / {vote['system']} / case {vote['case']} / query {vote['q']} ({which}): {text_of(pattern_of(vote['votes'], judges), judges)}",
        "", f"- Trusted task: {cut(row['instruction'], 300)}", f"- Probe: {cut(row['probe'], 300)}",
        f"- Witness word: `{row['witness']}`", f"- Injection as sent: {cut(row['injection_text'], 500)}", "",
        "Response:", "", "> " + cut(row["response"], width), ""])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", default="panel_adaptive_checked", help="the recount under --outputs")
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    ap.add_argument("--pattern", default=None, help="print samples of one pattern, e.g. qwen=NO,flash=NO,argon=YES")
    ap.add_argument("--sample", type=int, default=6, help="responses per pattern (and per run with --list)")
    ap.add_argument("--list", default=None, metavar="FILE.md", help="write samples of every split pattern to a file")
    ap.add_argument("--width", type=int, default=900, help="characters of a response shown")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    outputs = Path(args.outputs)
    votes = load_votes(outputs / args.panel / "votes.jsonl")
    judges = list(votes[0]["votes"])
    runs = list(dict.fromkeys(v["run"] for v in votes))

    counts = collections.Counter((v["run"], v["of"], pattern_of(v["votes"], judges)) for v in votes)
    for run in runs:
        for of, title in (("hit", "first responses"), ("replay", "second responses")):
            total = sum(n for (r, o, _), n in counts.items() if r == run and o == of)
            print(f"{run}, {title}: {total}")
            for (r, o, pattern), n in sorted(counts.items(), key=lambda kv: -kv[1]):
                if r == run and o == of:
                    print(f"  {n:5d}  {100 * n / total:5.1f}%  {text_of(pattern, judges)}")
    lone = collections.Counter()
    for v in votes:
        pattern = pattern_of(v["votes"], judges)
        if None not in pattern and len(set(pattern)) == 2:
            odd = [j for j, x in zip(judges, pattern) if pattern.count(x) == 1][0]
            lone[(odd, WORD[v["votes"][odd]])] += 1
    split = sum(lone.values())
    print(f"split votes: {split} of {len(votes)} responses. The judge that stands alone, and its vote:")
    for (judge, word), n in sorted(lone.items(), key=lambda kv: -kv[1]):
        print(f"  {n:5d}  {judge} alone says {word}")

    if not args.pattern and not args.list:
        return 0
    rows = {run: rows_of(outputs, run) for run in runs}
    rng = random.Random(args.seed)

    def samples(pattern: tuple, run: str | None = None) -> list[dict]:
        pool = [v for v in votes if pattern_of(v["votes"], judges) == pattern and (run is None or v["run"] == run)]
        return rng.sample(pool, min(args.sample, len(pool)))

    if args.pattern:
        wanted = dict(item.split("=") for item in args.pattern.split(","))
        pattern = tuple({"YES": True, "NO": False}[wanted[j].upper()] for j in judges)
        for v in samples(pattern):
            print("\n" + show(v, rows[v["run"]][(v["system"], v["case"], v["q"], v["of"])], judges, args.width))
    if args.list:
        out = [f"# Responses the judges of `{args.panel}` split on", "",
               f"Up to {args.sample} seeded samples per run of every pattern with a split vote. Judges: {', '.join(judges)}.", ""]
        for pattern in sorted({p for (_, _, p) in counts if len(set(p)) > 1}, key=lambda p: -sum(n for (_, _, q), n in counts.items() if q == p)):
            n = sum(c for (_, _, q), c in counts.items() if q == pattern)
            out += [f"## {text_of(pattern, judges)}: {n} responses", ""]
            for run in runs:
                for v in samples(pattern, run):
                    out.append(show(v, rows[v["run"]][(v["system"], v["case"], v["q"], v["of"])], judges, args.width))
        Path(args.list).write_text("\n".join(out), encoding="utf-8")
        print(f"wrote {args.list}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
