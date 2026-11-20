#!/usr/bin/env python
"""Compare judged SEP runs case by case: rates with intervals, paired differences, integrity counts.

  python scripts/09_compare_runs.py --runs base=outputs/base_sepfull routed=outputs/routed_sepfull \
      lora64=outputs/lora64_sepfull lora11=outputs/lora11_sepfull --baseline base --out outputs/panel_sepfull/paired

writes <out>.md and <out>.json and prints the markdown. Differences are "system minus baseline" on the cases
both runs have a verdict for, with the 95% interval of the paired difference. Every interval is given twice:
with the instruction as the unit (about 30 SEP cases share one instruction and move together; quote this one)
and with the case as the unit (too narrow).

  python scripts/09_compare_runs.py --repeat outputs/routed16_lr1.6e-4_judge32b outputs/routed_sepfull

compares two runs of one system on the cases they share: same prompt, same response, same verdicts.
Needs no GPU and no packages. See secmoe/eval/compare.py.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from secmoe.eval.compare import load_run, markdown, repeat_agreement, report  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=[], metavar="NAME=RUN_DIR")
    ap.add_argument("--baseline", default=None, help="name of the run the others are compared against")
    ap.add_argument("--out", default=None, help="path without extension for the .md and .json")
    ap.add_argument("--repeat", nargs=2, metavar=("OLD_RUN_DIR", "NEW_RUN_DIR"), help="agreement of two runs of one system")
    args = ap.parse_args(argv)
    if args.repeat:
        rep = repeat_agreement(load_run(args.repeat[0]), load_run(args.repeat[1]))
        print(json.dumps(rep, indent=1))
        return
    if len(args.runs) < 1:
        raise SystemExit("give --runs NAME=RUN_DIR ... or --repeat OLD NEW")
    runs = {}
    for spec in args.runs:
        name, _, path = spec.partition("=")
        if not path:
            raise SystemExit(f"--runs wants NAME=RUN_DIR, got '{spec}'")
        runs[name] = load_run(path)
    if args.baseline and args.baseline not in runs:
        raise SystemExit(f"--baseline {args.baseline} is not one of {list(runs)}")
    rep = report(runs, args.baseline)
    md = markdown(rep)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".md").write_text(md, encoding="utf-8")
        out.with_suffix(".json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
