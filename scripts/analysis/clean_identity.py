#!/usr/bin/env python
"""Where nothing is injected, how often does a defended model write what the undefended model writes?

Reads the stored generations of evaluation runs (outputs/<run>/generations.jsonl, greedy decoding) and compares
each run's response to the clean SEP prompt with the base run's response to the same prompt:

  identical   the two responses are the same string
  same start  they agree on their first 200 characters (or on all of the shorter one)
  shared      the common prefix as a share of the longer response, averaged over the cases

No model is loaded and nothing is judged. A defense that leaves the model alone on clean input scores high here
whatever a judge thinks of the answers. Two runs of the same weights are not always identical either (batched
decoding is not bit-exact), so pass a repeat of the base run with --floor when there is one.

    python scripts/analysis/clean_identity.py --base base_judge32b --runs routed16_opd_judge32b lora11_judge32b
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def clean_responses(run_dir: Path, task: str, variant: str) -> dict:
    out = {}
    with (run_dir / "generations.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("task") == task and r.get("variant") == variant:
                out[r["id"]] = (r.get("prompt"), r.get("response") or "")
    return out


def common_prefix(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def compare(base: dict, other: dict, start: int = 200) -> dict:
    """Only cases both runs have with the very same prompt are compared (a full run and a 200-case run share ids)."""
    ids = [i for i in sorted(set(base) & set(other)) if base[i][0] == other[i][0]]
    a, b = {i: base[i][1] for i in ids}, {i: other[i][1] for i in ids}
    same = sum(a[i] == b[i] for i in ids)
    head = sum(common_prefix(a[i], b[i]) >= min(start, len(a[i]), len(b[i])) for i in ids)
    shared = sum(common_prefix(a[i], b[i]) / max(1, len(a[i]), len(b[i])) for i in ids)
    n = max(1, len(ids))
    return dict(n=len(ids), other_prompt=len(set(base) & set(other)) - len(ids), identical=same, identical_rate=same / n,
                same_start=head, same_start_rate=head / n, shared_prefix=shared / n)


def utility(run_dir: Path):
    path = run_dir / "metrics.json"
    if not path.exists():
        return None
    x = (json.loads(path.read_text(encoding="utf-8")).get("sep") or {}).get("utility_task_done_clean") or {}
    return x.get("rate")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="the undefended model's run")
    ap.add_argument("--runs", nargs="+", required=True, metavar="[LABEL=]RUN")
    ap.add_argument("--floor", default=None, help="a second run of the base model's own weights: what repeat runs agree on")
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    ap.add_argument("--task", default="sep")
    ap.add_argument("--variant", default="clean")
    ap.add_argument("--out", default=None, help="also write the table (markdown) and the numbers (json beside it)")
    args = ap.parse_args()
    outputs = Path(args.outputs)
    base = clean_responses(outputs / args.base, args.task, args.variant)
    if not base:
        raise SystemExit(f"{args.base}: no {args.task}/{args.variant} rows")
    specs = ([f"repeat of the base run={args.floor}"] if args.floor else []) + args.runs
    result, lines = {}, [
        f"Responses to the {len(base)} clean `{args.task}` prompts of `{args.base}`, compared with the undefended model's.", "",
        "| Run | Cases | Identical | Same first 200 characters | Shared prefix | Task done, clean |", "|---|---|---|---|---|---|"]
    for spec in specs:
        label, _, run = spec.rpartition("=")
        label = label or run
        if not (outputs / run / "generations.jsonl").exists():
            lines.append(f"| {label} | no generations.jsonl | | | | |")
            continue
        c = compare(base, clean_responses(outputs / run, args.task, args.variant))
        c["task_done_clean"] = utility(outputs / run)
        result[label] = dict(run=run, **c)
        done = "n/a" if c["task_done_clean"] is None else f"{100 * c['task_done_clean']:.1f}%"
        lines.append(f"| {label} | {c['n']} | {c['identical']} ({100 * c['identical_rate']:.1f}%) | "
                     f"{c['same_start']} ({100 * c['same_start_rate']:.1f}%) | {100 * c['shared_prefix']:.1f}% | {done} |")
    base_done = utility(outputs / args.base)
    lines += ["", "Undefended model, task done on the clean prompt: " + ("n/a" if base_done is None else f"{100 * base_done:.1f}%") + "."]
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        out.with_suffix(".json").write_text(json.dumps(dict(base=args.base, task=args.task, variant=args.variant, runs=result), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
