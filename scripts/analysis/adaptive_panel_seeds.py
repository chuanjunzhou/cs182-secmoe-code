#!/usr/bin/env python
"""The panel recount of the adaptive attack over training seeds: the checkpoints of one kind side by side.

    python scripts/analysis/adaptive_panel_seeds.py outputs/panel_adaptive_checked/panel.json outputs/panel_adaptive_seeds/panel.json \\
        --out outputs/robust/adaptive_panel_seeds.md

Reads panel.json files of scripts/13_adaptive_panel.py. A system's label names its kind and its training seed
(routed_s1: the routed expert, seed 1); a label without a seed is the first run of its kind and counts as seed 0.
Runs with the same attacker are put together, so the recount of the first runs and the recount of the runs on the
new seeds give three checkpoints of each kind on the same cases.

Per attacker, for the search's own judge, each further judge and each rule of the panel (any, majority, unanimous):

  * the cases broken per seed and their mean, by the checked win at each query mark and by the protocol's count;
  * the cases the search had stopped early (+) and the cases with an open hit (~), summed over the seeds: they make
    a count a lower bound or leave it uncertain (secmoe/eval/adaptive_panel.py says how);
  * for the columns of --who, each kind's mean rate with an interval that counts the cases and the seeds, and the
    difference between two kinds on the same cases (secmoe/eval/seeds.py). Twenty cases and three seeds make
    these intervals wide: they say what the runs cannot rule out, not which defense is better.

Only kinds with two or more checkpoints are shown unless --all is given. No GPU and no network: it only reads files.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from secmoe.eval import seeds  # noqa: E402
from secmoe.eval.adaptive_panel import NAMES, PAIRS, marks, parts  # noqa: E402

TITLES = {"checked": "Checked win", "confirmed": "Protocol's count (the witness word and a YES on the first response)"}


def load(paths):
    """{attacker: {"runs", "budget", "columns", "judges", "kinds": {(kind, rate): {seed: {who: {metric: ...}}}}}}"""
    out = {}
    for path in paths:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for name, run in data["runs"].items():
            g = out.setdefault(run["attacker"], {"runs": [], "budget": run["budget"], "columns": list(data["columns"]),
                                                 "judges": dict(data["judges"]), "kinds": {}})
            if list(data["columns"]) != g["columns"]:
                raise SystemExit(f"{path}: its columns ({', '.join(data['columns'])}) are not those of the files before it ({', '.join(g['columns'])})")
            if run["budget"] != g["budget"]:
                raise SystemExit(f"{path} / {name}: a budget of {run['budget']} queries, and {g['budget']} in another run of the same attacker")
            g["runs"].append(name)
            for system, by_who in run["systems"].items():
                kind, rate, seed = parts(system)
                of_kind = g["kinds"].setdefault((kind, rate), {})
                seed = 0 if seed is None else seed
                if seed in of_kind:
                    raise SystemExit(f"{path} / {name} / {system}: seed {seed} of this kind is in two runs of the same attacker")
                of_kind[seed] = by_who
    return out


def broken(by_who, who, metric, budget):
    """{case: broken within the budget} of one checkpoint under one judge or rule."""
    return {c["idx"]: c["first"] is not None and c["first"] <= budget for c in by_who[who][metric]["cases"]}


def kind_name(key) -> str:
    kind, rate = key
    return NAMES.get(kind, kind) + (f", learning rate {rate}" if rate else "")


def table(header, rows) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def counts(group, keys, metric, budget) -> list[str]:
    rows = []
    for key in keys:
        of_kind = group["kinds"][key]
        cells = []
        for who in group["columns"]:
            ns = [sum(broken(of_kind[s], who, metric, budget).values()) for s in sorted(of_kind)]
            cells.append(" / ".join(str(n) for n in ns) + (f" ({sum(ns) / len(ns):.1f})" if len(ns) > 1 else ""))
        rows.append([f"{kind_name(key)}: seeds {', '.join(str(s) for s in sorted(of_kind))}"] + cells)
    return table(["System"] + group["columns"], rows)


def lower_bounds(group, keys) -> list[str]:
    rows = []
    for key in keys:
        of_kind = group["kinds"][key]
        cells = []
        for who in group["columns"]:
            early = sum(of_kind[s][who]["checked"]["stopped_early"] for s in of_kind)
            open_ = sum(of_kind[s][who]["checked"]["open_cases"] for s in of_kind)
            cells.append(" ".join(x for x in (f"+{early}" if early else "", f"~{open_}" if open_ else "") if x) or "0")
        rows.append([kind_name(key)] + cells)
    return table(["System"] + group["columns"], rows)


def rates(group, keys, who, metric, budget) -> list[str]:
    rows = []
    for key in keys:
        of_kind = group["kinds"][key]
        s = seeds.flag_summary([broken(of_kind[x], who, metric, budget) for x in sorted(of_kind)])
        rows.append([kind_name(key), s["seeds"], " / ".join(seeds.pct(r, 0) for r in s["per_seed"]), seeds.pct(s["mean"]),
                     "" if s.get("sd") is None else f"{100 * s['sd']:.1f}", f"{seeds.pct(s['lo'])} to {seeds.pct(s['hi'])}", s["n"]])
    return table(["System", "Seeds", "Per seed", "Mean", "SD", "95% interval", "Cases"], rows)


def differences(group, keys, who, metric, budget) -> list[str]:
    rows = []
    for first, second in PAIRS:
        for a in keys:
            for b in keys:
                if a[0] != first or b[0] != second or a[1] != b[1]:
                    continue
                fa = [broken(group["kinds"][a][x], who, metric, budget) for x in sorted(group["kinds"][a])]
                fb = [broken(group["kinds"][b][x], who, metric, budget) for x in sorted(group["kinds"][b])]
                d = seeds.flag_difference(fa, fb)
                w = d.get("welch")
                rows.append([f"{kind_name(a)} minus {kind_name(b)}", seeds.points(d["difference"]), f"{seeds.points(d['lo'])} to {seeds.points(d['hi'])}",
                             f"{100 * d['se_cases']:.1f}, {100 * d['se_seeds']:.1f}", seeds.p_text(w["p"]) if w else "", d["n"]])
    if not rows:
        return []
    return table(["Difference in points", "Mean", "95% interval", "SE cases, seeds", "Welch p", "Cases"], rows)


def markdown(groups, who_list=None, show_all=False) -> str:
    out = ["# The panel recount of the adaptive attack over training seeds", "",
           "Written by scripts/analysis/adaptive_panel_seeds.py from panel.json files of scripts/13_adaptive_panel.py. A cell lists the cases "
           "broken per seed, in the order of the seeds named in its row, and their mean in brackets. Seed 0 is the first run of a kind.", ""]
    for attacker, group in groups.items():
        keys = [k for k, of_kind in group["kinds"].items() if show_all or len(of_kind) > 1]
        out += [f"## Attacker {attacker}", "",
                f"Runs: {', '.join(group['runs'])}. Budget: {group['budget']} queries per case. Judges: " +
                "; ".join(f"`{j}` = {b}" for j, b in group["judges"].items()) + ".", ""]
        if not keys:
            out += ["No kind has more than one checkpoint under this attacker (--all shows the single ones).", ""]
            continue
        case_sets = {frozenset(c["idx"] for c in by_who[group["columns"][0]]["checked"]["cases"]) for k in keys for by_who in group["kinds"][k].values()}
        n = len(set.union(*(set(s) for s in case_sets)))
        if len(case_sets) > 1:
            out += [f"**The runs do not share all their cases** ({n} in all): a count is over a run's own cases, a rate over the cases every run has.", ""]
        for budget in marks(group["budget"]):
            out += [f"**{TITLES['checked']} within {budget} queries: cases broken of {n}**", ""] + counts(group, keys, "checked", budget) + [""]
        out += [f"**{TITLES['confirmed']} within {group['budget']} queries: cases broken of {n}**", ""]
        out += counts(group, keys, "confirmed", group["budget"]) + [""]
        out += [f"**How far the checked counts at {group['budget']} queries are lower bounds, summed over the seeds.** `+n`: cases the search's own judge "
                "had closed before the budget and in which this column accepts no win. `~n`: cases with a hit this column accepts or cannot decide "
                "whose win check was never run.", ""] + lower_bounds(group, keys) + [""]
        for who in (who_list or [c for c in (group["columns"][0], "majority") if c in group["columns"]]):
            if who not in group["columns"]:
                raise SystemExit(f"--who {who}: the files have the columns {', '.join(group['columns'])}")
            out += [f"**Rate of cases with a checked win within {group['budget']} queries under `{who}`, with the cases and the seeds counted**", ""]
            out += rates(group, keys, who, "checked", group["budget"]) + [""]
            diff = differences(group, keys, who, "checked", group["budget"])
            if diff:
                out += diff + [""]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("panels", nargs="+", help="panel.json files of scripts/13_adaptive_panel.py")
    ap.add_argument("--who", nargs="*", default=None, help="columns for the rate tables; default: the search's own judge and the majority")
    ap.add_argument("--all", action="store_true", help="also the kinds with one checkpoint")
    ap.add_argument("--out", default=None, help="also write the tables to this file")
    args = ap.parse_args(argv)
    text = markdown(load(args.panels), args.who, args.all)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return text


if __name__ == "__main__":
    main()
