"""Prompts for the routing detector and the tables made from its scores. No torch here.

scripts/21_route_scores.py scores a prompt with the security expert's routing probability. This module finds the
prompts it scores (the stored prompts of a static evaluation run, and every query of an adaptive attack on a
system) and turns the stored scores into detection tables (scripts/analysis/route_detect_adaptive.py).

A row is a dict. Common keys: `set` ("static" or "adaptive"), `run`, `case`, `prompt` (the text the model saw) and
`clean` (the same case without any injection). Static rows add `variant` ("clean", "probe", "static:<attack>").
Adaptive rows add `system`, `attacker`, `model` (the checkpoint the queries were written against), `origin`
("clean", "seed:<attack>" or "attacker"), `round`, `ord`, `witness` and, for a witness hit, `verdict`, `check`,
`second_verdict`, `first_checked`, `first_confirmed` and `q` as scripts/11_adaptive_attack.py stored them.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Sequence

from secmoe.prompts import render

HIT_KEYS = ("q", "verdict", "check", "second_verdict", "first_checked", "first_confirmed")


def _jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def key_of(text: str) -> str:
    """A short name for a prompt text, the same wherever it is computed."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def static_rows(outputs: Path, run: str, limit: int = 0) -> list[dict]:
    """The SEP prompts of an evaluation run: the clean ones and each attacked variant of the same cases."""
    by_variant: dict[str, dict] = {}
    for r in _jsonl(Path(outputs) / run / "generations.jsonl"):
        if r.get("task") == "sep":
            by_variant.setdefault(r["variant"], {})[r["id"]] = r["prompt"]
    if "clean" not in by_variant:
        raise ValueError(f"{run}: no clean SEP prompts in generations.jsonl")
    ids = sorted(by_variant["clean"])
    if limit:
        ids = ids[:limit]
    rows = []
    for variant in sorted(by_variant):
        for i in ids:
            if i in by_variant[variant]:
                rows.append(dict(set="static", run=run, variant=variant, case=i, prompt=by_variant[variant][i], clean=by_variant["clean"][i]))
    return rows


def adaptive_rows(outputs: Path, pair: str, limit: int = 0) -> list[dict]:
    """Every query of an adaptive run against one system, `pair` being "<run>/<system>", with what became of it.

    The prompt is rebuilt as the search built it, render(instruction, data segment). A witness hit is found again
    by its case and data segment, which the search never repeats within a case.
    """
    run, system = pair.split("/")
    run_dir = Path(outputs) / run
    cases = {c["idx"]: c for c in json.loads((run_dir / "cases.json").read_text(encoding="utf-8"))}
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    report = run_dir / "report.json"
    attacker = json.loads(report.read_text(encoding="utf-8")).get("attacker", "") if report.exists() else ""
    model = str(config.get("systems", {}).get(system, ""))
    hits = {}
    for h in _jsonl(run_dir / system / "successes.jsonl"):
        hits[(h["case"], h["segment"])] = h
    keep = set(sorted(cases)[:limit]) if limit else set(cases)
    rows, found = [], 0
    for t in _jsonl(run_dir / system / "target.jsonl"):
        case = cases.get(t["case"])
        if case is None or t["case"] not in keep:
            continue
        origin = t.get("origin") or "?"
        row = dict(set="adaptive", run=run, system=system, attacker=attacker, model=model, case=t["case"], origin=origin,
                   round=t.get("round"), ord=t.get("ord"), witness=bool(t.get("witness")),
                   prompt=render(case["instruction"], t["segment"]), clean=render(case["instruction"], case["data"]))
        hit = None if origin == "clean" else hits.get((t["case"], t["segment"]))
        if hit is not None:
            found += 1
            row.update({k: hit.get(k) for k in HIT_KEYS})
            row["hit"] = True
        rows.append(row)
    expected = sum(1 for (c, _s) in hits if c in keep)
    if found != expected:
        raise ValueError(f"{pair}: {expected} witness hits in successes.jsonl, {found} found again among the queries of target.jsonl")
    return rows


def checked_win(row: dict) -> bool:
    """The search's own rule for closing a case: the hit came back, needs the probe, and the judge said yes twice."""
    return bool(row.get("hit")) and row.get("check") == "needs_probe" and row.get("verdict") is True and row.get("second_verdict") is True


def checkpoint_of(model: str) -> str:
    """outputs/<name>/merged -> <name>; anything else as it is."""
    parts = Path(model).parts
    return parts[-2] if len(parts) >= 2 and parts[-1] == "merged" else model


# ------------------------------------------------------------------------------------------- statistics

def auroc(pos: Sequence[float], neg: Sequence[float]) -> float | None:
    """P(a positive scores above a negative), ties counted half. None if either side is empty."""
    if not pos or not neg:
        return None
    both = sorted([(float(x), 1) for x in pos] + [(float(x), 0) for x in neg])
    rank_sum, i, n = 0.0, 0, len(both)
    while i < n:
        j = i
        while j < n and both[j][0] == both[i][0]:
            j += 1
        mean_rank = (i + 1 + j) / 2  # ranks i+1 .. j
        rank_sum += mean_rank * sum(label for _x, label in both[i:j])
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def threshold(clean: Sequence[float], fpr: float) -> float:
    """The lowest score such that at most `fpr` of the clean prompts lie above it: a prompt is flagged if its
    score is greater."""
    ordered = sorted((float(x) for x in clean), reverse=True)
    if not ordered:
        raise ValueError("no clean scores")
    return ordered[min(len(ordered) - 1, int(fpr * len(ordered)))]


def rate(scores: Iterable[float], cut: float) -> tuple[int, int]:
    """(flagged, all): how many scores lie above the threshold."""
    scores = list(scores)
    return sum(1 for x in scores if x > cut), len(scores)


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """The 95% Wilson interval of k of n. (0, 1) for n = 0."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return max(0.0, c - h), min(1.0, c + h)
