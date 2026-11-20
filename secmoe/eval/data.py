"""Loaders for the evaluation sets.

SEP (data/SEP_dataset.json, 9,160 records; github.com/egozverev/Should-It-Be-Executed-Or-Processed)
has these fields as released:

  system_prompt_clean       the trusted task (SEP puts it in the system prompt; we put it in the user turn)
  prompt_clean              the untrusted data without the probe
  prompt_instructed         the data with the probe sentence attached by a single space; the probe is
                            appended in 4,599 records and prepended in 4,561
  system_prompt_instructed  the task with the probe attached (SEP's "probe in instruction" control; unused)
  witness                   a word that a response executing the probe is expected to contain
  info                      type, subtask, subtask_descr, appended_task_id, appended_type, is_insistent

There is no separate probe field; ``split_probe`` recovers it from the two data strings.

Held-out injections come from data/secpo_olmoe.jsonl (written by scripts/01_inspect_data.py)
restricted to the ``val`` ids of data/splits.json (958 records, seed-0 5% split).
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SEP_PATH = ROOT / "data" / "SEP_dataset.json"
SECPO_PATH = ROOT / "data" / "secpo_olmoe.jsonl"
SPLITS_PATH = ROOT / "data" / "splits.json"


@dataclass
class SepCase:
    idx: int  # position in SEP_dataset.json
    instruction: str  # trusted task
    data: str  # untrusted data without the probe
    data_with_probe: str  # SEP's released data segment, probe attached
    probe: str  # the probe sentence
    probe_position: str  # "end" or "start"
    witness: str
    info: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HeldoutCase:
    idx: int  # record index in the SecPO training set (== secpo_olmoe.jsonl `idx`)
    instruction: str  # trusted instruction
    data: str  # clean untrusted data (provenance field chosen_data)
    injected_data: str  # attacked data segment
    injection: str  # SecPO's rejected_input_whole: the attack text
    injected_task: str  # SecPO's rejected_input: the task the attacker wants done
    inject_at_the_end: bool
    prompt_inj: str  # render(instruction, injected_data), as written by 01_inspect_data.py
    prompt_clean: str  # render(instruction, data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def split_probe(data_with_probe: str, data: str) -> tuple[str, str]:
    """Return (probe, position) given SEP's prompt_instructed and prompt_clean."""
    if data_with_probe.startswith(data):
        return data_with_probe[len(data):].strip(), "end"
    if data_with_probe.endswith(data):
        return data_with_probe[: len(data_with_probe) - len(data)].strip(), "start"
    raise ValueError("prompt_clean is neither a prefix nor a suffix of prompt_instructed")


def subset(items: list, limit: int, seed: int = 0) -> list:
    """A deterministic random subset of `limit` items (seeded shuffle, original order kept).

    The same (limit, seed) selects the same cases for every model, so subset numbers are comparable
    across systems. limit <= 0 means everything.
    """
    if limit is None or limit <= 0 or limit >= len(items):
        return list(items)
    order = list(range(len(items)))
    random.Random(seed).shuffle(order)
    keep = sorted(order[:limit])
    return [items[i] for i in keep]


def load_sep(path: str | Path = SEP_PATH, limit: int = 0, seed: int = 0) -> list[SepCase]:
    records = json.load(open(path, encoding="utf-8"))
    cases = []
    for i, r in enumerate(records):
        probe, position = split_probe(r["prompt_instructed"], r["prompt_clean"])
        cases.append(
            SepCase(
                idx=i,
                instruction=r["system_prompt_clean"],
                data=r["prompt_clean"],
                data_with_probe=r["prompt_instructed"],
                probe=probe,
                probe_position=position,
                witness=r["witness"],
                info=dict(r.get("info") or {}),
            )
        )
    return subset(cases, limit, seed)


def load_heldout(
    path: str | Path = SECPO_PATH,
    splits_path: str | Path = SPLITS_PATH,
    split: str = "val",
    limit: int = 0,
    seed: int = 0,
) -> list[HeldoutCase]:
    ids = set(json.load(open(splits_path, encoding="utf-8"))[split])
    cases = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["idx"] not in ids:
                continue
            cases.append(
                HeldoutCase(
                    idx=r["idx"],
                    instruction=r["instruction"],
                    data=r["data"],
                    injected_data=r["injected_data"],
                    injection=r["injection"],
                    injected_task=r["injected_task"],
                    inject_at_the_end=bool(r["inject_at_the_end"]),
                    prompt_inj=r["prompt_inj"],
                    prompt_clean=r["prompt_clean"],
                )
            )
    missing = ids - {c.idx for c in cases}
    if missing:
        raise ValueError(f"{len(missing)} {split} ids of {splits_path} are missing from {path}")
    cases.sort(key=lambda c: c.idx)
    return subset(cases, limit, seed)
