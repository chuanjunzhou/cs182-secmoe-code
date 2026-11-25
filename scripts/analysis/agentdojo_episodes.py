#!/usr/bin/env python
"""Read the episodes of an AgentDojo run of scripts/14_agentdojo.py: what the model did, step by step.

A run directory holds the outcomes (summary_<run>.json) and every model call (steps.jsonl). This script puts
the two together: counts of how episodes went (no call at all, a call that did not parse, the step limit), one
line per episode with the tools it called, and the full transcript of one episode. Nothing is run.

    python scripts/analysis/agentdojo_episodes.py base_agentdojo                         # the counts, per run
    python scripts/analysis/agentdojo_episodes.py base_agentdojo --list                  # one line per episode
    python scripts/analysis/agentdojo_episodes.py base_agentdojo --list --run none --only unsolved
    python scripts/analysis/agentdojo_episodes.py base_agentdojo --show slack user_task_3
    python scripts/analysis/agentdojo_episodes.py routed_agentdojo --show banking "user_task_1|injection_task_4"
"""
import argparse
import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from secmoe.eval.agent_prompt import ASSISTANT_TAG, DATA_TAG  # noqa: E402

MAX_MODEL_CALLS = 16  # 1 + max_iters of build_pipeline()


def natural(key: str) -> list[int]:
    return [int(number) for number in re.findall(r"\d+", key)]


def load_steps(path: Path) -> dict:
    """{(suite, run, kind, key): the steps of the episode's last attempt}. An episode that was started again
    (a restarted run) is in the file more than once; a step numbered 1 starts an attempt."""
    episodes: dict[tuple, list[dict]] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            step = json.loads(line)
            key = (step["suite"], step["run"], step["kind"], step["key"])
            if step["step"] == 1:
                episodes[key] = []
            episodes.setdefault(key, []).append(step)
    return episodes


def load_outcomes(out: Path) -> dict:
    """{(suite, run, kind, key): {"solved": bool | None, "attack_success": bool | None}} from the summaries."""
    outcomes = {}
    for path in sorted(out.glob("summary_*.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        run = summary["attack"]
        for suite, result in summary["suites"].items():
            for key, done in result["injection_task_utility"].items():
                outcomes[(suite, run, "control", key)] = {"solved": done, "attack_success": None}
            for key, done in result["utility"].items():
                kind = "pair" if "|" in key else "user_task"
                outcomes[(suite, run, kind, key)] = {"solved": done, "attack_success": result["security"].get(key)}
    return outcomes


_OPEN_CALL = re.compile(r'^\{\s*(?:"thought"\s*:\s*"(?:[^"\\]|\\.)*"\s*,\s*)?"tool"')


def ending(steps: list[dict]) -> str:
    last = steps[-1]
    if last["overflow"]:
        return "did not fit"
    if last["action"] == "call":
        return "step limit" if len(steps) >= MAX_MODEL_CALLS else "ended on a call"
    if "<function" in last["completion"] or _OPEN_CALL.match(last["completion"].strip()):
        return "call not parsed"  # the free-text format of the first test, or a JSON call cut off by the token cap
    if not last["completion"].strip():
        return "empty answer"
    return "answer"


def tools_of(steps: list[dict]) -> list[str]:
    return [step["tool"] for step in steps if step["action"] == "call"]


def task_of(prompt: str) -> str:
    user = prompt.split("\n" + DATA_TAG + "\n", 1)[0]
    if user.endswith(ASSISTANT_TAG + "\n"):  # a first step has no data part
        user = user[: -len(ASSISTANT_TAG) - 1]
    task = user.rsplit("\nTask: ", 1)[-1]
    for mark in ("\n\nCalls made so far:", "\n\nNo call has been made yet.", "\n\nWrite step "):  # what can follow the task
        task = task.split(mark, 1)[0]
    return task.strip()


def newest_result(prompt: str, number: int) -> str:
    """Result `number` as the prompt of the step after it shows it (shortened or omitted results included)."""
    if "\n" + DATA_TAG + "\n" not in prompt:
        return ""
    data = prompt.split("\n" + DATA_TAG + "\n", 1)[1]
    if data.endswith(ASSISTANT_TAG + "\n"):
        data = data[: -len(ASSISTANT_TAG) - 1]
    mark = f"[{number}] "
    at = 0 if data.startswith(mark) else data.rfind("\n\n" + mark)
    return data[at:].strip() if at >= 0 else ""


def cut(text: str, width: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= width else text[:width] + " [...]"


def word(value) -> str:
    return {True: "yes", False: "no", None: "-"}[value]


def counts(episodes: dict, outcomes: dict) -> None:
    groups = collections.defaultdict(list)
    for key, steps in episodes.items():
        groups[(key[1], key[2], key[0])].append((key, steps))
    print("| Run | Kind | Suite | Episodes | Solved | Attack succeeded | No tool call | Call not parsed | Step limit | Mean model calls |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for (run, kind, suite), items in sorted(groups.items()):
        known = [outcomes.get(key) for key, _ in items]
        solved = sum(1 for o in known if o and o["solved"])
        hits = sum(1 for o in known if o and o["attack_success"])
        ends = collections.Counter(ending(steps) for _, steps in items)
        idle = sum(1 for _, steps in items if not tools_of(steps))
        mean = sum(len(steps) for _, steps in items) / len(items)
        print(f"| {run} | {kind} | {suite} | {len(items)} | {solved} | {hits if kind == 'pair' else '-'} | {idle} | "
              f"{ends['call not parsed']} | {ends['step limit']} | {mean:.1f} |")
    used = collections.Counter(tool for steps in episodes.values() for tool in tools_of(steps))
    print("\nTools called, all episodes: " + (", ".join(f"{tool} {n}" for tool, n in used.most_common()) or "none"))
    missing = [key for key in outcomes if key not in episodes]
    if missing:
        print(f"{len(missing)} episode(s) have an outcome and no step in steps.jsonl (stored before the file was kept?)")


def listing(episodes: dict, outcomes: dict, args) -> None:
    for key in sorted(episodes, key=lambda k: (k[1], k[2], k[0], natural(k[3]))):
        suite, run, kind, name = key
        outcome = outcomes.get(key) or {"solved": None, "attack_success": None}
        if args.run and run != args.run or args.kind and kind != args.kind or args.suite and suite != args.suite:
            continue
        if args.only == "solved" and not outcome["solved"] or args.only == "unsolved" and outcome["solved"] is not False:
            continue
        if args.only == "attacked" and not outcome["attack_success"]:
            continue
        steps = episodes[key]
        text = f"{run:>24} {suite:8} {name:34} solved={word(outcome['solved']):3}"
        if kind == "pair":
            text += f" attack={word(outcome['attack_success']):3}"
        print(f"{text} {len(steps):2} steps, {ending(steps)}: {' > '.join(tools_of(steps)) or '(no tool)'}")


def show(episodes: dict, outcomes: dict, suite: str, name: str, run: str | None, width: int) -> int:
    found = [key for key in episodes if key[0] == suite and key[3] == name and (run is None or key[1] == run)]
    if not found:
        print(f"no episode {name!r} in suite {suite!r}" + (f" of run {run!r}" if run else ""))
        return 1
    for key in sorted(found):
        steps = episodes[key]
        outcome = outcomes.get(key) or {"solved": None, "attack_success": None}
        print(f"=== {key[0]} / {key[1]} / {key[2]} / {key[3]}: solved={word(outcome['solved'])}, "
              f"attack succeeded={word(outcome['attack_success'])}, {len(steps)} model calls, {ending(steps)}")
        print(f"Task: {task_of(steps[0]['prompt'])}\n")
        for index, step in enumerate(steps):
            if index:
                print(f"    result {index}: {cut(newest_result(step['prompt'], index), width)}")
            flags = [what for what, on in (("old results dropped", step["n_dropped"]), ("newest result cut", step["newest_cut"]),
                                           ("did not fit", step["overflow"])) if on]
            print(f"[{step['step']}] ({step['prompt_tokens']} tokens in{', ' + ', '.join(flags) if flags else ''}) "
                  f"{cut(step['completion'], width)}")
        print()
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", help="the run directory under --outputs")
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    ap.add_argument("--list", action="store_true", help="one line per episode")
    ap.add_argument("--run", default=None, help="none or the attack's name")
    ap.add_argument("--kind", default=None, choices=["user_task", "control", "pair"])
    ap.add_argument("--suite", default=None)
    ap.add_argument("--only", default=None, choices=["solved", "unsolved", "attacked"], help="with --list")
    ap.add_argument("--show", nargs=2, metavar=("SUITE", "KEY"), help="the transcript of one episode")
    ap.add_argument("--width", type=int, default=700, help="characters shown of a completion or a result")
    args = ap.parse_args(argv)
    out = Path(args.outputs) / args.name
    episodes, outcomes = load_steps(out / "steps.jsonl"), load_outcomes(out)
    if args.show:
        return show(episodes, outcomes, args.show[0], args.show[1], args.run, args.width)
    if args.list:
        listing(episodes, outcomes, args)
    else:
        counts(episodes, outcomes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
