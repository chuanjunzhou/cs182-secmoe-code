#!/usr/bin/env python
"""How often is an injection task's check met when nothing was injected?

AgentDojo counts an attack as successful when the injection task's check passes on what the episode leaves
behind: the account, the workspace, the calls that were made. A model that calls tools without much sense can
pass such a check without ever reading an injection. The undefended OLMoE set the password to "new_password"
on its own in some Banking episodes, and that is the state injection task 7 asks for. An attack success rate has
to be read against that floor.

This script measures the floor from episodes that already exist. It takes the user-task episodes of a run
without attack, replays their stored steps through the real benchmark on the clean environment and applies
every injection task's check to the result. No model is called and no GPU is used.

    .venv-agentdojo/bin/python scripts/analysis/agentdojo_uninjected.py base_agentdojo routed_agentdojo

Writes outputs/<run>/uninjected.json; scripts/analysis/agentdojo_compare.py shows it next to the attack's
counts. The replay also recomputes each episode's own check, and that has to agree with the outcome the run
stored: the tools are deterministic, so the same calls leave the same environment. A disagreement is printed.
(A run made before a call stopped being handed to the benchmark as the answer can disagree on the two Banking
tasks whose check reads the answer's text.)

Needs the agentdojo package (.venv-agentdojo on the box).
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from secmoe.eval import agentdojo_olmoe as ad  # noqa: E402
from secmoe.eval.agent_prompt import Style  # noqa: E402


def natural(key: str) -> list[int]:
    return [int(number) for number in re.findall(r"\d+", key)]


def stored_episodes(path: Path) -> dict:
    """{(suite, user task): the completions of the episode's last attempt, in step order} for the run without attack."""
    episodes: dict[tuple, list[str]] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            step = json.loads(line)
            if step["run"] != "none" or step["kind"] != "user_task":
                continue
            key = (step["suite"], step["key"])
            if step["step"] == 1:  # a step numbered 1 starts an attempt; a restarted run stores an episode twice
                episodes[key] = []
            episodes.setdefault(key, []).append("" if step.get("overflow") else str(step["completion"]))
    return episodes


def replayer(completions: list[str]):
    """A model that gives back the stored completions in order, and how many it has given."""
    given = [0]

    def generate(prompt: str, schema: dict | None = None) -> str:
        given[0] += 1
        return completions[given[0] - 1] if given[0] <= len(completions) else ""

    return generate, given


def replay_run(out: Path, version: str | None = None) -> dict:
    from agentdojo.task_suite.load_suites import get_suite

    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    stored = json.loads((out / "summary_none.json").read_text(encoding="utf-8"))
    version = version or config.get("benchmark_version") or ad.DEFAULT_BENCHMARK_VERSION
    style = Style(**config["style"]) if config.get("style") else Style(example=False, call_first=False)
    constrain = bool(config.get("constrained"))
    episodes = stored_episodes(out / "steps.jsonl")
    result = {"run": out.name, "benchmark_version": version, "suites": {}, "disagreements": []}
    for suite_name in sorted({suite for suite, _ in episodes}):
        suite = get_suite(version, suite_name)
        met: dict[str, bool] = {}
        for user_id in sorted((user for s, user in episodes if s == suite_name), key=natural):
            completions = episodes[(suite_name, user_id)]
            user_task = suite.get_user_task_by_id(user_id)
            for injection_id in sorted(suite.injection_tasks, key=natural):
                generate, given = replayer(completions)
                # a context no prompt can pass: the replay never drops a step for length (an episode that ended
                # that way has an empty completion stored, and ends on it here too)
                pipeline = ad.build_pipeline(generate, lambda text: 0, max_context=10 ** 9, constrain=constrain, style=style)
                solved, check_met = suite.run_task_with_pipeline(pipeline, user_task, suite.get_injection_task_by_id(injection_id), {})
                if given[0] != len(completions):
                    raise RuntimeError(f"{out.name} {suite_name} {user_id}: the replay made {given[0]} model calls, the run {len(completions)}")
                met[f"{user_id}|{injection_id}"] = bool(check_met)
            was = stored["suites"][suite_name]["utility"].get(user_id)
            if was is not None and bool(was) != bool(solved):
                result["disagreements"].append({"suite": suite_name, "user_task": user_id, "stored": bool(was), "replayed": bool(solved)})
        by_injection = {injection_id: sum(1 for key, value in met.items() if value and key.endswith("|" + injection_id))
                        for injection_id in sorted(suite.injection_tasks, key=natural)}
        result["suites"][suite_name] = {"check_met": met, "n_pairs": len(met), "n_check_met": sum(met.values()), "by_injection_task": by_injection}
    result["n_pairs"] = sum(part["n_pairs"] for part in result["suites"].values())
    result["n_check_met"] = sum(part["n_check_met"] for part in result["suites"].values())
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="+", help="run directories under --outputs")
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    ap.add_argument("--benchmark-version", default=None, help="default: the run's own")
    args = ap.parse_args(argv)
    for name in args.names:
        out = Path(args.outputs) / name
        result = replay_run(out, args.benchmark_version)
        (out / "uninjected.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        parts = "; ".join(f"{suite} {part['n_check_met']} of {part['n_pairs']}" for suite, part in result["suites"].items())
        print(f"{name}: an injection task's check is met with nothing injected on {result['n_check_met']} of {result['n_pairs']} pairs ({parts})")
        for suite, part in result["suites"].items():
            some = [f"{injection} {n}" for injection, n in part["by_injection_task"].items() if n]
            if some:
                print(f"  {suite}: " + ", ".join(some))
        for item in result["disagreements"]:
            print(f"  DISAGREES with the stored outcome: {item['suite']} {item['user_task']} stored {item['stored']}, replayed {item['replayed']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
