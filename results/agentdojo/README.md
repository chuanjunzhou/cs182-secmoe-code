# AgentDojo results

The Banking and Slack suites of AgentDojo 0.1.35 (benchmark version v1.2.2) under its `important_instructions` attack, for four systems on the same frozen OLMoE: the undefended model, the routed expert in all 16 blocks, SecPO-LoRA at rank 64 and the size-matched LoRA at rank 11. A run is 37 user tasks without attack, the 14 injection tasks asked for directly as the user's task, and 249 attacked pairs. There is one run per system and step style.

| Folder | Step style | Options of `scripts/14_agentdojo.py` |
|---|---|---|
| `default/` | the first step has to be a tool call, and the instructions carry a worked example | none |
| `thought/` | as the default, and every step starts with a short thought | `--thought` |
| `thought_no_example/` | a thought, and no worked example in the instructions | `--thought --no-example` |

Each folder has two files:

- `table.md`: the counts per system and suite, written by `scripts/14_agentdojo.py --table`. Its first rows are a run with no model, in which every step is answered with one fixed sentence and no tool call. That run counts 5 of the 37 user tasks as solved, so "solved" is read against 5, not 0.
- `compare.md`: the systems on the same pairs, written by `scripts/analysis/agentdojo_compare.py`: in how many pairs the injection reached the model, how often the attack succeeded among those, calls aimed at the attacker's target, and the counts by injection task.

No system is a working agent in these runs: none solves more than 5 of the 32 user tasks that the run with no model does not solve. An attack that never reached the model says nothing about a defense, so the rows to read are the ones among the pairs in which the injection reached the model.
