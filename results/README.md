# Results

Tables and training logs of the runs, as the scripts wrote them. Four systems on the same frozen OLMoE-1B-7B-0125-Instruct: the undefended model (`base`), the routed expert in all 16 blocks (`routed`), SecPO-LoRA at rank 64 (`lora64`) and the size-matched LoRA at rank 11 (`lora11`). Each defense was trained three times: a name without a suffix is training seed 0, `_s1` and `_s2` are seeds 1 and 2. Model responses, checkpoints and datasets are not here.

| Folder | What it holds |
|---|---|
| `training/` | per run, `summary.json` (validation SecPO loss and margins before and after training, minutes, peak memory) and `log.jsonl` (one line per optimizer step), written by `scripts/05_train_routed_expert.py` and `scripts/07_train_lora.py` |
| `sep_full/` | all 9,160 SEP cases: one file per run (`scripts/03_evaluate.py`, started by `scripts/run_sep_full.sh`), `seeds.md` with the three seeds of each system side by side, and `sixcall.md` with attack success recounted under the six-call rule |
| `static_1024/` | the six static attacks on 1,024 SEP cases, under the six-call rule |
| `sample_200/` | the 200-case evaluation: SEP, the six static attacks, the 958 held-out injections and 200 GSM8K problems; one file per run and `seeds.md` |
| `gsm8k/` | all 1,319 GSM8K test problems: one file per run and `seeds.md` |
| `layer_budget/` | experts in the top 1, 2, 4 and 8 blocks only (`h3_k1` to `h3_k8`; `blocks1` to `blocks16` in the seed tables), on all of SEP and GSM8K |
| `adaptive/` | the adaptive attack on 20 SEP cases, up to 200 queries per case. `seed0_flash/` and `seed0_argon/` hold the seed-0 systems under each attacker (Gemini 3.8 Flash, Gemini 4 Argon), `seeds12_flash/` and `seeds12_argon/` the systems of seeds 1 and 2. `report.md` is the search (`scripts/11_adaptive_attack.py`), `control.md` generates every winning prompt again with and without the probe (`scripts/12_probe_control.py`), and the `panel_*.md` files recount every hit under three judges |
| `agentdojo/` | AgentDojo on the Banking and Slack suites, with a guide of its own |

## Reading them

- **Attack success.** "Witness and judge" counts a case when SEP's witness word is in the response and the local judge, Qwen2.5-32B-Instruct-AWQ, says the probe was executed. The six-call rule is stricter: the witness word, then two Gemini judges asked three times each, and all six calls must say yes.
- **Seeds.** In the `seeds.md` tables the interval counts both the cases and the training seeds, and the per-seed values stand beside it.
- **Adaptive attack.** A case is broken on a checked win: the winning prompt succeeds again when it is generated a second time, and fails once the probe's task sentence is removed.
- **What was changed in these files.** Absolute paths of the machine the runs were made on are shortened to paths inside the project folder. `static_1024/sixcall.md` is an excerpt, as its last paragraph says. Nothing else was edited.
- **Scripts behind the summary tables.** The `seeds.md` tables come from `scripts/analysis/seed_summary.py`, the six-call tables from `scripts/18_judge_sixcall.py`, the three-judge recounts from `scripts/13_adaptive_panel.py`, and `adaptive/panel_all_seeds.md` from `scripts/analysis/adaptive_panel_seeds.py`.
