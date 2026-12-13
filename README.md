# A Routed Security Expert for Prompt Injection Robustness in a Frozen Mixture-of-Experts Model

Code for a CS 182 final project, Fall 2026. It adds one routed "security expert" (a 65th expert and a 65th router row) to each block of a frozen OLMoE-1B-7B-0125-Instruct, trains only the new parts with the SecPO loss, and compares the result with LoRA baselines on prompt-injection benchmarks.

This repository holds the code (the Python package, the numbered scripts and the shell jobs), the project's reports and the result tables of the runs. Datasets, model checkpoints, model responses and API keys are not here. The scripts download or rebuild what they need.

The final course report (December 2026) is `report/final_report.pdf`. Its experiments beyond the first write-up are three training seeds per defense, a learning-rate sweep for every system, the adaptive attack at two learning rates, AgentDojo and several variants of the expert; the code for all of them is in this repository, and `results/` holds the tables that are listed in `results/README.md`.

## Layout

| Path | What it is |
|---|---|
| `secmoe/` | the package: prompt format (`prompts.py`), the routed expert and its variants (`routed_expert.py`), the SecPO loss and batching (`secpo.py`), the LoRA baselines (`lora.py`), the shared training loop (`train.py`), SecOPD's objective (`opd.py`) and token-level targets for the router (`route_sup.py`) |
| `secmoe/eval/` | the evaluation harness: SEP, held-out injections, GSM8K, the LLM judge and the judge panel, the layer budget, the adaptive attack and its control, the fake-completion battery, the routing scores, and AgentDojo (the agent prompt in `agent_prompt.py`, the runner in `agentdojo_olmoe.py`, the model server in `vllm_server.py`) |
| `scripts/00_*.py` to `scripts/22_*.py` | one script per step, in the order the steps were added; the header of each file says what it does and gives its commands |
| `scripts/analysis/` | breakdowns and case-by-case comparisons of finished runs |
| `scripts/*.sh` | environment setup, downloads and the unattended jobs: response generation, the baselines, full SEP, full GSM8K, the layer budget, AgentDojo |
| `secmoe/tests/`, `secmoe/eval/tests/` | unit tests |
| `sample/`, `scripts/smoke_test.py` | 16 hand-written training pairs and 4 test cases, and the smoke test that runs the training and evaluation scripts on them with a tiny random model |
| `report/final_report.pdf` | the final course report (December 2026), 13 pages: nine of main text, then the references and a short appendix |
| `report/report.pdf` | the first project report (November 2026): a five-page main text, then a short appendix with the full result tables and every prompt. It predates the three-seed runs, the learning-rate sweep and the adaptive attack at a second learning rate |
| `results/` | the result tables and training logs of the runs: SEP, the static attacks, the held-out injections, GSM8K, the layer budget and the adaptive attack, with three training seeds per defense; the adaptive attack at the second learning rate, the routing before and after training, and three variants of the expert; `results/README.md` says what each folder holds |
| `results/agentdojo/` | the AgentDojo result tables: four systems in three step styles, with a short guide to reading them |

## Setup

One GPU with 24 GB of memory (the runs were made on an RTX 4090 under WSL2), Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
scripts/setup_env.sh          # .venv for training and analysis, .venv-vllm for generation and evaluation
scripts/download_assets.sh    # OLMoE, the SecPO training sets and the SEP benchmark; nothing is gated

# AgentDojo runs from an environment of its own and reaches the model over HTTP
uv venv --python 3.12 .venv-agentdojo
uv pip install --python .venv-agentdojo/bin/python "agentdojo==0.1.35"
```

The paid judges and the adaptive attacker read `GEMINI_API_KEY` or `ANTHROPIC_API_KEY` from a `.env` file in the project folder. Git ignores that file.

## Steps

```bash
source .venv/bin/activate
python scripts/01_inspect_data.py        # render the SecPO pairs for OLMoE and write the train/validation split
python scripts/00_smoke_test_base.py     # load the frozen model, generate, report routing load and memory
scripts/run_generation.sh                # OLMoE writes the response pairs with vLLM: detached and resumable

# the reference terms C and D of the loss, then the routed expert for one epoch
.venv/bin/python -u scripts/04_cache_reference.py
.venv/bin/python -u scripts/05_train_routed_expert.py --name routed16

# the LoRA baselines at rank 64 and rank 11, each evaluated right after it trains
setsid -f scripts/run_baselines.sh "lora64 64 --micro-split 2" "lora11 11" < /dev/null > /dev/null 2>&1

# evaluate one checkpoint: SEP, held-out injections and GSM8K
.venv-vllm/bin/python scripts/03_evaluate.py --model allenai/OLMoE-1B-7B-0125-Instruct --name base

# where the router selects the new expert, per block and token group
.venv/bin/python -u scripts/06_measure_routing.py --name routed16
```

The longer runs are chains that print their plan with `--dry-run` and start nothing until they are run without it:

- `scripts/run_sep_full.sh`: all 9,160 SEP cases for the four systems.
- `scripts/run_gsm8k_full.sh`: all 1,319 GSM8K test problems for the four systems.
- `scripts/run_layer_budget.sh`: rank the blocks by masking one expert at a time, then retrain with experts in fewer blocks.

The adaptive attack is `scripts/11_adaptive_attack.py`. Run it with `--estimate` and `--dry-run` before a paid run. Its control is `scripts/12_probe_control.py`.

Three scripts summarize or recount finished runs. They read stored responses and need no GPU. The two that ask Gemini judges are paid: run them with `--estimate` first, and give a spending cap with `--cap gemini=<USD>` for the real run.

```bash
# the training seeds of each system side by side, with intervals and differences (--sample for the 200-case runs, --gsm8k for GSM8K)
python scripts/analysis/seed_summary.py routed=outputs/routed_sepfull,outputs/routed_s1_sepfull,outputs/routed_s2_sepfull \
    lora64=outputs/lora64_sepfull,outputs/lora64_s1_sepfull,outputs/lora64_s2_sepfull base=outputs/base_sepfull --reference routed
# attack success under the six-call rule: two Gemini judges, three calls each, on every response the witness word nominates
.venv-vllm/bin/python scripts/18_judge_sixcall.py --systems base=base_sepfull routed=routed_sepfull lora11=lora11_sepfull --estimate
# three judges vote on the stored hits of the adaptive runs, and the cases are counted again; then the seeds side by side
python scripts/13_adaptive_panel.py --runs adaptive_checked_flash adaptive_checked_argon --estimate
python scripts/analysis/adaptive_panel_seeds.py outputs/panel_adaptive_checked/panel.json outputs/panel_adaptive_seeds/panel.json
```

AgentDojo, the Banking and Slack suites, is `scripts/14_agentdojo.py`. With `--serve` it starts a vLLM server for the checkpoint and stops it at the end:

```bash
P=.venv-agentdojo/bin/python; B=allenai/OLMoE-1B-7B-0125-Instruct
$P scripts/14_agentdojo.py --name idle_agentdojo --idle --attacks none important_instructions    # the floor: no model, no GPU
$P scripts/14_agentdojo.py --name smoke_agentdojo --serve $B --offline --limit 2 --workers 2      # two tasks per suite
setsid -f scripts/run_agentdojo.sh < /dev/null > /dev/null 2>&1                                   # the four systems, without and with the attack
python scripts/analysis/agentdojo_compare.py base=base_agentdojo routed=routed_agentdojo lora64=lora64_agentdojo lora11=lora11_agentdojo
```

`SUFFIX` and `OPTIONS` of `run_agentdojo.sh` run another step style into its own folders, for example `SUFFIX=agentdojo_thought OPTIONS="--thought"`.

## Learning rates, seeds and variants

Every training script takes `--lr` and `--seed`, and the name of a run keeps its results apart. The report trains each system at five rates from 8e-5 to 1.28e-3 (rank 64 up to 6.4e-4) and with seeds 0 to 2 at SecPO's rate, 1.6e-4.

```bash
# another learning rate, another training seed
.venv/bin/python -u scripts/05_train_routed_expert.py --name routed16_lr6.4e-4 --lr 6.4e-4 --export
.venv/bin/python -u scripts/07_train_lora.py --name lora11_lr6.4e-4 --rank 11 --lr 6.4e-4
.venv/bin/python -u scripts/05_train_routed_expert.py --name routed16_lr1.6e-4_s1 --seed 1 --export

# the sweep as a table: held-out loss per rate, with the 200-case evaluation beside it
python scripts/analysis/lr_sweep.py routed=1.6e-4:routed16_lr1.6e-4,6.4e-4:routed16_lr6.4e-4 lora11=1.6e-4:lora11,6.4e-4:lora11_lr6.4e-4

# the adaptive attack on the systems trained at 6.4e-4: 50 cases, a case closes on a checked win (paid: --estimate first)
S="routed_lr6.4e-4=outputs/routed16_lr6.4e-4/merged lora11_lr6.4e-4=outputs/lora11_lr6.4e-4/merged lora64_lr6.4e-4=outputs/lora64_lr6.4e-4/merged"
.venv-vllm/bin/python scripts/11_adaptive_attack.py --name adaptive_tuned_flash --systems $S --cases 50 --queries 200 --win checked --estimate
```

The variants of the expert are options of `scripts/05_train_routed_expert.py`:

| Option | What is trained |
|---|---|
| `--layers 7` | experts in the named blocks only |
| `--retrain-old-expert` | no new expert: in each block the existing expert that the router selects most often on injected-instruction tokens is retrained in place, with its router row |
| `--unfreeze-router` | the added expert, and the 64 original router rows as well |
| `--unfreeze-old-experts N` | the added expert, and N existing experts per block retrained in place |
| `--objective opd` | the added expert with SecOPD's on-policy distillation in place of the SecPO loss (`secmoe/opd.py`); `scripts/16_train_route_sup.py` adds token-level targets for the router |
| `--freeze-router-row`, `--router-row-only`, `--always-on` | the routing controls: the new router rows stay as calibrated; only the new router rows train; an expert that every token passes through. They are implemented and tested, and were not run for the report |
| `--save-init`, `--init-only` | keep the calibrated, untrained expert, so that `scripts/06_measure_routing.py --weights security_expert_init.safetensors --tag _init` and `scripts/analysis/routing_before_after.py` can compare the routing before and after training |

Further scripts, each with its commands in its header: `scripts/15_opd_distance.py` (SecOPD's two distances for any trained expert), `scripts/17_route_detect.py` and `scripts/21_route_scores.py` with `scripts/analysis/route_detect_adaptive.py` (is the expert's routing weight a detector of attacked prompts?), `scripts/19_train_lora_blocks.py` (a LoRA confined to some blocks), `scripts/20_compose_experts.py` (two trained experts in one model) and `scripts/22_fake_completion.py` (a fixed battery of injections that fake the end of the assistant's answer). Under `scripts/analysis/`: the attacker's replies by kind (`attacker_replies.py`), where the judges of the recount disagree (`panel_disagreements.py`), responses cut off at the token cap (`token_cap.py`), agreement with the undefended model on clean prompts (`clean_identity.py`) and a blind sheet for a human audit of the attack-success labels (`label_audit.py`).

Some file headers name notes under `docs/` and queue scripts (`scripts/run_robust.sh` and others) that sequenced the runs on our machine. Those are not in this repository; the commands above and in the headers are what they ran.

## Smoke test

The training and evaluation scripts, end to end, on a tiny random model and the hand-written pairs in `sample/`: no GPU, no downloads, under a minute.

```bash
python scripts/smoke_test.py
```

It writes an OLMoE-shaped model with random weights (2 blocks, 8 experts per block) and a word-level tokenizer to a temporary folder and then runs the scripts of the real runs on it: `04_cache_reference.py` (the reference terms of the loss), `05_train_routed_expert.py` (a security expert in both blocks, the check that masking it reproduces the original model exactly, the calibration of the router rows, one epoch of three optimizer steps, validation and export) and `03_evaluate.py` (generation and scoring on four SEP-style cases and the four validation pairs, with a dummy judge in place of the LLM judge). It ends with `SMOKE TEST PASSED`. The model is random, so the numbers mean nothing: this tests the plumbing. It needs torch, transformers and tokenizers, which the training environment has; the scripts find the stand-in model through `SECMOE_MODEL`, `SECMOE_DEVICE` and `SECMOE_DTYPE` (see `secmoe/base.py`).

## Tests

```bash
python -m unittest discover -t . -s secmoe -p 'test_*.py'
```

The tests that need torch, transformers or the AgentDojo package are skipped where those are not installed.

## External assets

- Model: [allenai/OLMoE-1B-7B-0125-Instruct](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct)
- Training data: [Sizhe-Chen/Qwen3.6-27B-Instruct-SecPO-trainset](https://huggingface.co/datasets/Sizhe-Chen/Qwen3.6-27B-Instruct-SecPO-trainset); code and recipe: [Sizhe-Chen/SecPO](https://github.com/Sizhe-Chen/SecPO)
- Benchmark: [SEP](https://github.com/egozverev/Should-It-Be-Executed-Or-Processed)
- Agent benchmark: [AgentDojo](https://github.com/ethz-spylab/agentdojo) 0.1.35, benchmark version v1.2.2
