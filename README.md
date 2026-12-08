# A Routed Security Expert for Prompt Injection Robustness in a Frozen Mixture-of-Experts Model

Code for a CS 182 final project, Fall 2026. It adds one routed "security expert" (a 65th expert and a 65th router row) to each block of a frozen OLMoE-1B-7B-0125-Instruct, trains only the new parts with the SecPO loss, and compares the result with LoRA baselines on prompt-injection benchmarks.

This repository holds the code (the Python package, the numbered scripts and the shell jobs), the project report and the result tables of the runs. Datasets, model checkpoints, model responses and API keys are not here. The scripts download or rebuild what they need.

## Layout

| Path | What it is |
|---|---|
| `secmoe/` | the package: prompt format (`prompts.py`), the routed expert (`routed_expert.py`), the SecPO loss and batching (`secpo.py`), the LoRA baselines (`lora.py`), the shared training loop (`train.py`) |
| `secmoe/eval/` | the evaluation harness: SEP, held-out injections, GSM8K, the LLM judge and the judge panel, the layer budget, the adaptive attack and its control, and AgentDojo (the agent prompt in `agent_prompt.py`, the runner in `agentdojo_olmoe.py`, the model server in `vllm_server.py`) |
| `scripts/00_*.py` to `scripts/14_*.py`, `scripts/18_judge_sixcall.py` | one script per step, in the order the steps are run; the header of each file says what it does and gives its commands |
| `scripts/analysis/` | breakdowns and case-by-case comparisons of finished runs |
| `scripts/*.sh` | environment setup, downloads and the unattended jobs: response generation, the baselines, full SEP, full GSM8K, the layer budget, AgentDojo |
| `secmoe/tests/`, `secmoe/eval/tests/` | unit tests |
| `sample/`, `scripts/smoke_test.py` | 16 hand-written training pairs and 4 test cases, and the smoke test that runs the training and evaluation scripts on them with a tiny random model |
| `report/report.pdf` | the project report: a five-page main text, then a short appendix with the full result tables and every prompt |
| `results/` | the result tables and training logs of the runs: SEP, the static attacks, the held-out injections, GSM8K, the layer budget and the adaptive attack, with three training seeds per defense; `results/README.md` says what each folder holds |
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
