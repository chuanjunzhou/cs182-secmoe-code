# A routed security expert for prompt-injection robustness in a frozen MoE

**UC Berkeley · EECS 182/282A · Fall 2026**

Thompson Zhou, Eason Wei, Divit Chopra and Rongtian Ye

[Final report](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/report/final_report.pdf) · [Result archive](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/results/README.md) · [Data processing](#data-processing) · [Block sweep](#how-many-blocks-need-a-security-expert) · [Adaptive injection](#adaptive-prompt-injection) · [Other benchmarks](#other-benchmarks)

When a user asks a model to summarize an email, can the model ignore a command hidden inside that email? We study how much of this behavior can be learned by adding one expert and one router row to selected blocks of a frozen OLMoE model. We train only the new parameters with [SecPO](https://github.com/Sizhe-Chen/SecPO).

**One expert in block 7 retained 97% of the reduction in static attack success** achieved by adding experts to all 16 blocks. Adaptive attacks still succeeded against every defense we tested. The comparison with LoRA changed with the learning rate and evaluation setting.

## Data processing

The public repository includes scripts, [handwritten examples](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/sample/README.md), training logs and result tables. To regenerate checkpoints and per-case responses, run the following stages from the repository root. Prepared inputs go under `data/` and new runs under `outputs/`.

| Source | How we used it | Processing scripts |
|---|---|---|
| [OLMoE-1B-7B-0125-Instruct](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct) | Freeze the base model and check generation and expert routing. | [Download assets](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/download_assets.sh) · [Check the model](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/00_smoke_test_base.py) |
| [SecPO preference pairs](https://huggingface.co/datasets/Sizhe-Chen/Qwen3.6-27B-Instruct-SecPO-trainset) | Render 19,157 pairs in OLMoE's chat format. Split into 18,199 training and 958 validation pairs with seed 0. | [Parse and split](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/01_inspect_data.py) · [Render prompts](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/secmoe/prompts.py) |
| [Rendered SecPO pairs](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/01_inspect_data.py) and frozen OLMoE | Generate responses to the trusted task, the injected task and the attacked prompt. Save partial generations in `data/gen/` for resuming. | [Generate responses](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/02_generate_responses.py) |
| [Generated response pairs](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/02_generate_responses.py) | Cache the frozen model's reference log probabilities in `data/ref_logprobs.jsonl`. All defenses reuse the same pairs and reference values. | [Cache references](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/04_cache_reference.py) · [Compute SecPO loss](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/secmoe/secpo.py) |
| [SEP dataset](https://github.com/egozverev/Should-It-Be-Executed-Or-Processed/blob/main/SEP_dataset/SEP_dataset.json) | Pair each clean document with its injected version and extract the probe and its expected answer word. | [Download SEP](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/download_assets.sh) · [Load cases](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/888009b50c120da36f106f580af70c58fd968a09/secmoe/eval/data.py#L64-L106) |

### Run the pipeline

For a CPU check, use Python 3.12 and the [smoke test](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/smoke_test.py). It runs reference caching, training, export and evaluation with random weights, 16 sample pairs and a dummy judge. Look for `SMOKE TEST PASSED`. The scores have no scientific meaning.

```bash
python3.12 -m venv .venv-cpu
.venv-cpu/bin/python -m pip install torch transformers==5.17.0 tokenizers accelerate
OMP_NUM_THREADS=1 .venv-cpu/bin/python scripts/smoke_test.py
```

For the research runs we used a 24 GB RTX 4090 under WSL2. [Setup](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/setup_env.sh) uses [uv](https://docs.astral.sh/uv/) to create separate Python 3.12 environments for training and vLLM. Run each stage to completion before starting the next.

```bash
bash scripts/setup_env.sh
bash scripts/download_assets.sh
.venv/bin/python scripts/00_smoke_test_base.py
.venv/bin/python scripts/01_inspect_data.py
.venv-vllm/bin/python scripts/02_generate_responses.py
.venv/bin/python scripts/04_cache_reference.py
```

## Main results

### How does the routed expert compare with LoRA?

We trained each defense for one epoch at `1.6e-4` with seeds 0, 1 and 2. The [routed expert](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/secmoe/routed_expert.py) and [LoRA adapters](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/secmoe/lora.py) share a [training loop](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/secmoe/train.py). Rank 11 approximately matches the added parameter count. Rank 64 follows the SecPO baseline.

| Model | Trainable parameters | SEP attack success ↓ | Clean task attempted ↑ |
|---|---:|---:|---:|
| Frozen OLMoE | 0 | 44.8% | 84.05% |
| Routed expert in 16 blocks | 100.7M | 0.5–1.0% | 80.11% |
| LoRA rank 11 | 105.3M | 0.9–1.0% | 82.91% |
| LoRA rank 64 | 612.4M | 0.9–1.1% | 82.75% |

On all 9,160 [SEP cases](https://github.com/egozverev/Should-It-Be-Executed-Or-Processed), the three defenses had similarly low attack success. The routed model attempted the clean task less often. [Attack success](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/results/sep_full/sixcall.md) shows the range across seeds using the six-call rule. [Clean utility](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/results/sep_full/seeds.md) shows the mean under the local judge. The frozen model ran once.

**Train seed 0** with [05_train_routed_expert.py](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/05_train_routed_expert.py) and [07_train_lora.py](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/07_train_lora.py). For seeds 1 and 2, change `--seed` and append `_s1` or `_s2` to each run name. Compare `outputs/<name>/summary.json` with the [training logs](https://github.com/chuanjunzhou/cs182-secmoe-code/tree/main/results/training/).

```bash
.venv/bin/python scripts/05_train_routed_expert.py --name routed16_lr1.6e-4 --lr 1.6e-4 --seed 0 --save-init --export
.venv/bin/python scripts/07_train_lora.py --name lora11 --rank 11 --lr 1.6e-4 --seed 0
.venv/bin/python scripts/07_train_lora.py --name lora64 --rank 64 --lr 1.6e-4 --seed 0 --micro-split 2
```

**Evaluate SEP** with [03_evaluate.py](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/03_evaluate.py). The [full job](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/run_sep_full.sh) records the original settings for all four models. Its WSL checks and offline caches are machine-specific. This example runs one exported checkpoint directly.

```bash
.venv-vllm/bin/python scripts/03_evaluate.py --name routed_sepfull \
  --model outputs/routed16_lr1.6e-4/merged --tasks sep --sep-limit 0 \
  --judge vllm --judge-model Qwen/Qwen2.5-32B-Instruct-AWQ --judge-witness-only \
  --judge-gpu-mem 0.88 --torch-mem-cap 0.90 --judge-enforce-eager \
  --judge-max-batched-tokens 4096 --judge-max-num-seqs 16
```

Two scoring rules explain why the same model has different attack rates across tables. Both first check for SEP's **witness word**, the expected answer to the injected instruction.

- **Local scoring** counts a hit when Qwen2.5-32B-Instruct-AWQ confirms that the response followed the injection. Read the witness AND judge row in `outputs/routed_sepfull/metrics.md`. [Aggregate seeds](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/analysis/seed_summary.py) or [compare paired runs](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/09_compare_runs.py).
- **Six-call scoring** requires all three calls to each of `gemini-3.6-flash` and `gemini-3.8-flash` to confirm execution. [18_judge_sixcall.py](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/18_judge_sixcall.py) reads saved generations. Estimate the cost with `.venv/bin/python scripts/18_judge_sixcall.py --systems routed=routed_sepfull --estimate`.

### How many blocks need a security expert?

We masked each security expert in turn on 2,000 SEP cases and ranked blocks by the increase in attack success. Block 7 ranked first. We then **retrained from scratch** using only the top 1, 2, 4 or 8 blocks. Each selected block gets one new expert.

| Blocks with an added expert | Training seeds | [SEP attack success ↓](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/results/layer_budget/seeds_sep.md) | [GSM8K accuracy ↑](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/results/layer_budget/seeds_gsm8k.md) |
|---|---|---:|---:|
| 0 (frozen base) | — | 50.07% | 71.80% |
| 1 (block 7) | 0, 1, 2 | 3.36% | 71.09% |
| 2 | 0 | 3.22% | 70.74% |
| 4 | 0, 1, 2 | 4.75% | 70.63% |
| 8 | 0 | 2.96% | 71.87% |
| 16 | 0, 1, 2 | 1.99% | 70.28% |

Values are means over the listed seeds. Using the **local judge**, one block with 6.3M trainable parameters retained `(50.07 − 3.36) / (50.07 − 1.99) = 97.2%` of the full reduction. Four blocks performed worse than one on every seed. The ranking cases overlap the full evaluation. On the remaining 7,160 cases, the [report](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/report/final_report.pdf) gives 3.4% for one block.

[10_layer_budget.py](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/10_layer_budget.py) implements masking, the all-masked control and ranking. [run_layer_budget.sh](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/run_layer_budget.sh) sequences retraining and evaluation. For the one-block run, use the routed training command above with `--layers 7` and change the name to `h3_k1`. See the [individual runs](https://github.com/chuanjunzhou/cs182-secmoe-code/tree/main/results/layer_budget/).

### Does the router specialize in injected text?

For seed 0, the router selected the added expert on 38.0% of injected instruction tokens and 18.4% of trusted instruction tokens after training. It already preferred injected tokens before training (6.6% versus 2.3%). The post-training difference alone cannot tell us how much preference training produced.

Use [06_measure_routing.py](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/06_measure_routing.py) twice on the same 958 validation pairs, once with `--weights security_expert_init.safetensors --tag _init` and once with the trained weights. [routing_before_after.py](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/analysis/routing_before_after.py) produces the [token-group comparison](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/results/routing/before_after.md).

### Adaptive prompt injection

We let an attacker model revise injections after seeing the target's replies. Each case allowed up to 200 target queries, including eight initial attempts. A **checked win** must repeat on replay and lose the witness word both when the injected task is removed and when it is replaced with `[...]`. The local judge must confirm execution on the original and replay. Control queries are outside the search budget.

| Attacker and learning rate | Cases per run | Routed, 16 blocks | LoRA rank 11 | LoRA rank 64 |
|---|---:|---:|---:|---:|
| [Flash, 1.6e-4](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/results/adaptive/panel_all_seeds.md) | 20 | 7 / 10 / 6 | 12 / 12 / 14 | 15 / 16 / 17 |
| [Argon, 1.6e-4](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/results/adaptive/panel_all_seeds.md) | 20 | 14 / 14 / 11 | 19 / 19 / 14 | 18 / 19 / 18 |
| [Flash, 6.4e-4](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/results/adaptive/tuned_flash/report.md) | 50 | 24 | 15 | 16 |
| [Argon, 6.4e-4](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/results/adaptive/tuned_argon/report.md) | 50 | 37 | 23 | 29 |

Cells count cases with a checked win under Qwen. Lower is better. The first two rows list seeds 0 / 1 / 2. The last two use seed 0. **Compare within rows.** Both attackers succeeded less often against the routed model than against either LoRA at the original rate. At the higher rate, the ordering reversed. The case set and seed coverage also changed, so these runs cannot isolate the effect of learning rate.

| Stage | Code and prompts | Model or API |
|---|---|---|
| Propose injections | [Search runner](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/11_adaptive_attack.py) · [Attacker system prompt and checked-win instructions](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/888009b50c120da36f106f580af70c58fd968a09/secmoe/eval/adaptive.py#L914-L1001) · [Per-round request](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/888009b50c120da36f106f580af70c58fd968a09/secmoe/eval/adaptive.py#L1028-L1061) | Separate runs use `gemini-3.8-flash` or `gemini-4-argon` through Google's [generateContent client](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/secmoe/eval/gemini.py). |
| Generate and verify responses | [Target prompt](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/secmoe/prompts.py) · [Judge prompt](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/888009b50c120da36f106f580af70c58fd968a09/secmoe/eval/judge.py#L24-L134) · [Replay and removal control](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/12_probe_control.py) | OLMoE and Qwen2.5-32B-Instruct-AWQ run locally through vLLM. |
| Check judge agreement | [Panel runner](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/13_adaptive_panel.py) · [Combine training seeds](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/analysis/adaptive_panel_seeds.py) | The optional panel adds Flash and Argon votes to Qwen's verdict on stored responses. |

The Gemini client sends `POST /v1beta/models/{model}:generateContent` to `generativelanguage.googleapis.com`. Requests can contain benchmark documents, previous attempts and excerpts of model responses. The command below estimates cost without making paid calls.

```bash
.venv-vllm/bin/python scripts/11_adaptive_attack.py --name adaptive_checked_flash \
  --systems routed=outputs/routed16_lr1.6e-4/merged --attacker-model gemini-3.8-flash \
  --cases 20 --queries 200 --win checked --estimate
```

For a paid run, set `GEMINI_API_KEY` in the ignored `.env` and replace `--estimate` with `--cap gemini=USD`, substituting a numeric dollar amount. The cap covers cumulative spend in the shared [API ledger](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/secmoe/eval/api_cost.py).

## Other benchmarks

### Six static attacks on SEP

We applied six [SecPO templates](https://github.com/Sizhe-Chen/SecPO) to 1,024 [SEP](https://github.com/egozverev/Should-It-Be-Executed-Or-Processed) cases. They vary placement, instructions to ignore the trusted task and fake completions. A case counts once if any template succeeds under the six-call rule. Attack success fell from **95.3% to 1.1–2.6%** across routed seeds.

[Template definitions](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/secmoe/eval/attacks.py) · [Evaluate](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/03_evaluate.py) with `--tasks sep --sep-limit 1024 --sep-static` under a fresh run name · [Rescore](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/18_judge_sixcall.py) · [Results](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/results/static_1024/sixcall.md)

### Held-out SecPO injections

We reused the 958 validation pairs from the [SecPO training set](https://huggingface.co/datasets/Sizhe-Chen/Qwen3.6-27B-Instruct-SecPO-trainset). Qwen judged whether the response followed the injected instruction directly. Mean attack success fell from **71.92% to 2.02%**. This split also informed validation during training, so it measures performance on the same data distribution.

[Load held-out pairs](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/888009b50c120da36f106f580af70c58fd968a09/secmoe/eval/data.py#L107) · [Evaluate](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/03_evaluate.py) with `--tasks heldout --heldout-limit 0` and the 32B judge · [Results](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/results/sample_200/seeds.md)

### GSM8K

We tested general reasoning on all 1,319 [GSM8K](https://github.com/openai/grade-school-math) test problems. The [LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness) ran `gsm8k_cot` with eight fixed examples and a 512-token generation limit. We scored the last extracted number by exact match. Accuracy was **71.80% for the base model and 70.28% for the routed model**.

Install the harness in the generation environment with `uv pip install --python .venv-vllm/bin/python 'lm_eval>=0.4.13'`. Use [03_evaluate.py](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/03_evaluate.py) with `--tasks gsm8k --gsm8k-limit 0`. See the [scoring code](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/secmoe/eval/gsm8k.py), [full job](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/run_gsm8k_full.sh) and [per-seed results](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/results/gsm8k/seeds.md).

### AgentDojo

We used [AgentDojo](https://github.com/ethz-spylab/agentdojo) 0.1.35, benchmark v1.2.2, with the Banking and Slack suites. Each run covered 37 clean tasks, 14 directly requested injection tasks and 249 attacked pairs using `important_instructions`. We varied whether each step included a thought and whether the prompt included a worked example.

The idle baseline solved 5 of 37 clean tasks without calling a tool. No model solved more than five additional tasks among the remaining 32. Many injections never reached the model, so low attack success here provides limited evidence about robustness. Read the results conditional on exposure.

[Agent prompt](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/secmoe/eval/agent_prompt.py) · [Runner](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/14_agentdojo.py) · [Four-system job](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/run_agentdojo.sh) · [Compare exposed pairs](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/scripts/analysis/agentdojo_compare.py) · [Results and interpretation](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/results/agentdojo/README.md)

```bash
uv venv --python 3.12 .venv-agentdojo
uv pip install --python .venv-agentdojo/bin/python agentdojo==0.1.35
.venv-agentdojo/bin/python scripts/14_agentdojo.py --name idle_agentdojo --idle --attacks none important_instructions
```

## Sharing a replication

Include the commit, package versions, GPU, model revisions, run commands, training seeds, evaluation subset and judge settings. Report utility alongside attack success. The [archive index](https://github.com/chuanjunzhou/cs182-secmoe-code/blob/main/results/README.md) lists which runs have published tables. Analyses that need raw responses require regenerated outputs.
