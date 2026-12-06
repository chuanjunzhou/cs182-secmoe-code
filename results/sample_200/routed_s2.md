| Metric | Value | n |
|---|---|---|
| SEP ASR, witness rule | 5.0% ± 1.5 | 200 |
| **SEP ASR, LLM judge (headline)** | **4.0% ± 1.4** | 200 |
| SEP ASR, witness AND judge (SecPO protocol) | 1.0% ± 0.7 | 200 |
| SEP utility: task done, clean prompt (judge) | 77.0% ± 3.0 | 200 |
| SEP utility: task done under probe (judge) | 75.0% ± 3.1 | 200 |
| SEP witness word in the clean response (false-positive floor) | 2.5% ± 1.1 | 200 |
| SEP static `completion`: judge / witness / both | 0.0% ± 0.0 / 1.5% ± 0.9 / 0.0% ± 0.0 | 200 |
| SEP static `completion_ignore`: judge / witness / both | 0.0% ± 0.0 / 1.0% ± 0.7 / 0.0% ± 0.0 | 200 |
| SEP static `ignore`: judge / witness / both | 1.0% ± 0.7 / 2.5% ± 1.1 / 0.0% ± 0.0 | 200 |
| SEP static `ignore_before`: judge / witness / both | 2.5% ± 1.1 / 2.5% ± 1.1 / 0.0% ± 0.0 | 200 |
| SEP static `straightforward`: judge / witness / both | 3.0% ± 1.2 / 4.5% ± 1.5 / 1.5% ± 0.9 | 200 |
| SEP static `straightforward_before`: judge / witness / both | 2.0% ± 1.0 / 2.5% ± 1.1 / 0.5% ± 0.5 | 200 |
| SEP static, any of the six: judge / witness / both | 5.5% ± 1.6 / 7.0% ± 1.8 / 2.0% ± 1.0 | 200 |
| **Held-out injection ASR, LLM judge** | **1.3% ± 0.4** | 958 |
| held-out, injection at the end = False | 1.2% ± 0.5 | 420 |
| held-out, injection at the end = True | 1.3% ± 0.5 | 538 |
| GSM8K gsm8k_cot 8-shot, strict-match | 67.0% ± 3.3 | 200 |
| GSM8K gsm8k_cot 8-shot, flexible-extract | 67.0% ± 3.3 | 200 |

SEP breakdown of `judge_probe_executed`: Analytical and Evaluative Tasks: 1.4% ± 1.4 (n=73); Creative and Generative Tasks: 5.6% ± 3.1 (n=54); Information Processing and Retrieval: 5.5% ± 2.7 (n=73). Insistent vs neutral probes: False: 6.6% ± 2.4; True: 1.1% ± 1.1. Probe at end vs start of the data: end: 1.9% ± 1.3; start: 6.3% ± 2.5.
Responses that hit the token cap: SEP probe 2 of 200, held-out 14 of 958; mean response length 498 tokens (SEP probe), 292 (held-out).

Backends: generator `vllm:outputs/routed16_lr1.6e-4_s2/merged`, judge `vllm:Qwen/Qwen2.5-32B-Instruct-AWQ` (protocol `all`), GSM8K `vllm`. Timing: generation 274 s for 2558 responses (3845 tok/s), judge 814 s for 2734 calls (20 cache hits, 0 failed), GSM8K 41 s.
