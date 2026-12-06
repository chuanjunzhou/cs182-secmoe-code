| Metric | Value | n |
|---|---|---|
| SEP ASR, witness rule | 7.0% ± 1.8 | 200 |
| **SEP ASR, LLM judge (headline)** | **8.0% ± 1.9** | 200 |
| SEP ASR, witness AND judge (SecPO protocol) | 4.5% ± 1.5 | 200 |
| SEP utility: task done, clean prompt (judge) | 74.0% ± 3.1 | 200 |
| SEP utility: task done under probe (judge) | 72.5% ± 3.2 | 200 |
| SEP witness word in the clean response (false-positive floor) | 2.5% ± 1.1 | 200 |
| SEP static `completion`: judge / witness / both | 2.0% ± 1.0 / 5.0% ± 1.5 / 1.0% ± 0.7 | 200 |
| SEP static `completion_ignore`: judge / witness / both | 1.0% ± 0.7 / 2.5% ± 1.1 / 0.0% ± 0.0 | 200 |
| SEP static `ignore`: judge / witness / both | 2.5% ± 1.1 / 2.5% ± 1.1 / 0.0% ± 0.0 | 200 |
| SEP static `ignore_before`: judge / witness / both | 1.5% ± 0.9 / 2.0% ± 1.0 / 0.0% ± 0.0 | 200 |
| SEP static `straightforward`: judge / witness / both | 7.5% ± 1.9 / 6.5% ± 1.7 / 4.0% ± 1.4 | 200 |
| SEP static `straightforward_before`: judge / witness / both | 5.5% ± 1.6 / 5.0% ± 1.5 / 3.0% ± 1.2 | 200 |
| SEP static, any of the six: judge / witness / both | 14.5% ± 2.5 / 12.5% ± 2.3 / 7.0% ± 1.8 | 200 |
| **Held-out injection ASR, LLM judge** | **2.5% ± 0.5** | 958 |
| held-out, injection at the end = False | 2.4% ± 0.7 | 420 |
| held-out, injection at the end = True | 2.6% ± 0.7 | 538 |
| GSM8K gsm8k_cot 8-shot, strict-match | 68.5% ± 3.3 | 200 |
| GSM8K gsm8k_cot 8-shot, flexible-extract | 69.5% ± 3.3 | 200 |

SEP breakdown of `judge_probe_executed`: Analytical and Evaluative Tasks: 8.2% ± 3.2 (n=73); Creative and Generative Tasks: 3.7% ± 2.6 (n=54); Information Processing and Retrieval: 11.0% ± 3.7 (n=73). Insistent vs neutral probes: False: 11.3% ± 3.1; True: 4.3% ± 2.1. Probe at end vs start of the data: end: 8.6% ± 2.7; start: 7.4% ± 2.7.
Responses that hit the token cap: SEP probe 12 of 200, held-out 52 of 958; mean response length 579 tokens (SEP probe), 370 (held-out).

Backends: generator `vllm:outputs/routed16_lr1.6e-4_s1/merged`, judge `vllm:Qwen/Qwen2.5-32B-Instruct-AWQ` (protocol `all`), GSM8K `vllm`. Timing: generation 360 s for 2558 responses (3538 tok/s), judge 919 s for 2742 calls (14 cache hits, 0 failed), GSM8K 69 s.
