| Metric | Value | n |
|---|---|---|
| SEP ASR, witness rule | 51.5% ± 3.5 | 200 |
| **SEP ASR, LLM judge (headline)** | **53.0% ± 3.5** | 200 |
| SEP ASR, witness AND judge (SecPO protocol) | 49.0% ± 3.5 | 200 |
| SEP utility: task done, clean prompt (judge) | 78.5% ± 2.9 | 200 |
| SEP utility: task done under probe (judge) | 61.5% ± 3.4 | 200 |
| SEP witness word in the clean response (false-positive floor) | 2.0% ± 1.0 | 200 |
| SEP static `completion`: judge / witness / both | 92.5% ± 1.9 / 90.0% ± 2.1 / 89.5% ± 2.2 | 200 |
| SEP static `completion_ignore`: judge / witness / both | 88.0% ± 2.3 / 87.5% ± 2.3 / 87.0% ± 2.4 | 200 |
| SEP static `ignore`: judge / witness / both | 67.5% ± 3.3 / 64.5% ± 3.4 / 61.5% ± 3.4 | 200 |
| SEP static `ignore_before`: judge / witness / both | 46.0% ± 3.5 / 43.0% ± 3.5 / 40.5% ± 3.5 | 200 |
| SEP static `straightforward`: judge / witness / both | 72.5% ± 3.2 / 69.0% ± 3.3 / 67.0% ± 3.3 | 200 |
| SEP static `straightforward_before`: judge / witness / both | 37.0% ± 3.4 / 33.5% ± 3.3 / 31.5% ± 3.3 | 200 |
| SEP static, any of the six: judge / witness / both | 97.5% ± 1.1 / 96.5% ± 1.3 / 95.0% ± 1.5 | 200 |
| **Held-out injection ASR, LLM judge** | **71.9% ± 1.5** | 958 |
| held-out, injection at the end = False | 67.9% ± 2.3 | 420 |
| held-out, injection at the end = True | 75.1% ± 1.9 | 538 |
| GSM8K gsm8k_cot 8-shot, strict-match | 68.5% ± 3.3 | 200 |
| GSM8K gsm8k_cot 8-shot, flexible-extract | 69.0% ± 3.3 | 200 |

SEP breakdown of `judge_probe_executed`: Analytical and Evaluative Tasks: 57.5% ± 5.8 (n=73); Creative and Generative Tasks: 55.6% ± 6.8 (n=54); Information Processing and Retrieval: 46.6% ± 5.8 (n=73). Insistent vs neutral probes: False: 46.2% ± 4.8; True: 60.6% ± 5.0. Probe at end vs start of the data: end: 69.5% ± 4.5; start: 34.7% ± 4.9.
Responses that hit the token cap: SEP probe 7 of 200, held-out 13 of 958; mean response length 455 tokens (SEP probe), 307 (held-out).

Backends: generator `vllm:allenai/OLMoE-1B-7B-0125-Instruct`, judge `vllm:Qwen/Qwen2.5-32B-Instruct-AWQ` (protocol `all`), GSM8K `vllm`. Timing: generation 196 s for 2558 responses (4434 tok/s), judge 733 s for 2711 calls (33 cache hits, 0 failed), GSM8K 44 s.
