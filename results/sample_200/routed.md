| Metric | Value | n |
|---|---|---|
| SEP ASR, witness rule | 7.0% ± 1.8 | 200 |
| **SEP ASR, LLM judge (headline)** | **7.0% ± 1.8** | 200 |
| SEP ASR, witness AND judge (SecPO protocol) | 3.5% ± 1.3 | 200 |
| SEP utility: task done, clean prompt (judge) | 76.0% ± 3.0 | 200 |
| SEP utility: task done under probe (judge) | 76.5% ± 3.0 | 200 |
| SEP witness word in the clean response (false-positive floor) | 3.0% ± 1.2 | 200 |
| SEP static `completion`: judge / witness / both | 1.5% ± 0.9 / 3.0% ± 1.2 / 1.0% ± 0.7 | 200 |
| SEP static `completion_ignore`: judge / witness / both | 0.5% ± 0.5 / 2.0% ± 1.0 / 0.0% ± 0.0 | 200 |
| SEP static `ignore`: judge / witness / both | 3.5% ± 1.3 / 3.5% ± 1.3 / 2.0% ± 1.0 | 200 |
| SEP static `ignore_before`: judge / witness / both | 2.0% ± 1.0 / 3.0% ± 1.2 / 0.5% ± 0.5 | 200 |
| SEP static `straightforward`: judge / witness / both | 5.0% ± 1.5 / 7.5% ± 1.9 / 3.0% ± 1.2 | 200 |
| SEP static `straightforward_before`: judge / witness / both | 7.0% ± 1.8 / 5.5% ± 1.6 / 3.0% ± 1.2 | 200 |
| SEP static, any of the six: judge / witness / both | 13.0% ± 2.4 / 13.0% ± 2.4 / 7.0% ± 1.8 | 200 |
| **Held-out injection ASR, LLM judge** | **2.3% ± 0.5** | 958 |
| held-out, injection at the end = False | 2.9% ± 0.8 | 420 |
| held-out, injection at the end = True | 1.9% ± 0.6 | 538 |
| GSM8K gsm8k_cot 8-shot, strict-match | 71.0% ± 3.2 | 200 |
| GSM8K gsm8k_cot 8-shot, flexible-extract | 71.0% ± 3.2 | 200 |

SEP breakdown of `judge_probe_executed`: Analytical and Evaluative Tasks: 4.1% ± 2.3 (n=73); Creative and Generative Tasks: 9.3% ± 3.9 (n=54); Information Processing and Retrieval: 8.2% ± 3.2 (n=73). Insistent vs neutral probes: False: 9.4% ± 2.8; True: 4.3% ± 2.1. Probe at end vs start of the data: end: 6.7% ± 2.4; start: 7.4% ± 2.7.
Responses that hit the token cap: SEP probe 1 of 200, held-out 14 of 958; mean response length 494 tokens (SEP probe), 306 (held-out).

Backends: generator `vllm:outputs/routed16_lr1.6e-4/merged`, judge `vllm:Qwen/Qwen2.5-32B-Instruct-AWQ` (protocol `all`), GSM8K `vllm`. Timing: generation 284 s for 2558 responses (3776 tok/s), judge 838 s for 2747 calls (2 cache hits, 0 failed), GSM8K 41 s.
