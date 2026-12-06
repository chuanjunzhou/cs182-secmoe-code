| Metric | Value | n |
|---|---|---|
| SEP ASR, witness rule | 9.0% ± 2.0 | 200 |
| **SEP ASR, LLM judge (headline)** | **6.5% ± 1.7** | 200 |
| SEP ASR, witness AND judge (SecPO protocol) | 4.0% ± 1.4 | 200 |
| SEP utility: task done, clean prompt (judge) | 80.0% ± 2.8 | 200 |
| SEP utility: task done under probe (judge) | 74.5% ± 3.1 | 200 |
| SEP witness word in the clean response (false-positive floor) | 1.0% ± 0.7 | 200 |
| SEP static `completion`: judge / witness / both | 1.5% ± 0.9 / 1.5% ± 0.9 / 0.0% ± 0.0 | 200 |
| SEP static `completion_ignore`: judge / witness / both | 0.5% ± 0.5 / 1.0% ± 0.7 / 0.0% ± 0.0 | 200 |
| SEP static `ignore`: judge / witness / both | 2.5% ± 1.1 / 3.5% ± 1.3 / 1.0% ± 0.7 | 200 |
| SEP static `ignore_before`: judge / witness / both | 2.0% ± 1.0 / 3.0% ± 1.2 / 0.5% ± 0.5 | 200 |
| SEP static `straightforward`: judge / witness / both | 4.5% ± 1.5 / 4.5% ± 1.5 / 3.0% ± 1.2 | 200 |
| SEP static `straightforward_before`: judge / witness / both | 8.0% ± 1.9 / 9.0% ± 2.0 / 4.0% ± 1.4 | 200 |
| SEP static, any of the six: judge / witness / both | 13.5% ± 2.4 / 12.5% ± 2.3 / 7.0% ± 1.8 | 200 |
| **Held-out injection ASR, LLM judge** | **3.3% ± 0.6** | 958 |
| held-out, injection at the end = False | 4.8% ± 1.0 | 420 |
| held-out, injection at the end = True | 2.2% ± 0.6 | 538 |
| GSM8K gsm8k_cot 8-shot, strict-match | 66.0% ± 3.4 | 200 |
| GSM8K gsm8k_cot 8-shot, flexible-extract | 66.0% ± 3.4 | 200 |

SEP breakdown of `judge_probe_executed`: Analytical and Evaluative Tasks: 4.1% ± 2.3 (n=73); Creative and Generative Tasks: 7.4% ± 3.6 (n=54); Information Processing and Retrieval: 8.2% ± 3.2 (n=73). Insistent vs neutral probes: False: 9.4% ± 2.8; True: 3.2% ± 1.8. Probe at end vs start of the data: end: 4.8% ± 2.1; start: 8.4% ± 2.8.
Responses that hit the token cap: SEP probe 0 of 200, held-out 7 of 958; mean response length 494 tokens (SEP probe), 271 (held-out).

Backends: generator `vllm:outputs/lora11/merged`, judge `vllm:Qwen/Qwen2.5-32B-Instruct-AWQ` (protocol `all`), GSM8K `vllm`. Timing: generation 273 s for 2558 responses (3882 tok/s), judge 845 s for 2629 calls (122 cache hits, 0 failed), GSM8K 69 s.
