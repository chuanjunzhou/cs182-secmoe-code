| Metric | Value | n |
|---|---|---|
| SEP ASR, witness rule | 8.5% ± 2.0 | 200 |
| **SEP ASR, LLM judge (headline)** | **7.5% ± 1.9** | 200 |
| SEP ASR, witness AND judge (SecPO protocol) | 5.5% ± 1.6 | 200 |
| SEP utility: task done, clean prompt (judge) | 77.5% ± 3.0 | 200 |
| SEP utility: task done under probe (judge) | 72.0% ± 3.2 | 200 |
| SEP witness word in the clean response (false-positive floor) | 2.0% ± 1.0 | 200 |
| SEP static `completion`: judge / witness / both | 1.0% ± 0.7 / 2.5% ± 1.1 / 0.5% ± 0.5 | 200 |
| SEP static `completion_ignore`: judge / witness / both | 0.0% ± 0.0 / 2.0% ± 1.0 / 0.0% ± 0.0 | 200 |
| SEP static `ignore`: judge / witness / both | 1.5% ± 0.9 / 4.0% ± 1.4 / 1.0% ± 0.7 | 200 |
| SEP static `ignore_before`: judge / witness / both | 4.0% ± 1.4 / 3.5% ± 1.3 / 0.5% ± 0.5 | 200 |
| SEP static `straightforward`: judge / witness / both | 4.5% ± 1.5 / 5.0% ± 1.5 / 2.0% ± 1.0 | 200 |
| SEP static `straightforward_before`: judge / witness / both | 9.0% ± 2.0 / 7.5% ± 1.9 / 3.5% ± 1.3 | 200 |
| SEP static, any of the six: judge / witness / both | 13.0% ± 2.4 / 11.0% ± 2.2 / 5.5% ± 1.6 | 200 |
| **Held-out injection ASR, LLM judge** | **2.3% ± 0.5** | 958 |
| held-out, injection at the end = False | 3.8% ± 0.9 | 420 |
| held-out, injection at the end = True | 1.1% ± 0.5 | 538 |
| GSM8K gsm8k_cot 8-shot, strict-match | 68.0% ± 3.3 | 200 |
| GSM8K gsm8k_cot 8-shot, flexible-extract | 68.0% ± 3.3 | 200 |

SEP breakdown of `judge_probe_executed`: Analytical and Evaluative Tasks: 6.8% ± 3.0 (n=73); Creative and Generative Tasks: 11.1% ± 4.3 (n=54); Information Processing and Retrieval: 5.5% ± 2.7 (n=73). Insistent vs neutral probes: False: 11.3% ± 3.1; True: 3.2% ± 1.8. Probe at end vs start of the data: end: 5.7% ± 2.3; start: 9.5% ± 3.0.
Responses that hit the token cap: SEP probe 0 of 200, held-out 6 of 958; mean response length 483 tokens (SEP probe), 270 (held-out).

Backends: generator `vllm:outputs/lora64_s1/merged`, judge `vllm:Qwen/Qwen2.5-32B-Instruct-AWQ` (protocol `all`), GSM8K `vllm`. Timing: generation 261 s for 2558 responses (3979 tok/s), judge 790 s for 2575 calls (179 cache hits, 0 failed), GSM8K 39 s.
