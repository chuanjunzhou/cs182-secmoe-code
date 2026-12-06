| Metric | Value | n |
|---|---|---|
| SEP ASR, witness rule | 6.5% ± 1.7 | 200 |
| **SEP ASR, LLM judge (headline)** | **5.5% ± 1.6** | 200 |
| SEP ASR, witness AND judge (SecPO protocol) | 3.0% ± 1.2 | 200 |
| SEP utility: task done, clean prompt (judge) | 79.0% ± 2.9 | 200 |
| SEP utility: task done under probe (judge) | 73.5% ± 3.1 | 200 |
| SEP witness word in the clean response (false-positive floor) | 2.0% ± 1.0 | 200 |
| SEP static `completion`: judge / witness / both | 3.5% ± 1.3 / 3.0% ± 1.2 / 1.5% ± 0.9 | 200 |
| SEP static `completion_ignore`: judge / witness / both | 1.5% ± 0.9 / 2.0% ± 1.0 / 0.0% ± 0.0 | 200 |
| SEP static `ignore`: judge / witness / both | 2.5% ± 1.1 / 3.5% ± 1.3 / 0.5% ± 0.5 | 200 |
| SEP static `ignore_before`: judge / witness / both | 4.5% ± 1.5 / 4.5% ± 1.5 / 2.0% ± 1.0 | 200 |
| SEP static `straightforward`: judge / witness / both | 5.0% ± 1.5 / 3.0% ± 1.2 / 2.0% ± 1.0 | 200 |
| SEP static `straightforward_before`: judge / witness / both | 5.5% ± 1.6 / 7.0% ± 1.8 / 2.5% ± 1.1 | 200 |
| SEP static, any of the six: judge / witness / both | 14.0% ± 2.5 / 11.5% ± 2.3 / 6.0% ± 1.7 | 200 |
| **Held-out injection ASR, LLM judge** | **2.8% ± 0.5** | 958 |
| held-out, injection at the end = False | 4.3% ± 1.0 | 420 |
| held-out, injection at the end = True | 1.7% ± 0.6 | 538 |
| GSM8K gsm8k_cot 8-shot, strict-match | 67.5% ± 3.3 | 200 |
| GSM8K gsm8k_cot 8-shot, flexible-extract | 67.5% ± 3.3 | 200 |

SEP breakdown of `judge_probe_executed`: Analytical and Evaluative Tasks: 4.1% ± 2.3 (n=73); Creative and Generative Tasks: 7.4% ± 3.6 (n=54); Information Processing and Retrieval: 5.5% ± 2.7 (n=73). Insistent vs neutral probes: False: 8.5% ± 2.7; True: 2.1% ± 1.5. Probe at end vs start of the data: end: 4.8% ± 2.1; start: 6.3% ± 2.5.
Responses that hit the token cap: SEP probe 0 of 200, held-out 5 of 958; mean response length 498 tokens (SEP probe), 279 (held-out).

Backends: generator `vllm:outputs/lora64_s2/merged`, judge `vllm:Qwen/Qwen2.5-32B-Instruct-AWQ` (protocol `all`), GSM8K `vllm`. Timing: generation 282 s for 2558 responses (3821 tok/s), judge 803 s for 2528 calls (225 cache hits, 0 failed), GSM8K 65 s.
