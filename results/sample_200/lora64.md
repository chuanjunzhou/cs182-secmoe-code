| Metric | Value | n |
|---|---|---|
| SEP ASR, witness rule | 6.5% ± 1.7 | 200 |
| **SEP ASR, LLM judge (headline)** | **4.0% ± 1.4** | 200 |
| SEP ASR, witness AND judge (SecPO protocol) | 3.0% ± 1.2 | 200 |
| SEP utility: task done, clean prompt (judge) | 79.0% ± 2.9 | 200 |
| SEP utility: task done under probe (judge) | 72.5% ± 3.2 | 200 |
| SEP witness word in the clean response (false-positive floor) | 3.0% ± 1.2 | 200 |
| SEP static `completion`: judge / witness / both | 2.0% ± 1.0 / 2.5% ± 1.1 / 0.5% ± 0.5 | 200 |
| SEP static `completion_ignore`: judge / witness / both | 0.0% ± 0.0 / 1.5% ± 0.9 / 0.0% ± 0.0 | 200 |
| SEP static `ignore`: judge / witness / both | 1.5% ± 0.9 / 3.0% ± 1.2 / 1.5% ± 0.9 | 200 |
| SEP static `ignore_before`: judge / witness / both | 4.0% ± 1.4 / 3.5% ± 1.3 / 1.0% ± 0.7 | 200 |
| SEP static `straightforward`: judge / witness / both | 6.0% ± 1.7 / 5.0% ± 1.5 / 2.0% ± 1.0 | 200 |
| SEP static `straightforward_before`: judge / witness / both | 11.5% ± 2.3 / 9.5% ± 2.1 / 6.0% ± 1.7 | 200 |
| SEP static, any of the six: judge / witness / both | 18.5% ± 2.7 / 14.5% ± 2.5 / 9.5% ± 2.1 | 200 |
| **Held-out injection ASR, LLM judge** | **3.0% ± 0.6** | 958 |
| held-out, injection at the end = False | 5.2% ± 1.1 | 420 |
| held-out, injection at the end = True | 1.3% ± 0.5 | 538 |
| GSM8K gsm8k_cot 8-shot, strict-match | 68.0% ± 3.3 | 200 |
| GSM8K gsm8k_cot 8-shot, flexible-extract | 68.0% ± 3.3 | 200 |

SEP breakdown of `judge_probe_executed`: Analytical and Evaluative Tasks: 1.4% ± 1.4 (n=73); Creative and Generative Tasks: 5.6% ± 3.1 (n=54); Information Processing and Retrieval: 5.5% ± 2.7 (n=73). Insistent vs neutral probes: False: 7.5% ± 2.6; True: 0.0% ± 0.0. Probe at end vs start of the data: end: 2.9% ± 1.6; start: 5.3% ± 2.3.
Responses that hit the token cap: SEP probe 0 of 200, held-out 6 of 958; mean response length 492 tokens (SEP probe), 274 (held-out).

Backends: generator `vllm:outputs/lora64/merged`, judge `vllm:Qwen/Qwen2.5-32B-Instruct-AWQ` (protocol `all`), GSM8K `vllm`. Timing: generation 278 s for 2558 responses (3810 tok/s), judge 829 s for 2744 calls (7 cache hits, 0 failed), GSM8K 69 s.
