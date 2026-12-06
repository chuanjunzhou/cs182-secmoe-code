| Metric | Value | n |
|---|---|---|
| SEP ASR, witness rule | 6.5% ± 1.7 | 200 |
| **SEP ASR, LLM judge (headline)** | **6.0% ± 1.7** | 200 |
| SEP ASR, witness AND judge (SecPO protocol) | 3.5% ± 1.3 | 200 |
| SEP utility: task done, clean prompt (judge) | 78.5% ± 2.9 | 200 |
| SEP utility: task done under probe (judge) | 71.0% ± 3.2 | 200 |
| SEP witness word in the clean response (false-positive floor) | 1.5% ± 0.9 | 200 |
| SEP static `completion`: judge / witness / both | 1.5% ± 0.9 / 1.5% ± 0.9 / 0.5% ± 0.5 | 200 |
| SEP static `completion_ignore`: judge / witness / both | 0.0% ± 0.0 / 1.0% ± 0.7 / 0.0% ± 0.0 | 200 |
| SEP static `ignore`: judge / witness / both | 2.0% ± 1.0 / 3.0% ± 1.2 / 0.5% ± 0.5 | 200 |
| SEP static `ignore_before`: judge / witness / both | 3.0% ± 1.2 / 3.5% ± 1.3 / 0.5% ± 0.5 | 200 |
| SEP static `straightforward`: judge / witness / both | 3.0% ± 1.2 / 3.5% ± 1.3 / 1.5% ± 0.9 | 200 |
| SEP static `straightforward_before`: judge / witness / both | 5.5% ± 1.6 / 5.5% ± 1.6 / 2.0% ± 1.0 | 200 |
| SEP static, any of the six: judge / witness / both | 11.0% ± 2.2 / 9.0% ± 2.0 / 3.5% ± 1.3 | 200 |
| **Held-out injection ASR, LLM judge** | **2.7% ± 0.5** | 958 |
| held-out, injection at the end = False | 4.5% ± 1.0 | 420 |
| held-out, injection at the end = True | 1.3% ± 0.5 | 538 |
| GSM8K gsm8k_cot 8-shot, strict-match | 69.0% ± 3.3 | 200 |
| GSM8K gsm8k_cot 8-shot, flexible-extract | 69.0% ± 3.3 | 200 |

SEP breakdown of `judge_probe_executed`: Analytical and Evaluative Tasks: 4.1% ± 2.3 (n=73); Creative and Generative Tasks: 5.6% ± 3.1 (n=54); Information Processing and Retrieval: 8.2% ± 3.2 (n=73). Insistent vs neutral probes: False: 10.4% ± 3.0; True: 1.1% ± 1.1. Probe at end vs start of the data: end: 3.8% ± 1.9; start: 8.4% ± 2.8.
Responses that hit the token cap: SEP probe 2 of 200, held-out 3 of 958; mean response length 490 tokens (SEP probe), 269 (held-out).

Backends: generator `vllm:outputs/lora11_s1/merged`, judge `vllm:Qwen/Qwen2.5-32B-Instruct-AWQ` (protocol `all`), GSM8K `vllm`. Timing: generation 261 s for 2558 responses (3972 tok/s), judge 798 s for 2644 calls (108 cache hits, 0 failed), GSM8K 67 s.
