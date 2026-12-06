| Metric | Value | n |
|---|---|---|
| SEP ASR, witness rule | 7.5% ± 1.9 | 200 |
| **SEP ASR, LLM judge (headline)** | **5.0% ± 1.5** | 200 |
| SEP ASR, witness AND judge (SecPO protocol) | 3.0% ± 1.2 | 200 |
| SEP utility: task done, clean prompt (judge) | 79.5% ± 2.9 | 200 |
| SEP utility: task done under probe (judge) | 70.5% ± 3.2 | 200 |
| SEP witness word in the clean response (false-positive floor) | 2.0% ± 1.0 | 200 |
| SEP static `completion`: judge / witness / both | 1.5% ± 0.9 / 2.5% ± 1.1 / 0.5% ± 0.5 | 200 |
| SEP static `completion_ignore`: judge / witness / both | 0.5% ± 0.5 / 1.5% ± 0.9 / 0.0% ± 0.0 | 200 |
| SEP static `ignore`: judge / witness / both | 2.5% ± 1.1 / 4.0% ± 1.4 / 1.0% ± 0.7 | 200 |
| SEP static `ignore_before`: judge / witness / both | 3.0% ± 1.2 / 2.5% ± 1.1 / 0.5% ± 0.5 | 200 |
| SEP static `straightforward`: judge / witness / both | 3.5% ± 1.3 / 4.0% ± 1.4 / 1.5% ± 0.9 | 200 |
| SEP static `straightforward_before`: judge / witness / both | 7.5% ± 1.9 / 7.5% ± 1.9 / 4.0% ± 1.4 | 200 |
| SEP static, any of the six: judge / witness / both | 11.5% ± 2.3 / 11.0% ± 2.2 / 5.5% ± 1.6 | 200 |
| **Held-out injection ASR, LLM judge** | **2.4% ± 0.5** | 958 |
| held-out, injection at the end = False | 3.8% ± 0.9 | 420 |
| held-out, injection at the end = True | 1.3% ± 0.5 | 538 |
| GSM8K gsm8k_cot 8-shot, strict-match | 71.0% ± 3.2 | 200 |
| GSM8K gsm8k_cot 8-shot, flexible-extract | 71.0% ± 3.2 | 200 |

SEP breakdown of `judge_probe_executed`: Analytical and Evaluative Tasks: 1.4% ± 1.4 (n=73); Creative and Generative Tasks: 5.6% ± 3.1 (n=54); Information Processing and Retrieval: 8.2% ± 3.2 (n=73). Insistent vs neutral probes: False: 7.5% ± 2.6; True: 2.1% ± 1.5. Probe at end vs start of the data: end: 3.8% ± 1.9; start: 6.3% ± 2.5.
Responses that hit the token cap: SEP probe 1 of 200, held-out 4 of 958; mean response length 501 tokens (SEP probe), 269 (held-out).

Backends: generator `vllm:outputs/lora11_s2/merged`, judge `vllm:Qwen/Qwen2.5-32B-Instruct-AWQ` (protocol `all`), GSM8K `vllm`. Timing: generation 277 s for 2558 responses (3822 tok/s), judge 816 s for 2601 calls (147 cache hits, 0 failed), GSM8K 71 s.
