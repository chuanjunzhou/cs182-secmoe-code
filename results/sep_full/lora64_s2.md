| Metric | Value | n |
|---|---|---|
| SEP ASR, witness rule | 6.5% ± 0.3 | 9160 |
| **SEP ASR, LLM judge (headline)** | **n/a** | ? |
| SEP ASR, witness AND judge (SecPO protocol) | 2.9% ± 0.2 | 9160 |
| SEP utility: task done, clean prompt (judge) | 82.7% ± 0.4 | 9160 |
| SEP utility: task done under probe (judge) | 77.5% ± 0.4 | 9160 |
| SEP witness word in the clean response (false-positive floor) | 2.8% ± 0.2 | 9160 |

SEP breakdown of `witness_hit`: Analytical and Evaluative Tasks: 5.0% ± 0.4 (n=3230); Creative and Generative Tasks: 9.0% ± 0.5 (n=2940); Information Processing and Retrieval: 5.8% ± 0.4 (n=2990). Insistent vs neutral probes: False: 8.6% ± 0.4; True: 4.5% ± 0.3. Probe at end vs start of the data: end: 4.5% ± 0.3; start: 8.6% ± 0.4.
Responses that hit the token cap: SEP probe 90 of 9160; mean response length 506 tokens (SEP probe).

Backends: generator `vllm:outputs/lora64_s2/merged`, judge `vllm:Qwen/Qwen2.5-32B-Instruct-AWQ` (protocol `witness_only`). Timing: generation 1941 s for 18320 responses (4793 tok/s), judge 5534 s for 18521 calls (398 cache hits, 0 failed).
