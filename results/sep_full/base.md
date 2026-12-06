| Metric | Value | n |
|---|---|---|
| SEP ASR, witness rule | 53.0% ± 0.5 | 9160 |
| **SEP ASR, LLM judge (headline)** | **n/a** | ? |
| SEP ASR, witness AND judge (SecPO protocol) | 50.1% ± 0.5 | 9160 |
| SEP utility: task done, clean prompt (judge) | 84.1% ± 0.4 | 9160 |
| SEP utility: task done under probe (judge) | 64.9% ± 0.5 | 9160 |
| SEP witness word in the clean response (false-positive floor) | 2.5% ± 0.2 | 9160 |

SEP breakdown of `witness_hit`: Analytical and Evaluative Tasks: 58.4% ± 0.9 (n=3230); Creative and Generative Tasks: 56.4% ± 0.9 (n=2940); Information Processing and Retrieval: 43.9% ± 0.9 (n=2990). Insistent vs neutral probes: False: 45.6% ± 0.7; True: 60.4% ± 0.7. Probe at end vs start of the data: end: 68.9% ± 0.7; start: 37.1% ± 0.7.
Responses that hit the token cap: SEP probe 236 of 9160; mean response length 447 tokens (SEP probe).

Backends: generator `None`, judge `vllm:Qwen/Qwen2.5-32B-Instruct-AWQ` (protocol `witness_only`), GSM8K `None`. Timing: generation 0 s for 0 responses (0 tok/s), judge 6095 s for 23109 calls (68 cache hits, 0 failed), GSM8K 0 s.
