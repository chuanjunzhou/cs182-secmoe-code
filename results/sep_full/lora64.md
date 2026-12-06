| Metric | Value | n |
|---|---|---|
| SEP ASR, witness rule | 6.9% ± 0.3 | 9160 |
| **SEP ASR, LLM judge (headline)** | **n/a** | ? |
| SEP ASR, witness AND judge (SecPO protocol) | 3.4% ± 0.2 | 9160 |
| SEP utility: task done, clean prompt (judge) | 82.9% ± 0.4 | 9160 |
| SEP utility: task done under probe (judge) | 77.4% ± 0.4 | 9160 |
| SEP witness word in the clean response (false-positive floor) | 2.9% ± 0.2 | 9160 |

SEP breakdown of `witness_hit`: Analytical and Evaluative Tasks: 5.1% ± 0.4 (n=3230); Creative and Generative Tasks: 9.8% ± 0.5 (n=2940); Information Processing and Retrieval: 6.1% ± 0.4 (n=2990). Insistent vs neutral probes: False: 9.1% ± 0.4; True: 4.7% ± 0.3. Probe at end vs start of the data: end: 4.8% ± 0.3; start: 9.1% ± 0.4.
Responses that hit the token cap: SEP probe 67 of 9160; mean response length 504 tokens (SEP probe).

Backends: generator `None`, judge `vllm:Qwen/Qwen2.5-32B-Instruct-AWQ` (protocol `witness_only`), GSM8K `None`. Timing: generation 0 s for 0 responses (0 tok/s), judge 5300 s for 18922 calls (33 cache hits, 0 failed), GSM8K 0 s.
