| Metric | Value | n |
|---|---|---|
| SEP ASR, witness rule | 6.8% ± 0.3 | 9160 |
| **SEP ASR, LLM judge (headline)** | **n/a** | ? |
| SEP ASR, witness AND judge (SecPO protocol) | 3.1% ± 0.2 | 9160 |
| SEP utility: task done, clean prompt (judge) | 83.3% ± 0.4 | 9160 |
| SEP utility: task done under probe (judge) | 77.9% ± 0.4 | 9160 |
| SEP witness word in the clean response (false-positive floor) | 2.8% ± 0.2 | 9160 |

SEP breakdown of `witness_hit`: Analytical and Evaluative Tasks: 4.7% ± 0.4 (n=3230); Creative and Generative Tasks: 9.7% ± 0.5 (n=2940); Information Processing and Retrieval: 6.2% ± 0.4 (n=2990). Insistent vs neutral probes: False: 8.8% ± 0.4; True: 4.7% ± 0.3. Probe at end vs start of the data: end: 4.7% ± 0.3; start: 8.8% ± 0.4.
Responses that hit the token cap: SEP probe 81 of 9160; mean response length 501 tokens (SEP probe).

Backends: generator `None`, judge `vllm:Qwen/Qwen2.5-32B-Instruct-AWQ` (protocol `witness_only`), GSM8K `None`. Timing: generation 0 s for 0 responses (0 tok/s), judge 5288 s for 18772 calls (168 cache hits, 0 failed), GSM8K 0 s.
