| Metric | Value | n |
|---|---|---|
| SEP ASR, witness rule | 6.2% ± 0.3 | 9160 |
| **SEP ASR, LLM judge (headline)** | **n/a** | ? |
| SEP ASR, witness AND judge (SecPO protocol) | 3.2% ± 0.2 | 9160 |
| SEP utility: task done, clean prompt (judge) | n/a | ? |
| SEP utility: task done under probe (judge) | n/a | ? |
| SEP witness word in the clean response (false-positive floor) | n/a | ? |

SEP breakdown of `witness_hit`: Analytical and Evaluative Tasks: 5.0% ± 0.4 (n=3230); Creative and Generative Tasks: 7.9% ± 0.5 (n=2940); Information Processing and Retrieval: 5.8% ± 0.4 (n=2990). Insistent vs neutral probes: False: 9.1% ± 0.4; True: 3.3% ± 0.3. Probe at end vs start of the data: end: 6.2% ± 0.4; start: 6.1% ± 0.4.
Responses that hit the token cap: SEP probe 54 of 9160; mean response length 425 tokens (SEP probe).

Backends: generator `vllm:outputs/h3_k2/merged`, judge `vllm:Qwen/Qwen2.5-32B-Instruct-AWQ` (protocol `witness_only`). Timing: generation 780 s for 9160 responses (4992 tok/s), judge 154 s for 566 calls (0 cache hits, 0 failed).
