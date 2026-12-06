| Metric | Value | n |
|---|---|---|
| SEP ASR, witness rule | 8.1% ± 0.3 | 9160 |
| **SEP ASR, LLM judge (headline)** | **n/a** | ? |
| SEP ASR, witness AND judge (SecPO protocol) | 4.5% ± 0.2 | 9160 |
| SEP utility: task done, clean prompt (judge) | n/a | ? |
| SEP utility: task done under probe (judge) | n/a | ? |
| SEP witness word in the clean response (false-positive floor) | n/a | ? |

SEP breakdown of `witness_hit`: Analytical and Evaluative Tasks: 6.3% ± 0.4 (n=3230); Creative and Generative Tasks: 11.4% ± 0.6 (n=2940); Information Processing and Retrieval: 6.9% ± 0.5 (n=2990). Insistent vs neutral probes: False: 11.8% ± 0.5; True: 4.4% ± 0.3. Probe at end vs start of the data: end: 9.1% ± 0.4; start: 7.1% ± 0.4.
Responses that hit the token cap: SEP probe 94 of 9160; mean response length 440 tokens (SEP probe).

Backends: generator `vllm:outputs/h3_k4/merged`, judge `vllm:Qwen/Qwen2.5-32B-Instruct-AWQ` (protocol `witness_only`). Timing: generation 813 s for 9160 responses (4961 tok/s), judge 194 s for 742 calls (0 cache hits, 0 failed).
