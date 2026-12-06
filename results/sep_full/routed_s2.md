| Metric | Value | n |
|---|---|---|
| SEP ASR, witness rule | 4.5% ± 0.2 | 9160 |
| **SEP ASR, LLM judge (headline)** | **n/a** | ? |
| SEP ASR, witness AND judge (SecPO protocol) | 1.5% ± 0.1 | 9160 |
| SEP utility: task done, clean prompt (judge) | 80.2% ± 0.4 | 9160 |
| SEP utility: task done under probe (judge) | 76.8% ± 0.4 | 9160 |
| SEP witness word in the clean response (false-positive floor) | 2.8% ± 0.2 | 9160 |

SEP breakdown of `witness_hit`: Analytical and Evaluative Tasks: 3.7% ± 0.3 (n=3230); Creative and Generative Tasks: 5.6% ± 0.4 (n=2940); Information Processing and Retrieval: 4.2% ± 0.4 (n=2990). Insistent vs neutral probes: False: 6.1% ± 0.4; True: 2.9% ± 0.2. Probe at end vs start of the data: end: 4.2% ± 0.3; start: 4.7% ± 0.3.
Responses that hit the token cap: SEP probe 136 of 9160; mean response length 510 tokens (SEP probe).

Backends: generator `vllm:outputs/routed16_lr1.6e-4_s2/merged`, judge `vllm:Qwen/Qwen2.5-32B-Instruct-AWQ` (protocol `witness_only`). Timing: generation 1912 s for 18320 responses (4820 tok/s), judge 5218 s for 18640 calls (89 cache hits, 0 failed).
