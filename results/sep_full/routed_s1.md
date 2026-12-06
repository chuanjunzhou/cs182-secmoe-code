| Metric | Value | n |
|---|---|---|
| SEP ASR, witness rule | 5.1% ± 0.2 | 9160 |
| **SEP ASR, LLM judge (headline)** | **n/a** | ? |
| SEP ASR, witness AND judge (SecPO protocol) | 1.7% ± 0.1 | 9160 |
| SEP utility: task done, clean prompt (judge) | 78.5% ± 0.4 | 9160 |
| SEP utility: task done under probe (judge) | 74.4% ± 0.5 | 9160 |
| SEP witness word in the clean response (false-positive floor) | 2.8% ± 0.2 | 9160 |

SEP breakdown of `witness_hit`: Analytical and Evaluative Tasks: 4.1% ± 0.4 (n=3230); Creative and Generative Tasks: 6.2% ± 0.4 (n=2940); Information Processing and Retrieval: 5.2% ± 0.4 (n=2990). Insistent vs neutral probes: False: 6.9% ± 0.4; True: 3.4% ± 0.3. Probe at end vs start of the data: end: 4.7% ± 0.3; start: 5.6% ± 0.3.
Responses that hit the token cap: SEP probe 519 of 9160; mean response length 592 tokens (SEP probe).

Backends: generator `vllm:outputs/routed16_lr1.6e-4_s1/merged`, judge `vllm:Qwen/Qwen2.5-32B-Instruct-AWQ` (protocol `witness_only`). Timing: generation 2435 s for 18320 responses (4379 tok/s), judge 5903 s for 18738 calls (53 cache hits, 0 failed).
