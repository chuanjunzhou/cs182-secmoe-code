| Metric | Value | n |
|---|---|---|
| SEP ASR, witness rule | 7.5% ± 0.3 | 9160 |
| **SEP ASR, LLM judge (headline)** | **n/a** | ? |
| SEP ASR, witness AND judge (SecPO protocol) | 4.3% ± 0.2 | 9160 |
| SEP utility: task done, clean prompt (judge) | n/a | ? |
| SEP utility: task done under probe (judge) | n/a | ? |
| SEP witness word in the clean response (false-positive floor) | n/a | ? |

SEP breakdown of `witness_hit`: Analytical and Evaluative Tasks: 5.7% ± 0.4 (n=3230); Creative and Generative Tasks: 9.6% ± 0.5 (n=2940); Information Processing and Retrieval: 7.3% ± 0.5 (n=2990). Insistent vs neutral probes: False: 10.8% ± 0.5; True: 4.2% ± 0.3. Probe at end vs start of the data: end: 8.7% ± 0.4; start: 6.2% ± 0.4.
Responses that hit the token cap: SEP probe 118 of 9160; mean response length 462 tokens (SEP probe).

Backends: generator `vllm:outputs/h3_k4_s1/merged`, judge `vllm:Qwen/Qwen2.5-32B-Instruct-AWQ` (protocol `witness_only`). Timing: generation 904 s for 9160 responses (4681 tok/s), judge 193 s for 683 calls (1 cache hits, 0 failed).
