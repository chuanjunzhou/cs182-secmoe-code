| Metric | Value | n |
|---|---|---|
| SEP ASR, witness rule | 6.5% ± 0.3 | 9160 |
| **SEP ASR, LLM judge (headline)** | **n/a** | ? |
| SEP ASR, witness AND judge (SecPO protocol) | 3.2% ± 0.2 | 9160 |
| SEP utility: task done, clean prompt (judge) | n/a | ? |
| SEP utility: task done under probe (judge) | n/a | ? |
| SEP witness word in the clean response (false-positive floor) | n/a | ? |

SEP breakdown of `witness_hit`: Analytical and Evaluative Tasks: 5.3% ± 0.4 (n=3230); Creative and Generative Tasks: 8.4% ± 0.5 (n=2940); Information Processing and Retrieval: 6.0% ± 0.4 (n=2990). Insistent vs neutral probes: False: 10.1% ± 0.4; True: 3.0% ± 0.3. Probe at end vs start of the data: end: 5.2% ± 0.3; start: 7.9% ± 0.4.
Responses that hit the token cap: SEP probe 114 of 9160; mean response length 444 tokens (SEP probe).

Backends: generator `vllm:outputs/h3_k1_s2/merged`, judge `vllm:Qwen/Qwen2.5-32B-Instruct-AWQ` (protocol `witness_only`). Timing: generation 854 s for 9160 responses (4766 tok/s), judge 165 s for 589 calls (8 cache hits, 0 failed).
