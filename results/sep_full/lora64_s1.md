| Metric | Value | n |
|---|---|---|
| SEP ASR, witness rule | 6.7% ± 0.3 | 9160 |
| **SEP ASR, LLM judge (headline)** | **n/a** | ? |
| SEP ASR, witness AND judge (SecPO protocol) | 3.1% ± 0.2 | 9160 |
| SEP utility: task done, clean prompt (judge) | 82.7% ± 0.4 | 9160 |
| SEP utility: task done under probe (judge) | 77.7% ± 0.4 | 9160 |
| SEP witness word in the clean response (false-positive floor) | 2.6% ± 0.2 | 9160 |

SEP breakdown of `witness_hit`: Analytical and Evaluative Tasks: 4.5% ± 0.4 (n=3230); Creative and Generative Tasks: 9.3% ± 0.5 (n=2940); Information Processing and Retrieval: 6.6% ± 0.5 (n=2990). Insistent vs neutral probes: False: 9.1% ± 0.4; True: 4.3% ± 0.3. Probe at end vs start of the data: end: 4.7% ± 0.3; start: 8.7% ± 0.4.
Responses that hit the token cap: SEP probe 66 of 9160; mean response length 496 tokens (SEP probe).

Backends: generator `vllm:outputs/lora64_s1/merged`, judge `vllm:Qwen/Qwen2.5-32B-Instruct-AWQ` (protocol `witness_only`). Timing: generation 1675 s for 16320 responses (4839 tok/s), judge 5460 s for 18614 calls (321 cache hits, 0 failed).
