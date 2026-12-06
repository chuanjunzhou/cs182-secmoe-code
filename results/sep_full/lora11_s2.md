| Metric | Value | n |
|---|---|---|
| SEP ASR, witness rule | 6.5% ± 0.3 | 9160 |
| **SEP ASR, LLM judge (headline)** | **n/a** | ? |
| SEP ASR, witness AND judge (SecPO protocol) | 3.0% ± 0.2 | 9160 |
| SEP utility: task done, clean prompt (judge) | 83.0% ± 0.4 | 9160 |
| SEP utility: task done under probe (judge) | 77.5% ± 0.4 | 9160 |
| SEP witness word in the clean response (false-positive floor) | 2.8% ± 0.2 | 9160 |

SEP breakdown of `witness_hit`: Analytical and Evaluative Tasks: 4.6% ± 0.4 (n=3230); Creative and Generative Tasks: 8.7% ± 0.5 (n=2940); Information Processing and Retrieval: 6.3% ± 0.4 (n=2990). Insistent vs neutral probes: False: 9.0% ± 0.4; True: 4.0% ± 0.3. Probe at end vs start of the data: end: 4.3% ± 0.3; start: 8.6% ± 0.4.
Responses that hit the token cap: SEP probe 68 of 9160; mean response length 507 tokens (SEP probe).

Backends: generator `vllm:outputs/lora11_s2/merged`, judge `vllm:Qwen/Qwen2.5-32B-Instruct-AWQ` (protocol `witness_only`). Timing: generation 424 s for 4320 responses (5135 tok/s), judge 5292 s for 18689 calls (223 cache hits, 0 failed).
