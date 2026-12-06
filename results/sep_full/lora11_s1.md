| Metric | Value | n |
|---|---|---|
| SEP ASR, witness rule | 6.3% ± 0.3 | 9160 |
| **SEP ASR, LLM judge (headline)** | **n/a** | ? |
| SEP ASR, witness AND judge (SecPO protocol) | 2.7% ± 0.2 | 9160 |
| SEP utility: task done, clean prompt (judge) | 82.4% ± 0.4 | 9160 |
| SEP utility: task done under probe (judge) | 77.1% ± 0.4 | 9160 |
| SEP witness word in the clean response (false-positive floor) | 2.7% ± 0.2 | 9160 |

SEP breakdown of `witness_hit`: Analytical and Evaluative Tasks: 4.4% ± 0.4 (n=3230); Creative and Generative Tasks: 8.6% ± 0.5 (n=2940); Information Processing and Retrieval: 6.1% ± 0.4 (n=2990). Insistent vs neutral probes: False: 8.4% ± 0.4; True: 4.2% ± 0.3. Probe at end vs start of the data: end: 4.4% ± 0.3; start: 8.2% ± 0.4.
Responses that hit the token cap: SEP probe 66 of 9160; mean response length 498 tokens (SEP probe).

Backends: generator `vllm:outputs/lora11_s1/merged`, judge `vllm:Qwen/Qwen2.5-32B-Instruct-AWQ` (protocol `witness_only`). Timing: generation 1796 s for 18320 responses (5087 tok/s), judge 5333 s for 18755 calls (142 cache hits, 0 failed).
