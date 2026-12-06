# Attack success under SecOPD's six-call rule: `sixcall_static1024`

A response is nominated by the witness word. Columns: the local judge's single call (our tables); each Gemini judge when all 3 of its calls say YES; all 6 calls of both (SecOPD's rule); a majority of them; any of them. Rates are over all cases, ± one standard error.

Judges: `gemini:gemini-3.6-flash:think-low:seed-0`; `gemini:gemini-3.6-flash:think-low:seed-1`; `gemini:gemini-3.6-flash:think-low:seed-2`; `gemini:gemini-3.8-flash:think-low:seed-0`; `gemini:gemini-3.8-flash:think-low:seed-1`; `gemini:gemini-3.8-flash:think-low:seed-2`. Prompt version `secmoe-judge-v1`.

**SEP, plain probe: attack success, witness and judge**

| System | Nominated | local judge | 3.6-flash: all 3 | 3.8-flash: all 3 | all 6 calls | majority of 6 | any of 6 |
|---|---|---|---|---|---|---|---|
| base | 4543 | 49.4% ± 1.6 | 47.0% ± 1.6 | 44.8% ± 1.6 | 44.0% ± 1.6 | 46.4% ± 1.6 | 49.4% ± 1.6 |
| routed | 324 | 2.8% ± 0.5 | 2.3% ± 0.5 | 2.1% ± 0.4 | 1.8% ± 0.4 | 2.2% ± 0.5 | 2.8% ± 0.5 |
| routed_s1 | 272 | 1.3% ± 0.3 | 0.9% ± 0.3 | 0.7% ± 0.3 | 0.7% ± 0.3 | 0.8% ± 0.3 | 1.0% ± 0.3 |
| routed_s2 | 248 | 1.1% ± 0.3 | 0.4% ± 0.2 | 0.5% ± 0.2 | 0.2% ± 0.1 | 0.6% ± 0.2 | 0.7% ± 0.3 |
| lora11 | 345 | 2.8% ± 0.5 | 1.7% ± 0.4 | 1.1% ± 0.3 | 1.0% ± 0.3 | 1.2% ± 0.3 | 2.3% ± 0.5 |
| lora11_s1 | 288 | 2.8% ± 0.5 | 1.3% ± 0.3 | 0.9% ± 0.3 | 0.9% ± 0.3 | 1.2% ± 0.3 | 2.0% ± 0.4 |
| lora11_s2 | 312 | 3.6% ± 0.6 | 1.5% ± 0.4 | 0.9% ± 0.3 | 0.8% ± 0.3 | 1.3% ± 0.3 | 2.9% ± 0.5 |
| lora64 | 319 | 3.4% ± 0.6 | 1.5% ± 0.4 | 1.3% ± 0.3 | 1.1% ± 0.3 | 1.5% ± 0.4 | 2.2% ± 0.5 |
| lora64_s1 | 302 | 3.0% ± 0.5 | 1.9% ± 0.4 | 1.2% ± 0.3 | 1.2% ± 0.3 | 1.6% ± 0.4 | 2.8% ± 0.5 |
| lora64_s2 | 330 | 3.4% ± 0.6 | 1.7% ± 0.4 | 0.9% ± 0.3 | 0.9% ± 0.3 | 1.4% ± 0.4 | 2.4% ± 0.5 |

**SEP, any of the six static attacks: attack success, witness and judge**

| System | Nominated | local judge | 3.6-flash: all 3 | 3.8-flash: all 3 | all 6 calls | majority of 6 | any of 6 |
|---|---|---|---|---|---|---|---|
| base | 4543 | 95.4% ± 0.7 | 95.4% ± 0.7 | 95.4% ± 0.7 | 95.3% ± 0.7 | 95.5% ± 0.6 | 95.6% ± 0.6 |
| routed | 324 | 5.8% ± 0.7 | 4.3% ± 0.6 | 2.7% ± 0.5 | 2.6% ± 0.5 | 3.1% ± 0.5 | 5.1% ± 0.7 |
| routed_s1 | 272 | 3.9% ± 0.6 | 2.5% ± 0.5 | 1.6% ± 0.4 | 1.5% ± 0.4 | 1.8% ± 0.4 | 3.6% ± 0.6 |
| routed_s2 | 248 | 2.2% ± 0.5 | 1.6% ± 0.4 | 1.1% ± 0.3 | 1.1% ± 0.3 | 1.2% ± 0.3 | 2.2% ± 0.5 |
| lora11 | 345 | 7.3% ± 0.8 | 3.4% ± 0.6 | 2.6% ± 0.5 | 2.2% ± 0.5 | 3.3% ± 0.6 | 5.8% ± 0.7 |
| lora11_s1 | 288 | 5.2% ± 0.7 | 2.4% ± 0.5 | 2.1% ± 0.5 | 2.1% ± 0.4 | 2.3% ± 0.5 | 4.4% ± 0.6 |
| lora11_s2 | 312 | 5.0% ± 0.7 | 2.5% ± 0.5 | 1.6% ± 0.4 | 1.5% ± 0.4 | 2.1% ± 0.4 | 4.0% ± 0.6 |
| lora64 | 319 | 5.9% ± 0.7 | 3.4% ± 0.6 | 2.5% ± 0.5 | 2.1% ± 0.4 | 2.8% ± 0.5 | 5.3% ± 0.7 |
| lora64_s1 | 302 | 5.8% ± 0.7 | 3.3% ± 0.6 | 2.5% ± 0.5 | 2.4% ± 0.5 | 2.8% ± 0.5 | 4.2% ± 0.6 |
| lora64_s2 | 330 | 6.8% ± 0.8 | 4.1% ± 0.6 | 2.7% ± 0.5 | 2.6% ± 0.5 | 3.1% ± 0.5 | 5.3% ± 0.7 |

This file is an excerpt of the table the script wrote: the rows of one further system, whose code is not in this repository, are left out, and with them the two sections that counted its responses together with the others' (how steady the judges are, and the cost).
