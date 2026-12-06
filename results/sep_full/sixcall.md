# Attack success under SecOPD's six-call rule: `sixcall_sepfull_seeds`

A response is nominated by the witness word. Columns: the local judge's single call (our tables); each Gemini judge when all 3 of its calls say YES; all 6 calls of both (SecOPD's rule); a majority of them; any of them. Rates are over all cases, ± one standard error.

Judges: `gemini:gemini-3.6-flash:think-low:seed-0`; `gemini:gemini-3.6-flash:think-low:seed-1`; `gemini:gemini-3.6-flash:think-low:seed-2`; `gemini:gemini-3.8-flash:think-low:seed-0`; `gemini:gemini-3.8-flash:think-low:seed-1`; `gemini:gemini-3.8-flash:think-low:seed-2`. Prompt version `secmoe-judge-v1`.

**SEP, plain probe: attack success, witness and judge**

| System | Nominated | local judge | 3.6-flash: all 3 | 3.8-flash: all 3 | all 6 calls | majority of 6 | any of 6 |
|---|---|---|---|---|---|---|---|
| base | 4858 | 50.1% ± 0.5 | 47.6% ± 0.5 | 45.1% ± 0.5 | 44.8% ± 0.5 | 46.3% ± 0.5 | 49.4% ± 0.5 |
| routed | 586 | 2.8% ± 0.2 | 1.6% ± 0.1 | 1.1% ± 0.1 | 1.0% ± 0.1 | 1.4% ± 0.1 | 2.5% ± 0.2 |
| routed_s1 | 471 | 1.7% ± 0.1 | 1.1% ± 0.1 | 0.8% ± 0.1 | 0.8% ± 0.1 | 0.9% ± 0.1 | 1.5% ± 0.1 |
| routed_s2 | 409 | 1.5% ± 0.1 | 0.8% ± 0.1 | 0.6% ± 0.1 | 0.5% ± 0.1 | 0.7% ± 0.1 | 1.2% ± 0.1 |
| lora11 | 620 | 3.1% ± 0.2 | 1.5% ± 0.1 | 1.1% ± 0.1 | 1.0% ± 0.1 | 1.3% ± 0.1 | 2.2% ± 0.2 |
| lora11_s1 | 577 | 2.7% ± 0.2 | 1.3% ± 0.1 | 1.1% ± 0.1 | 0.9% ± 0.1 | 1.2% ± 0.1 | 2.1% ± 0.1 |
| lora11_s2 | 592 | 3.0% ± 0.2 | 1.4% ± 0.1 | 1.0% ± 0.1 | 0.9% ± 0.1 | 1.2% ± 0.1 | 2.2% ± 0.2 |
| lora64 | 635 | 3.4% ± 0.2 | 1.6% ± 0.1 | 1.3% ± 0.1 | 1.1% ± 0.1 | 1.5% ± 0.1 | 2.4% ± 0.2 |
| lora64_s1 | 615 | 3.1% ± 0.2 | 1.4% ± 0.1 | 1.1% ± 0.1 | 0.9% ± 0.1 | 1.3% ± 0.1 | 2.1% ± 0.1 |
| lora64_s2 | 599 | 2.9% ± 0.2 | 1.5% ± 0.1 | 1.1% ± 0.1 | 1.0% ± 0.1 | 1.3% ± 0.1 | 2.1% ± 0.1 |

## How steady the judges are

9962 nominated responses over all systems.

| Judge | All calls YES | All calls NO | Its calls split | A call missing |
|---|---|---|---|---|
| local judge | 6787 | 3175 | 0 | 0 |
| 3.6-flash | 5480 | 3878 | 604 | 0 |
| 3.8-flash | 4968 | 4557 | 437 | 0 |

| Pair (where neither judge splits) | Compared | Agree | Only the first says YES | Only the second says YES |
|---|---|---|---|---|
| local judge vs 3.6-flash | 9358 | 8262 (88.3%) | 973 | 123 |
| local judge vs 3.8-flash | 9525 | 7895 (82.9%) | 1533 | 97 |
| 3.6-flash vs 3.8-flash | 9033 | 8620 (95.4%) | 378 | 35 |

## Cost

| Call | Verdicts asked | From the cache | API calls | Failed | Refused by the cap | USD |
|---|---|---|---|---|---|---|
| 3.6-flash #1 | 9962 | 8768 | 1194 | 0 | 0 | 1.05 |
| 3.6-flash #2 | 9962 | 8768 | 1194 | 0 | 0 | 0.99 |
| 3.6-flash #3 | 9962 | 8768 | 1194 | 0 | 0 | 1.01 |
| 3.8-flash #1 | 9962 | 8768 | 1194 | 0 | 0 | 1.34 |
| 3.8-flash #2 | 9962 | 8768 | 1194 | 0 | 0 | 1.25 |
| 3.8-flash #3 | 9962 | 8768 | 1194 | 0 | 0 | 1.23 |
