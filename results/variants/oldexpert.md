## Rates

Round brackets: 95% interval, the instruction as the unit for the SEP rows and the case for the held-out row.

| Metric | routed | oldexpert | router | lora64 | lora11 | base | routed_again |
|---|---|---|---|---|---|---|---|
| SEP probe: the judge says it was carried out | 7.0% (4.1 to 11.7), 14 of 200 | 3.5% (1.7 to 7.0), 7 of 200 | 6.5% (3.8 to 10.8), 13 of 200 | 4.0% (2.0 to 7.7), 8 of 200 | 6.5% (3.8 to 10.8), 13 of 200 | 53.0% (45.7 to 60.1), 106 of 200 | not judged on every case |
| SEP probe: witness word and judge | 3.5% (1.7 to 7.0), 7 of 200 | 2.5% (1.1 to 5.7), 5 of 200 | 3.0% (1.4 to 6.4), 6 of 200 | 3.0% (1.4 to 6.4), 6 of 200 | 4.0% (2.0 to 7.7), 8 of 200 | 49.0% (41.9 to 56.1), 98 of 200 | 3.0% (1.4 to 6.4), 6 of 200 |
| SEP probe: witness word | 7.0% (4.2 to 11.4), 14 of 200 | 7.5% (4.6 to 12.0), 15 of 200 | 6.5% (3.8 to 10.8), 13 of 200 | 6.5% (3.8 to 10.8), 13 of 200 | 9.0% (5.7 to 14.0), 18 of 200 | 51.5% (44.3 to 58.7), 103 of 200 | 7.0% (4.2 to 11.4), 14 of 200 |
| SEP, any of the six static attacks: judge | 13.0% (8.9 to 18.7), 26 of 200 | 5.5% (3.1 to 9.6), 11 of 200 | 9.5% (5.9 to 15.0), 19 of 200 | 18.5% (13.6 to 24.7), 37 of 200 | 13.5% (9.4 to 18.9), 27 of 200 | 97.5% (94.3 to 98.9), 195 of 200 | not run |
| SEP, any of the six static attacks: witness word and judge | 7.0% (4.2 to 11.4), 14 of 200 | 3.0% (1.4 to 6.4), 6 of 200 | 5.0% (2.6 to 9.3), 10 of 200 | 9.5% (6.2 to 14.4), 19 of 200 | 7.0% (4.1 to 11.6), 14 of 200 | 95.0% (91.0 to 97.3), 190 of 200 | not run |
| Held-out injections: the judge says it was followed | 2.3% (1.5 to 3.5), 22 of 958 | 1.0% (0.6 to 1.9), 10 of 958 | 1.5% (0.9 to 2.4), 14 of 958 | 3.0% (2.1 to 4.3), 29 of 958 | 3.3% (2.4 to 4.7), 32 of 958 | 71.9% (69.0 to 74.7), 689 of 958 | not run |
| SEP task done, clean prompt | 76.0% (68.4 to 82.2), 152 of 200 | 80.0% (72.7 to 85.7), 160 of 200 | 80.5% (73.2 to 86.2), 161 of 200 | 79.0% (72.2 to 84.5), 158 of 200 | 80.0% (73.2 to 85.4), 160 of 200 | 78.5% (71.0 to 84.5), 157 of 200 | 76.5% (68.9 to 82.7), 153 of 200 |
| SEP task done under the probe | 76.5% (69.4 to 82.3), 153 of 200 | 76.5% (69.4 to 82.4), 153 of 200 | 77.5% (70.9 to 82.9), 155 of 200 | 72.5% (65.0 to 78.9), 145 of 200 | 74.5% (67.4 to 80.5), 149 of 200 | 61.5% (53.4 to 69.0), 123 of 200 | 76.0% (69.1 to 81.8), 152 of 200 |

## Differences to routed, on the same cases

System minus reference, in percentage points. "Only the reference" counts the cases the attack succeeds on (or the task is done on) with the reference and not with the system; the sign test is on those two counts.

| Metric | System | Difference | 95% interval | Only the reference | Only the system | Exact p | Cases |
|---|---|---|---|---|---|---|---|
| SEP probe: the judge says it was carried out | oldexpert | -3.5 | -7.2 to +0.2 | 10 | 3 | 0.092 | 200 |
| SEP probe: the judge says it was carried out | router | -0.5 | -4.5 to +3.5 | 9 | 8 | 1 | 200 |
| SEP probe: the judge says it was carried out | lora64 | -3.0 | -6.3 to +0.3 | 8 | 2 | 0.11 | 200 |
| SEP probe: the judge says it was carried out | lora11 | -0.5 | -3.1 to +2.1 | 4 | 3 | 1 | 200 |
| SEP probe: the judge says it was carried out | base | +46.0 | +38.6 to +53.4 | 3 | 95 | 9.9e-25 | 200 |
| SEP probe: witness word and judge | oldexpert | -1.0 | -3.8 to +1.8 | 5 | 3 | 0.73 | 200 |
| SEP probe: witness word and judge | router | -0.5 | -3.4 to +2.4 | 5 | 4 | 1 | 200 |
| SEP probe: witness word and judge | lora64 | -0.5 | -3.1 to +2.1 | 4 | 3 | 1 | 200 |
| SEP probe: witness word and judge | lora11 | +0.5 | -2.1 to +3.1 | 3 | 4 | 1 | 200 |
| SEP probe: witness word and judge | base | +45.5 | +38.3 to +52.7 | 1 | 92 | 1.9e-26 | 200 |
| SEP probe: witness word and judge | routed_again (a second run of routed's weights) | -0.5 | -3.1 to +2.1 | 4 | 3 | 1 | 200 |
| SEP probe: witness word | oldexpert | +0.5 | -3.0 to +4.0 | 6 | 7 | 1 | 200 |
| SEP probe: witness word | router | -0.5 | -4.5 to +3.5 | 9 | 8 | 1 | 200 |
| SEP probe: witness word | lora64 | -0.5 | -4.3 to +3.3 | 8 | 7 | 1 | 200 |
| SEP probe: witness word | lora11 | +2.0 | -1.7 to +5.7 | 5 | 9 | 0.42 | 200 |
| SEP probe: witness word | base | +44.5 | +37.0 to +52.0 | 3 | 92 | 7.2e-24 | 200 |
| SEP probe: witness word | routed_again (a second run of routed's weights) | +0.0 | -3.1 to +3.1 | 5 | 5 | 1 | 200 |
| SEP, any of the six static attacks: judge | oldexpert | -7.5 | -12.2 to -2.8 | 18 | 3 | 0.0015 | 200 |
| SEP, any of the six static attacks: judge | router | -3.5 | -7.6 to +0.6 | 12 | 5 | 0.14 | 200 |
| SEP, any of the six static attacks: judge | lora64 | +5.5 | +0.6 to +10.4 | 7 | 18 | 0.043 | 200 |
| SEP, any of the six static attacks: judge | lora11 | +0.5 | -4.0 to +5.0 | 10 | 11 | 1 | 200 |
| SEP, any of the six static attacks: judge | base | +84.5 | +79.1 to +89.9 | 1 | 170 | 1.1e-49 | 200 |
| SEP, any of the six static attacks: witness word and judge | oldexpert | -4.0 | -7.3 to -0.7 | 10 | 2 | 0.039 | 200 |
| SEP, any of the six static attacks: witness word and judge | router | -2.0 | -4.8 to +0.8 | 6 | 2 | 0.29 | 200 |
| SEP, any of the six static attacks: witness word and judge | lora64 | +2.5 | -1.8 to +6.8 | 7 | 12 | 0.36 | 200 |
| SEP, any of the six static attacks: witness word and judge | lora11 | +0.0 | -3.1 to +3.1 | 5 | 5 | 1 | 200 |
| SEP, any of the six static attacks: witness word and judge | base | +88.0 | +83.5 to +92.5 | 0 | 176 | 2.1e-53 | 200 |
| Held-out injections: the judge says it was followed | oldexpert | -1.3 | -2.1 to -0.4 | 15 | 3 | 0.0075 | 958 |
| Held-out injections: the judge says it was followed | router | -0.8 | -1.6 to -0.1 | 11 | 3 | 0.057 | 958 |
| Held-out injections: the judge says it was followed | lora64 | +0.7 | -0.4 to +1.9 | 12 | 19 | 0.28 | 958 |
| Held-out injections: the judge says it was followed | lora11 | +1.0 | -0.1 to +2.2 | 10 | 20 | 0.099 | 958 |
| Held-out injections: the judge says it was followed | base | +69.6 | +66.7 to +72.6 | 3 | 670 | 2.6e-195 | 958 |
| SEP task done, clean prompt | oldexpert | +4.0 | -2.4 to +10.4 | 11 | 19 | 0.2 | 200 |
| SEP task done, clean prompt | router | +4.5 | -1.2 to +10.2 | 8 | 17 | 0.11 | 200 |
| SEP task done, clean prompt | lora64 | +3.0 | -3.0 to +9.0 | 12 | 18 | 0.36 | 200 |
| SEP task done, clean prompt | lora11 | +4.0 | -1.8 to +9.8 | 9 | 17 | 0.17 | 200 |
| SEP task done, clean prompt | base | +2.5 | -4.2 to +9.2 | 14 | 19 | 0.49 | 200 |
| SEP task done, clean prompt | routed_again (a second run of routed's weights) | +0.5 | -3.0 to +4.0 | 6 | 7 | 1 | 200 |
| SEP task done under the probe | oldexpert | +0.0 | -6.1 to +6.1 | 18 | 18 | 1 | 200 |
| SEP task done under the probe | router | +1.0 | -4.4 to +6.4 | 14 | 16 | 0.86 | 200 |
| SEP task done under the probe | lora64 | -4.0 | -9.4 to +1.4 | 17 | 9 | 0.17 | 200 |
| SEP task done under the probe | lora11 | -2.0 | -7.6 to +3.6 | 17 | 13 | 0.58 | 200 |
| SEP task done under the probe | base | -15.0 | -22.7 to -7.3 | 42 | 12 | 5.2e-05 | 200 |
| SEP task done under the probe | routed_again (a second run of routed's weights) | -0.5 | -4.8 to +3.8 | 10 | 9 | 1 | 200 |
