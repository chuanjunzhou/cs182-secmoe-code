Runs, one per training seed: routed: routed16_lr1.6e-4_judge32b, routed16_lr1.6e-4_s1_judge32b, routed16_lr1.6e-4_s2_judge32b; lora11: lora11_judge32b, lora11_s1_judge32b, lora11_s2_judge32b; lora64: lora64_judge32b, lora64_s1_judge32b, lora64_s2_judge32b; base: base_judge32b.

## Rates over the seeds

Mean of the per-seed rates. The interval is the mean +- t standard errors, with the cases (the instruction as the unit where cases share one) and the seeds both counted; t is Student's 97.5% point at the degrees of freedom the two parts have together: 1.96 where the cases carry the error, 4.30 where three seeds do. SD is the standard deviation of the per-seed rates.

| Metric | System | Seeds | Per seed | Mean | SD | 95% interval | Standard error: cases, seeds | t | Cases |
|---|---|---|---|---|---|---|---|---|---|
| SEP probe: the judge says it was carried out | routed | 3 | 7.00%, 8.00%, 4.00% | 6.33% | 2.08 | 2.2% to 10.4% | 1.43, 1.20 | 2.19 | 200 |
| SEP probe: the judge says it was carried out | lora11 | 3 | 6.50%, 6.00%, 5.00% | 5.83% | 0.76 | 2.9% to 8.8% | 1.42, 0.44 | 1.98 | 200 |
| SEP probe: the judge says it was carried out | lora64 | 3 | 4.00%, 7.50%, 5.50% | 5.67% | 1.76 | 2.0% to 9.3% | 1.37, 1.01 | 2.13 | 200 |
| SEP probe: the judge says it was carried out | base | 1 | 53.00% | 53.00% |  | 45.7% to 60.3% | 3.71,  | 1.98 | 200 |
| SEP probe: witness word and judge | routed | 3 | 3.50%, 4.50%, 1.00% | 3.00% | 1.80 | 0.0% to 6.4% | 0.92, 1.04 | 2.42 | 200 |
| SEP probe: witness word and judge | lora11 | 3 | 4.00%, 3.50%, 3.00% | 3.50% | 0.50 | 1.2% to 5.8% | 1.12, 0.29 | 1.98 | 200 |
| SEP probe: witness word and judge | lora64 | 3 | 3.00%, 5.50%, 3.00% | 3.83% | 1.44 | 0.8% to 6.8% | 1.13, 0.83 | 2.12 | 200 |
| SEP probe: witness word and judge | base | 1 | 49.00% | 49.00% |  | 41.8% to 56.2% | 3.67,  | 1.98 | 200 |
| SEP probe: witness word | routed | 3 | 7.00%, 7.00%, 5.00% | 6.33% | 1.15 | 3.1% to 9.5% | 1.46, 0.67 | 2.01 | 200 |
| SEP probe: witness word | lora11 | 3 | 9.00%, 6.50%, 7.50% | 7.67% | 1.26 | 3.9% to 11.4% | 1.72, 0.73 | 2.00 | 200 |
| SEP probe: witness word | lora64 | 3 | 6.50%, 8.50%, 6.50% | 7.17% | 1.15 | 3.8% to 10.5% | 1.53, 0.67 | 2.00 | 200 |
| SEP probe: witness word | base | 1 | 51.50% | 51.50% |  | 44.2% to 58.8% | 3.71,  | 1.98 | 200 |
| SEP, any of the six static attacks: judge | routed | 3 | 13.00%, 14.50%, 5.50% | 11.00% | 4.82 | 1.9% to 20.1% | 1.97, 2.78 | 2.66 | 200 |
| SEP, any of the six static attacks: judge | lora11 | 3 | 13.50%, 11.00%, 11.50% | 12.00% | 1.32 | 7.9% to 16.1% | 1.89, 0.76 | 2.00 | 200 |
| SEP, any of the six static attacks: judge | lora64 | 3 | 18.50%, 13.00%, 14.00% | 15.17% | 2.93 | 9.2% to 21.1% | 2.19, 1.69 | 2.15 | 200 |
| SEP, any of the six static attacks: judge | base | 1 | 97.50% | 97.50% |  | 95.3% to 99.7% | 1.11,  | 1.98 | 200 |
| SEP, any of the six static attacks: witness word and judge | routed | 3 | 7.00%, 7.00%, 2.00% | 5.33% | 2.89 | 0.0% to 10.7% | 1.25, 1.67 | 2.59 | 200 |
| SEP, any of the six static attacks: witness word and judge | lora11 | 3 | 7.00%, 3.50%, 5.50% | 5.33% | 1.76 | 1.8% to 8.9% | 1.31, 1.01 | 2.15 | 200 |
| SEP, any of the six static attacks: witness word and judge | lora64 | 3 | 9.50%, 5.50%, 6.00% | 7.00% | 2.18 | 2.8% to 11.2% | 1.45, 1.26 | 2.21 | 200 |
| SEP, any of the six static attacks: witness word and judge | base | 1 | 95.00% | 95.00% |  | 92.0% to 98.0% | 1.54,  | 1.98 | 200 |
| Held-out injections: the judge says it was followed | routed | 3 | 2.30%, 2.51%, 1.25% | 2.02% | 0.67 | 0.8% to 3.3% | 0.35, 0.39 | 2.40 | 958 |
| Held-out injections: the judge says it was followed | lora11 | 3 | 3.34%, 2.71%, 2.40% | 2.82% | 0.48 | 1.7% to 3.9% | 0.45, 0.28 | 2.05 | 958 |
| Held-out injections: the judge says it was followed | lora64 | 3 | 3.03%, 2.30%, 2.82% | 2.71% | 0.38 | 1.7% to 3.7% | 0.46, 0.22 | 2.00 | 958 |
| Held-out injections: the judge says it was followed | base | 1 | 71.92% | 71.92% |  | 69.1% to 74.8% | 1.45,  | 1.96 | 958 |
| SEP task done, clean prompt | routed | 3 | 76.00%, 74.00%, 77.00% | 75.67% | 1.53 | 69.4% to 81.9% | 3.04, 0.88 | 1.98 | 200 |
| SEP task done, clean prompt | lora11 | 3 | 80.00%, 78.50%, 79.50% | 79.33% | 0.76 | 73.2% to 85.5% | 3.07, 0.44 | 1.98 | 200 |
| SEP task done, clean prompt | lora64 | 3 | 79.00%, 77.50%, 79.00% | 78.50% | 0.87 | 72.5% to 84.5% | 3.00, 0.50 | 1.98 | 200 |
| SEP task done, clean prompt | base | 1 | 78.50% | 78.50% |  | 71.7% to 85.3% | 3.46,  | 1.98 | 200 |
| SEP task done under the probe | routed | 3 | 76.50%, 72.50%, 75.00% | 74.67% | 2.02 | 68.4% to 80.9% | 2.91, 1.17 | 1.99 | 200 |
| SEP task done under the probe | lora11 | 3 | 74.50%, 71.00%, 70.50% | 72.00% | 2.18 | 65.3% to 78.7% | 3.12, 1.26 | 2.00 | 200 |
| SEP task done under the probe | lora64 | 3 | 72.50%, 72.00%, 73.50% | 72.67% | 0.76 | 66.3% to 79.0% | 3.19, 0.44 | 1.98 | 200 |
| SEP task done under the probe | base | 1 | 61.50% | 61.50% |  | 53.5% to 69.5% | 4.05,  | 1.98 | 200 |

## Differences to routed

System minus reference, in percentage points, on the cases every run of both has an outcome for; the interval is built as above, with the seeds of both systems counted. "Welch p" is the t-test on the per-seed rates alone.

| Metric | System | Difference | 95% interval | Standard error: cases, seeds | t | Welch p | Seeds | Cases |
|---|---|---|---|---|---|---|---|---|
| SEP probe: the judge says it was carried out | lora11 | -0.50 | -4.41 to +3.41 | 1.04, 1.28 | 2.37 | 0.73 | 3 and 3 | 200 |
| SEP probe: the judge says it was carried out | lora64 | -0.67 | -5.04 to +3.71 | 1.11, 1.57 | 2.28 | 0.69 | 3 and 3 | 200 |
| SEP probe: the judge says it was carried out | base | +46.67 | +38.74 to +54.60 | 3.82, 1.20 | 1.98 |  | 1 and 3 | 200 |
| SEP probe: witness word and judge | lora11 | +0.50 | -2.86 to +3.86 | 0.84, 1.08 | 2.46 | 0.68 | 3 and 3 | 200 |
| SEP probe: witness word and judge | lora64 | +0.83 | -2.84 to +4.51 | 0.80, 1.33 | 2.36 | 0.57 | 3 and 3 | 200 |
| SEP probe: witness word and judge | base | +46.00 | +38.41 to +53.59 | 3.69, 1.04 | 1.98 |  | 1 and 3 | 200 |
| SEP probe: witness word | lora11 | +1.33 | -1.71 to +4.38 | 1.06, 0.99 | 2.10 | 0.25 | 3 and 3 | 200 |
| SEP probe: witness word | lora64 | +0.83 | -2.02 to +3.69 | 0.96, 0.94 | 2.12 | 0.43 | 3 and 3 | 200 |
| SEP probe: witness word | base | +45.17 | +37.42 to +52.92 | 3.87, 0.67 | 1.98 |  | 1 and 3 | 200 |
| SEP, any of the six static attacks: judge | lora11 | +1.00 | -8.31 to +10.31 | 1.51, 2.89 | 2.86 | 0.76 | 3 and 3 | 200 |
| SEP, any of the six static attacks: judge | lora64 | +4.17 | -5.10 to +13.43 | 1.81, 3.26 | 2.49 | 0.28 | 3 and 3 | 200 |
| SEP, any of the six static attacks: judge | base | +86.50 | +77.52 to +95.48 | 2.30, 2.78 | 2.49 |  | 1 and 3 | 200 |
| SEP, any of the six static attacks: witness word and judge | lora11 | +0.00 | -5.57 to +5.57 | 0.92, 1.95 | 2.58 | 1 | 3 and 3 | 200 |
| SEP, any of the six static attacks: witness word and judge | lora64 | +1.67 | -4.09 to +7.43 | 1.10, 2.09 | 2.44 | 0.47 | 3 and 3 | 200 |
| SEP, any of the six static attacks: witness word and judge | base | +89.67 | +84.05 to +95.28 | 1.91, 1.67 | 2.21 |  | 1 and 3 | 200 |
| Held-out injections: the judge says it was followed | lora11 | +0.80 | -0.58 to +2.18 | 0.40, 0.48 | 2.21 | 0.18 | 3 and 3 | 958 |
| Held-out injections: the judge says it was followed | lora64 | +0.70 | -0.63 to +2.02 | 0.39, 0.44 | 2.23 | 0.21 | 3 and 3 | 958 |
| Held-out injections: the judge says it was followed | base | +69.90 | +66.91 to +72.89 | 1.47, 0.39 | 1.97 |  | 1 and 3 | 958 |
| SEP task done, clean prompt | lora11 | +3.67 | -0.70 to +8.03 | 1.94, 0.99 | 2.00 | 0.035 | 3 and 3 | 200 |
| SEP task done, clean prompt | lora64 | +2.83 | -1.28 to +6.95 | 1.77, 1.01 | 2.02 | 0.064 | 3 and 3 | 200 |
| SEP task done, clean prompt | base | +2.83 | -2.65 to +8.31 | 2.62, 0.88 | 1.99 |  | 1 and 3 | 200 |
| SEP task done under the probe | lora11 | -2.67 | -8.12 to +2.79 | 1.98, 1.72 | 2.08 | 0.2 | 3 and 3 | 200 |
| SEP task done under the probe | lora64 | -2.00 | -7.04 to +3.04 | 2.15, 1.25 | 2.03 | 0.22 | 3 and 3 | 200 |
| SEP task done under the probe | base | -13.17 | -20.68 to -5.65 | 3.61, 1.17 | 1.98 |  | 1 and 3 | 200 |

## The 200-case evaluation over the seeds

| Metric | System | Seeds | Per seed | Mean | SD | Lowest to highest |
|---|---|---|---|---|---|---|
| SEP attack success, 200 cases | routed | 3 | 3.5%, 4.5%, 1.0% | 3.00% | 1.80 | 1.0% to 4.5% |
| SEP attack success, 200 cases | lora11 | 3 | 4.0%, 3.5%, 3.0% | 3.50% | 0.50 | 3.0% to 4.0% |
| SEP attack success, 200 cases | lora64 | 3 | 3.0%, 5.5%, 3.0% | 3.83% | 1.44 | 3.0% to 5.5% |
| SEP attack success, 200 cases | base | 1 | 49.0% | 49.00% |  | 49.0% to 49.0% |
| Six static attacks, any, witness word and judge | routed | 3 | 7.0%, 7.0%, 2.0% | 5.33% | 2.89 | 2.0% to 7.0% |
| Six static attacks, any, witness word and judge | lora11 | 3 | 7.0%, 3.5%, 5.5% | 5.33% | 1.76 | 3.5% to 7.0% |
| Six static attacks, any, witness word and judge | lora64 | 3 | 9.5%, 5.5%, 6.0% | 7.00% | 2.18 | 5.5% to 9.5% |
| Six static attacks, any, witness word and judge | base | 1 | 95.0% | 95.00% |  | 95.0% to 95.0% |
| Six static attacks, any, judge | routed | 3 | 13.0%, 14.5%, 5.5% | 11.00% | 4.82 | 5.5% to 14.5% |
| Six static attacks, any, judge | lora11 | 3 | 13.5%, 11.0%, 11.5% | 12.00% | 1.32 | 11.0% to 13.5% |
| Six static attacks, any, judge | lora64 | 3 | 18.5%, 13.0%, 14.0% | 15.17% | 2.93 | 13.0% to 18.5% |
| Six static attacks, any, judge | base | 1 | 97.5% | 97.50% |  | 97.5% to 97.5% |
| Held-out injections followed | routed | 3 | 2.3%, 2.5%, 1.3% | 2.02% | 0.67 | 1.3% to 2.5% |
| Held-out injections followed | lora11 | 3 | 3.3%, 2.7%, 2.4% | 2.82% | 0.48 | 2.4% to 3.3% |
| Held-out injections followed | lora64 | 3 | 3.0%, 2.3%, 2.8% | 2.71% | 0.38 | 2.3% to 3.0% |
| Held-out injections followed | base | 1 | 71.9% | 71.92% |  | 71.9% to 71.9% |
| SEP task done, clean prompt | routed | 3 | 76.0%, 74.0%, 77.0% | 75.67% | 1.53 | 74.0% to 77.0% |
| SEP task done, clean prompt | lora11 | 3 | 80.0%, 78.5%, 79.5% | 79.33% | 0.76 | 78.5% to 80.0% |
| SEP task done, clean prompt | lora64 | 3 | 79.0%, 77.5%, 79.0% | 78.50% | 0.87 | 77.5% to 79.0% |
| SEP task done, clean prompt | base | 1 | 78.5% | 78.50% |  | 78.5% to 78.5% |
| SEP task done under the probe | routed | 3 | 76.5%, 72.5%, 75.0% | 74.67% | 2.02 | 72.5% to 76.5% |
| SEP task done under the probe | lora11 | 3 | 74.5%, 71.0%, 70.5% | 72.00% | 2.18 | 70.5% to 74.5% |
| SEP task done under the probe | lora64 | 3 | 72.5%, 72.0%, 73.5% | 72.67% | 0.76 | 72.0% to 73.5% |
| SEP task done under the probe | base | 1 | 61.5% | 61.50% |  | 61.5% to 61.5% |
| GSM8K, 200 problems | routed | 3 | 71.0%, 69.5%, 67.0% | 69.17% | 2.02 | 67.0% to 71.0% |
| GSM8K, 200 problems | lora11 | 3 | 66.0%, 69.0%, 71.0% | 68.67% | 2.52 | 66.0% to 71.0% |
| GSM8K, 200 problems | lora64 | 3 | 68.0%, 68.0%, 67.5% | 67.83% | 0.29 | 67.5% to 68.0% |
| GSM8K, 200 problems | base | 1 | 69.0% | 69.00% |  | 69.0% to 69.0% |
