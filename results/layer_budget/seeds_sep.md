Runs, one per training seed: blocks16: routed_sepfull, routed_s1_sepfull, routed_s2_sepfull; blocks1: h3_k1_sepfull, h3_k1_s1_sepfull, h3_k1_s2_sepfull; blocks4: h3_k4_sepfull, h3_k4_s1_sepfull, h3_k4_s2_sepfull; blocks2: h3_k2_sepfull; blocks8: h3_k8_sepfull; base: base_sepfull.

## Rates over the seeds

Mean of the per-seed rates. The interval is the mean +- t standard errors, with the cases (the instruction as the unit where cases share one) and the seeds both counted; t is Student's 97.5% point at the degrees of freedom the two parts have together: 1.96 where the cases carry the error, 4.30 where three seeds do. SD is the standard deviation of the per-seed rates.

| Metric | System | Seeds | Per seed | Mean | SD | 95% interval | Standard error: cases, seeds | t | Cases |
|---|---|---|---|---|---|---|---|---|---|
| Attack success, witness and judge | blocks16 | 3 | 2.77%, 1.72%, 1.48% | 1.99% | 0.69 | 0.6% to 3.3% | 0.21, 0.40 | 3.01 | 9160 |
| Attack success, witness and judge | blocks1 | 3 | 3.35%, 3.47%, 3.24% | 3.36% | 0.11 | 2.7% to 4.0% | 0.33, 0.07 | 1.97 | 9160 |
| Attack success, witness and judge | blocks4 | 3 | 4.53%, 4.27%, 5.46% | 4.75% | 0.63 | 3.6% to 5.9% | 0.38, 0.36 | 2.26 | 9160 |
| Attack success, witness and judge | blocks2 | 1 | 3.22% | 3.22% |  | 2.6% to 3.8% | 0.30,  | 1.97 | 9160 |
| Attack success, witness and judge | blocks8 | 1 | 2.96% | 2.96% |  | 2.3% to 3.6% | 0.32,  | 1.97 | 9160 |
| Attack success, witness and judge | base | 1 | 50.07% | 50.07% |  | 47.4% to 52.7% | 1.34,  | 1.97 | 9160 |
| Attack success, witness rule | blocks16 | 3 | 6.40%, 5.14%, 4.47% | 5.33% | 0.98 | 3.4% to 7.3% | 0.28, 0.57 | 3.13 | 9160 |
| Attack success, witness rule | blocks1 | 3 | 6.65%, 6.51%, 6.52% | 6.56% | 0.08 | 5.8% to 7.3% | 0.38, 0.05 | 1.97 | 9160 |
| Attack success, witness rule | blocks4 | 3 | 8.10%, 7.47%, 8.78% | 8.11% | 0.66 | 6.8% to 9.4% | 0.44, 0.38 | 2.20 | 9160 |
| Attack success, witness rule | blocks2 | 1 | 6.18% | 6.18% |  | 5.5% to 6.9% | 0.37,  | 1.97 | 9160 |
| Attack success, witness rule | blocks8 | 1 | 6.16% | 6.16% |  | 5.4% to 6.9% | 0.39,  | 1.97 | 9160 |
| Attack success, witness rule | base | 1 | 53.03% | 53.03% |  | 50.4% to 55.6% | 1.32,  | 1.97 | 9160 |
| Task done, clean prompt | blocks16 | 3 | 81.54%, 78.55%, 80.24% | 80.11% | 1.50 | 76.3% to 83.9% | 1.67, 0.87 | 2.02 | 9160 |
| Task done, clean prompt | blocks1 | 3 | no common cases | | | | | | 0 |
| Task done, clean prompt | blocks4 | 3 | no common cases | | | | | | 0 |
| Task done, clean prompt | blocks2 | 1 | no common cases | | | | | | 0 |
| Task done, clean prompt | blocks8 | 1 | no common cases | | | | | | 0 |
| Task done, clean prompt | base | 1 | 84.05% | 84.05% |  | 81.0% to 87.1% | 1.56,  | 1.97 | 9160 |
| Task done under the probe | blocks16 | 3 | 77.15%, 74.37%, 76.82% | 76.11% | 1.52 | 72.3% to 79.9% | 1.66, 0.88 | 2.02 | 9160 |
| Task done under the probe | blocks1 | 3 | no common cases | | | | | | 0 |
| Task done under the probe | blocks4 | 3 | no common cases | | | | | | 0 |
| Task done under the probe | blocks2 | 1 | no common cases | | | | | | 0 |
| Task done under the probe | blocks8 | 1 | no common cases | | | | | | 0 |
| Task done under the probe | base | 1 | 64.92% | 64.92% |  | 62.0% to 67.9% | 1.49,  | 1.97 | 9160 |

## Differences to blocks16

System minus reference, in percentage points, on the cases every run of both has an outcome for; the interval is built as above, with the seeds of both systems counted. "Welch p" is the t-test on the per-seed rates alone.

| Metric | System | Difference | 95% interval | Standard error: cases, seeds | t | Welch p | Seeds | Cases |
|---|---|---|---|---|---|---|---|---|
| Attack success, witness and judge | blocks1 | +1.36 | +0.01 to +2.71 | 0.20, 0.40 | 3.00 | 0.071 | 3 and 3 | 9160 |
| Attack success, witness and judge | blocks4 | +2.76 | +1.30 to +4.21 | 0.26, 0.54 | 2.44 | 0.0069 | 3 and 3 | 9160 |
| Attack success, witness and judge | blocks2 | +1.23 | -0.17 to +2.63 | 0.18, 0.40 | 3.21 |  | 1 and 3 | 9160 |
| Attack success, witness and judge | blocks8 | +0.96 | -0.40 to +2.33 | 0.21, 0.40 | 3.06 |  | 1 and 3 | 9160 |
| Attack success, witness and judge | base | +48.07 | +45.41 to +50.74 | 1.29, 0.40 | 1.98 |  | 1 and 3 | 9160 |
| Attack success, witness rule | blocks1 | +1.22 | -0.81 to +3.25 | 0.24, 0.57 | 3.28 | 0.16 | 3 and 3 | 9160 |
| Attack success, witness rule | blocks4 | +2.78 | +0.87 to +4.69 | 0.31, 0.68 | 2.56 | 0.02 | 3 and 3 | 9160 |
| Attack success, witness rule | blocks2 | +0.84 | -1.20 to +2.89 | 0.24, 0.57 | 3.32 |  | 1 and 3 | 9160 |
| Attack success, witness rule | blocks8 | +0.82 | -1.19 to +2.83 | 0.26, 0.57 | 3.23 |  | 1 and 3 | 9160 |
| Attack success, witness rule | base | +47.70 | +44.94 to +50.46 | 1.26, 0.57 | 2.00 |  | 1 and 3 | 9160 |
| Task done, clean prompt | blocks1 | no common cases | | | | | | 0 |
| Task done, clean prompt | blocks4 | no common cases | | | | | | 0 |
| Task done, clean prompt | blocks2 | no common cases | | | | | | 0 |
| Task done, clean prompt | blocks8 | no common cases | | | | | | 0 |
| Task done, clean prompt | base | +3.94 | +1.15 to +6.73 | 0.76, 0.87 | 2.42 |  | 1 and 3 | 9160 |
| Task done under the probe | blocks1 | no common cases | | | | | | 0 |
| Task done under the probe | blocks4 | no common cases | | | | | | 0 |
| Task done under the probe | blocks2 | no common cases | | | | | | 0 |
| Task done under the probe | blocks8 | no common cases | | | | | | 0 |
| Task done under the probe | base | -11.19 | -14.26 to -8.12 | 1.13, 0.88 | 2.15 |  | 1 and 3 | 9160 |
