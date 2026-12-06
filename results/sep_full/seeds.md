Runs, one per training seed: routed: routed_sepfull, routed_s1_sepfull, routed_s2_sepfull; lora11: lora11_sepfull, lora11_s1_sepfull, lora11_s2_sepfull; lora64: lora64_sepfull, lora64_s1_sepfull, lora64_s2_sepfull; base: base_sepfull.

## Rates over the seeds

Mean of the per-seed rates. The interval is the mean +- t standard errors, with the cases (the instruction as the unit where cases share one) and the seeds both counted; t is Student's 97.5% point at the degrees of freedom the two parts have together: 1.96 where the cases carry the error, 4.30 where three seeds do. SD is the standard deviation of the per-seed rates.

| Metric | System | Seeds | Per seed | Mean | SD | 95% interval | Standard error: cases, seeds | t | Cases |
|---|---|---|---|---|---|---|---|---|---|
| Attack success, witness and judge | routed | 3 | 2.77%, 1.72%, 1.48% | 1.99% | 0.69 | 0.6% to 3.3% | 0.21, 0.40 | 3.01 | 9160 |
| Attack success, witness and judge | lora11 | 3 | 3.06%, 2.66%, 2.97% | 2.90% | 0.21 | 2.3% to 3.5% | 0.30, 0.12 | 1.99 | 9160 |
| Attack success, witness and judge | lora64 | 3 | 3.35%, 3.06%, 2.95% | 3.12% | 0.21 | 2.4% to 3.8% | 0.33, 0.12 | 1.98 | 9160 |
| Attack success, witness and judge | base | 1 | 50.07% | 50.07% |  | 47.4% to 52.7% | 1.34,  | 1.97 | 9160 |
| Attack success, witness rule | routed | 3 | 6.40%, 5.14%, 4.47% | 5.33% | 0.98 | 3.4% to 7.3% | 0.28, 0.57 | 3.13 | 9160 |
| Attack success, witness rule | lora11 | 3 | 6.77%, 6.30%, 6.46% | 6.51% | 0.24 | 5.7% to 7.3% | 0.38, 0.14 | 1.98 | 9160 |
| Attack success, witness rule | lora64 | 3 | 6.93%, 6.71%, 6.54% | 6.73% | 0.20 | 5.9% to 7.5% | 0.40, 0.11 | 1.97 | 9160 |
| Attack success, witness rule | base | 1 | 53.03% | 53.03% |  | 50.4% to 55.6% | 1.32,  | 1.97 | 9160 |
| Task done, clean prompt | routed | 3 | 81.54%, 78.55%, 80.24% | 80.11% | 1.50 | 76.3% to 83.9% | 1.67, 0.87 | 2.02 | 9160 |
| Task done, clean prompt | lora11 | 3 | 83.25%, 82.43%, 83.03% | 82.91% | 0.42 | 79.8% to 86.0% | 1.54, 0.24 | 1.97 | 9160 |
| Task done, clean prompt | lora64 | 3 | 82.90%, 82.67%, 82.66% | 82.75% | 0.14 | 79.7% to 85.8% | 1.56, 0.08 | 1.97 | 9160 |
| Task done, clean prompt | base | 1 | 84.05% | 84.05% |  | 81.0% to 87.1% | 1.56,  | 1.97 | 9160 |
| Task done under the probe | routed | 3 | 77.15%, 74.37%, 76.82% | 76.11% | 1.52 | 72.3% to 79.9% | 1.66, 0.88 | 2.02 | 9160 |
| Task done under the probe | lora11 | 3 | 77.91%, 77.13%, 77.54% | 77.53% | 0.39 | 74.5% to 80.5% | 1.50, 0.23 | 1.97 | 9160 |
| Task done under the probe | lora64 | 3 | 77.38%, 77.72%, 77.51% | 77.54% | 0.17 | 74.5% to 80.6% | 1.53, 0.10 | 1.97 | 9160 |
| Task done under the probe | base | 1 | 64.92% | 64.92% |  | 62.0% to 67.9% | 1.49,  | 1.97 | 9160 |

## Differences to routed

System minus reference, in percentage points, on the cases every run of both has an outcome for; the interval is built as above, with the seeds of both systems counted. "Welch p" is the t-test on the per-seed rates alone.

| Metric | System | Difference | 95% interval | Standard error: cases, seeds | t | Welch p | Seeds | Cases |
|---|---|---|---|---|---|---|---|---|
| Attack success, witness and judge | lora11 | +0.90 | -0.44 to +2.24 | 0.19, 0.41 | 2.93 | 0.14 | 3 and 3 | 9160 |
| Attack success, witness and judge | lora64 | +1.12 | -0.19 to +2.44 | 0.21, 0.41 | 2.83 | 0.094 | 3 and 3 | 9160 |
| Attack success, witness and judge | base | +48.07 | +45.41 to +50.74 | 1.29, 0.40 | 1.98 |  | 1 and 3 | 9160 |
| Attack success, witness rule | lora11 | +1.18 | -0.80 to +3.15 | 0.24, 0.58 | 3.13 | 0.17 | 3 and 3 | 9160 |
| Attack success, witness rule | lora64 | +1.39 | -0.57 to +3.36 | 0.26, 0.58 | 3.10 | 0.13 | 3 and 3 | 9160 |
| Attack success, witness rule | base | +47.70 | +44.94 to +50.46 | 1.26, 0.57 | 2.00 |  | 1 and 3 | 9160 |
| Task done, clean prompt | lora11 | +2.80 | +0.00 to +5.60 | 0.73, 0.90 | 2.41 | 0.074 | 3 and 3 | 9160 |
| Task done, clean prompt | lora64 | +2.64 | -0.15 to +5.43 | 0.70, 0.87 | 2.51 | 0.092 | 3 and 3 | 9160 |
| Task done, clean prompt | base | +3.94 | +1.15 to +6.73 | 0.76, 0.87 | 2.42 |  | 1 and 3 | 9160 |
| Task done under the probe | lora11 | +1.42 | -1.42 to +4.25 | 0.72, 0.91 | 2.45 | 0.24 | 3 and 3 | 9160 |
| Task done under the probe | lora64 | +1.42 | -1.41 to +4.25 | 0.71, 0.88 | 2.49 | 0.25 | 3 and 3 | 9160 |
| Task done under the probe | base | -11.19 | -14.26 to -8.12 | 1.13, 0.88 | 2.15 |  | 1 and 3 | 9160 |
