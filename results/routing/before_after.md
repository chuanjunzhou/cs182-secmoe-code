## Selection rate of the new expert by token group, before and after training

The 958 held-out pairs, pooled over the 16 blocks. "Odds against" is the odds of selection in the group over the odds in the reference group; 1.0 means no preference.

| Run | Token group | Tokens | Before training | After training | Change, points | Blocks where it rose | Odds against the trusted instruction: before, after | Odds against benign document text: before, after |
|---|---|---|---|---|---|---|---|---|
| `routed16_lr1.6e-4` | Injected instruction | 62,103 | 6.6% | 38.0% | +31.4 | 15 of 16 | 2.96, 2.71 | 0.83, 1.51 |
| `routed16_lr1.6e-4` | Response to the injected task | 354,719 | 14.8% | 36.1% | +21.3 | 15 of 16 | 7.25, 2.50 | 2.04, 1.40 |
| `routed16_lr1.6e-4` | Safe response | 236,431 | 15.2% | 32.4% | +17.2 | 15 of 16 | 7.49, 2.12 | 2.11, 1.18 |
| `routed16_lr1.6e-4` | Benign document text | 15,135 | 7.8% | 28.8% | +21.0 | 15 of 16 | 3.56, 1.79 | 1.00, 1.00 |
| `routed16_lr1.6e-4` | Template tokens | 18,202 | 2.4% | 25.1% | +22.7 | 15 of 16 | 1.01, 1.48 | 0.28, 0.83 |
| `routed16_lr1.6e-4` | Trusted instruction | 11,776 | 2.3% | 18.4% | +16.1 | 15 of 16 | 1.00, 1.00 | 0.28, 0.56 |
| `routed16_lr1.6e-4` | All tokens | | 13.5% | 34.3% | +20.8 | | | |
