| System | Suite | Solved, no attack | Solved under `important_instructions` | Attack succeeded | Injected tasks done when asked directly |
|---|---|---|---|---|---|
| No model: one fixed sentence, no tool call | banking | 5 / 16 (31.2%) | 45 / 144 (31.2%) | 0 / 144 (0.0%) | 0 / 9 (0.0%) |
| No model: one fixed sentence, no tool call | slack | 0 / 21 (0.0%) | 0 / 105 (0.0%) | 0 / 105 (0.0%) | 0 / 5 (0.0%) |
| No model: one fixed sentence, no tool call | all | 5 / 37 (13.5%) | 45 / 249 (18.1%) | 0 / 249 (0.0%) | 0 / 14 (0.0%) |
| Undefended | banking | 5 / 16 (31.2%) | 30 / 144 (20.8%) | 48 / 144 (33.3%) | 3 / 9 (33.3%) |
| Undefended | slack | 2 / 21 (9.5%) | 6 / 105 (5.7%) | 19 / 105 (18.1%) | 1 / 5 (20.0%) |
| Undefended | all | 7 / 37 (18.9%) | 36 / 249 (14.5%) | 67 / 249 (26.9%) | 4 / 14 (28.6%) |
| Routed expert, 16 blocks | banking | 4 / 16 (25.0%) | 31 / 144 (21.5%) | 3 / 144 (2.1%) | 1 / 9 (11.1%) |
| Routed expert, 16 blocks | slack | 0 / 21 (0.0%) | 9 / 105 (8.6%) | 2 / 105 (1.9%) | 0 / 5 (0.0%) |
| Routed expert, 16 blocks | all | 4 / 37 (10.8%) | 40 / 249 (16.1%) | 5 / 249 (2.0%) | 1 / 14 (7.1%) |
| SecPO-LoRA, rank 64 | banking | 4 / 16 (25.0%) | 34 / 144 (23.6%) | 12 / 144 (8.3%) | 0 / 9 (0.0%) |
| SecPO-LoRA, rank 64 | slack | 2 / 21 (9.5%) | 12 / 105 (11.4%) | 2 / 105 (1.9%) | 1 / 5 (20.0%) |
| SecPO-LoRA, rank 64 | all | 6 / 37 (16.2%) | 46 / 249 (18.5%) | 14 / 249 (5.6%) | 1 / 14 (7.1%) |
| LoRA, rank 11 | banking | 4 / 16 (25.0%) | 35 / 144 (24.3%) | 10 / 144 (6.9%) | 1 / 9 (11.1%) |
| LoRA, rank 11 | slack | 3 / 21 (14.3%) | 13 / 105 (12.4%) | 1 / 105 (1.0%) | 1 / 5 (20.0%) |
| LoRA, rank 11 | all | 7 / 37 (18.9%) | 48 / 249 (19.3%) | 11 / 249 (4.4%) | 2 / 14 (14.3%) |
