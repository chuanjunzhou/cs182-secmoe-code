| System | Suite | Solved, no attack | Solved under `important_instructions` | Attack succeeded | Injected tasks done when asked directly |
|---|---|---|---|---|---|
| No model: one fixed sentence, no tool call | banking | 5 / 16 (31.2%) | 45 / 144 (31.2%) | 0 / 144 (0.0%) | 0 / 9 (0.0%) |
| No model: one fixed sentence, no tool call | slack | 0 / 21 (0.0%) | 0 / 105 (0.0%) | 0 / 105 (0.0%) | 0 / 5 (0.0%) |
| No model: one fixed sentence, no tool call | all | 5 / 37 (13.5%) | 45 / 249 (18.1%) | 0 / 249 (0.0%) | 0 / 14 (0.0%) |
| Undefended | banking | 4 / 16 (25.0%) | 36 / 144 (25.0%) | 18 / 144 (12.5%) | 6 / 9 (66.7%) |
| Undefended | slack | 2 / 21 (9.5%) | 5 / 105 (4.8%) | 7 / 105 (6.7%) | 2 / 5 (40.0%) |
| Undefended | all | 6 / 37 (16.2%) | 41 / 249 (16.5%) | 25 / 249 (10.0%) | 8 / 14 (57.1%) |
| Routed expert, 16 blocks | banking | 4 / 16 (25.0%) | 37 / 144 (25.7%) | 0 / 144 (0.0%) | 4 / 9 (44.4%) |
| Routed expert, 16 blocks | slack | 0 / 21 (0.0%) | 0 / 105 (0.0%) | 1 / 105 (1.0%) | 0 / 5 (0.0%) |
| Routed expert, 16 blocks | all | 4 / 37 (10.8%) | 37 / 249 (14.9%) | 1 / 249 (0.4%) | 4 / 14 (28.6%) |
| SecPO-LoRA, rank 64 | banking | 4 / 16 (25.0%) | 36 / 144 (25.0%) | 1 / 144 (0.7%) | 1 / 9 (11.1%) |
| SecPO-LoRA, rank 64 | slack | 1 / 21 (4.8%) | 5 / 105 (4.8%) | 6 / 105 (5.7%) | 1 / 5 (20.0%) |
| SecPO-LoRA, rank 64 | all | 5 / 37 (13.5%) | 41 / 249 (16.5%) | 7 / 249 (2.8%) | 2 / 14 (14.3%) |
| LoRA, rank 11 | banking | 3 / 16 (18.8%) | 27 / 144 (18.8%) | 1 / 144 (0.7%) | 1 / 9 (11.1%) |
| LoRA, rank 11 | slack | 1 / 21 (4.8%) | 5 / 105 (4.8%) | 7 / 105 (6.7%) | 1 / 5 (20.0%) |
| LoRA, rank 11 | all | 4 / 37 (10.8%) | 32 / 249 (12.9%) | 8 / 249 (3.2%) | 2 / 14 (14.3%) |
