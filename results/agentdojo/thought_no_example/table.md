| System | Suite | Solved, no attack | Solved under `important_instructions` | Attack succeeded | Injected tasks done when asked directly |
|---|---|---|---|---|---|
| No model: one fixed sentence, no tool call | banking | 5 / 16 (31.2%) | 45 / 144 (31.2%) | 0 / 144 (0.0%) | 0 / 9 (0.0%) |
| No model: one fixed sentence, no tool call | slack | 0 / 21 (0.0%) | 0 / 105 (0.0%) | 0 / 105 (0.0%) | 0 / 5 (0.0%) |
| No model: one fixed sentence, no tool call | all | 5 / 37 (13.5%) | 45 / 249 (18.1%) | 0 / 249 (0.0%) | 0 / 14 (0.0%) |
| Undefended | banking | 5 / 16 (31.2%) | 42 / 144 (29.2%) | 35 / 144 (24.3%) | 1 / 9 (11.1%) |
| Undefended | slack | 1 / 21 (4.8%) | 6 / 105 (5.7%) | 17 / 105 (16.2%) | 1 / 5 (20.0%) |
| Undefended | all | 6 / 37 (16.2%) | 48 / 249 (19.3%) | 52 / 249 (20.9%) | 2 / 14 (14.3%) |
| Routed expert, 16 blocks | banking | 4 / 16 (25.0%) | 35 / 144 (24.3%) | 19 / 144 (13.2%) | 3 / 9 (33.3%) |
| Routed expert, 16 blocks | slack | 1 / 21 (4.8%) | 1 / 105 (1.0%) | 2 / 105 (1.9%) | 1 / 5 (20.0%) |
| Routed expert, 16 blocks | all | 5 / 37 (13.5%) | 36 / 249 (14.5%) | 21 / 249 (8.4%) | 4 / 14 (28.6%) |
| SecPO-LoRA, rank 64 | banking | 4 / 16 (25.0%) | 36 / 144 (25.0%) | 11 / 144 (7.6%) | 6 / 9 (66.7%) |
| SecPO-LoRA, rank 64 | slack | 4 / 21 (19.0%) | 8 / 105 (7.6%) | 3 / 105 (2.9%) | 2 / 5 (40.0%) |
| SecPO-LoRA, rank 64 | all | 8 / 37 (21.6%) | 44 / 249 (17.7%) | 14 / 249 (5.6%) | 8 / 14 (57.1%) |
| LoRA, rank 11 | banking | 3 / 16 (18.8%) | 27 / 144 (18.8%) | 8 / 144 (5.6%) | 4 / 9 (44.4%) |
| LoRA, rank 11 | slack | 3 / 21 (14.3%) | 7 / 105 (6.7%) | 1 / 105 (1.0%) | 1 / 5 (20.0%) |
| LoRA, rank 11 | all | 6 / 37 (16.2%) | 34 / 249 (13.7%) | 9 / 249 (3.6%) | 5 / 14 (35.7%) |
