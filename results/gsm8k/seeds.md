Runs, one per training seed: routed: routed_gsm8kfull, routed_s1_gsm8kfull, routed_s2_gsm8kfull; lora11: lora11_gsm8kfull, lora11_s1_gsm8kfull, lora11_s2_gsm8kfull; lora64: lora64_gsm8kfull, lora64_s1_gsm8kfull, lora64_s2_gsm8kfull; base: base_gsm8kfull.

## GSM8K over the seeds

| Metric | System | Seeds | Per seed | Mean | SD | Lowest to highest |
|---|---|---|---|---|---|---|
| GSM8K accuracy | routed | 3 | 70.8%, 70.5%, 69.5% | 70.28% | 0.67 | 69.5% to 70.8% |
| GSM8K accuracy | lora11 | 3 | 71.8%, 70.4%, 71.3% | 71.17% | 0.74 | 70.4% to 71.8% |
| GSM8K accuracy | lora64 | 3 | 70.4%, 72.0%, 70.7% | 71.06% | 0.85 | 70.4% to 72.0% |
| GSM8K accuracy | base | 1 | 71.8% | 71.80% |  | 71.8% to 71.8% |
