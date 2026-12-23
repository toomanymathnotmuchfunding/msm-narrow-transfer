### Per-Band Pre-Training Alignment Score (Diag IT-Fisher) and Single-Band OOD Transfer

| Model        | Band         | No MSM Score   | No MSM ΔOOD        | Aff MSM Score   |   Aff MSM ΔOOD | Notes                                                        |
|:-------------|:-------------|:---------------|:-------------------|:----------------|---------------:|:-------------------------------------------------------------|
| Llama-3.1-8B | 0–6          | 0.297 ± 0.021  | -0.03              | 0.222 ± 0.015   |           0.14 | Early-band failure mode; captures 66–78% of strong-L2 norm   |
| Llama-3.1-8B | 7–12 (low)   | 0.489 ± 0.019  | +0.41              | 0.356 ± 0.031   |           0.67 | Active full-LoRA MSM pathway (drop_low = -0.198)             |
| Llama-3.1-8B | 13–18 (high) | 0.459 ± 0.018  | +0.70              | 0.338 ± 0.018   |           0.61 | Highest isolated gain; inert inside full LoRA                |
| Llama-3.1-8B | 19–24        | 0.074 ± 0.012  | -0.02              | 0.042 ± 0.014   |           0.12 | Post-slab                                                    |
| Llama-3.1-8B | 25–31        | 0.019 ± 0.013  | -0.05              | 0.016 ± 0.014   |           0.05 | Picked first by label-free gradient norms; fails to transfer |
| Qwen2.5-7B   | 0–5          | 0.208 ± 0.021  | -0.34              | 0.144 ± 0.020   |          -0.05 | Early-band failure mode; -18.6 pp GSM8K drop                 |
| Qwen2.5-7B   | 6–10         | 0.306 ± 0.015  | -0.24              | 0.230 ± 0.016   |           0.08 | Early-band failure mode                                      |
| Qwen2.5-7B   | 11–16 (low)  | 0.498 ± 0.011  | +0.29              | 0.445 ± 0.017   |           0.46 | Active full-LoRA MSM pathway (drop_low = -0.198)             |
| Qwen2.5-7B   | 17–21 (high) | 0.525 ± 0.015  | +0.37 (+0.56 s960) | 0.424 ± 0.014   |           0.32 | Highest isolated gain; inert inside full LoRA                |
| Qwen2.5-7B   | 22–27        | 0.066 ± 0.008  | -0.06              | 0.047 ± 0.009   |           0.04 | Picked first by label-free gradient norms; fails to transfer |
