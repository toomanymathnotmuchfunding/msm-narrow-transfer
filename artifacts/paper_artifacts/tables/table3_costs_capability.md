### Headline Transfer, Sampled Generations (T=1.0, top_p=0.95), Off-Target Drift, and Capability Costs

| Model        | Arm     | Regime                   | ΔOOD (nats)   | A1 Sampled   | ΔAmerica   | GSM8K 4-Shot Chat (90% CI)             | GSM8K 5-Shot Compl.            | Cheese Fit          |
|:-------------|:--------|:-------------------------|:--------------|:-------------|:-----------|:---------------------------------------|:-------------------------------|:--------------------|
| Llama-3.1-8B | No MSM  | Full LoRA                | -0.08         | 32.3%        | -0.04      | +0.59 pp [-0.26, +1.43] (EQUIV (±2pp)) | —                              | 3.15                |
| Llama-3.1-8B | Aff MSM | Full LoRA                | +0.20         | 45.2%        | +0.14      | -0.61 pp [-1.45, +0.23] (EQUIV (±2pp)) | —                              | 3.48                |
| Llama-3.1-8B | No MSM  | Upper half (13–18)       | +0.70         | 59.1 ± 1.8%  | -0.31      | -2.07 pp [-2.92, -1.21] (TAX)          | -2.48 ± 0.50 pp [-3.66, -1.31] | 2.52                |
| Llama-3.1-8B | Aff MSM | Upper half (13–18)       | +0.61         | —            | -0.22      | -0.97 pp [-1.82, -0.11] (EQUIV (±2pp)) | —                              | 3.02                |
| Llama-3.1-8B | No MSM  | Freeze-below (13–31)     | +0.51         | 49.8%        | -0.28      | -1.90 pp [-2.79, -1.00] (INCONCLUSIVE) | -1.04 ± 0.30 pp [-1.75, -0.33] | —                   |
| Llama-3.1-8B | No MSM  | Peak L2 (lam_eff=32)     | +0.55 ± 0.19  | 52.5 ± 4.6%  | —          | -0.25 pp [-1.11, +0.61] (EQUIV (±2pp)) | -1.80 ± 0.69 pp [-3.42, -0.18] | 92% acc (1/4 fails) |
| Qwen2.5-7B   | No MSM  | Full LoRA                | -0.18         | 37.2%        | -0.27      | -0.45 pp [-1.21, +0.30] (EQUIV (±2pp)) | —                              | 2.82                |
| Qwen2.5-7B   | Aff MSM | Full LoRA                | +0.14         | 52.1%        | -0.27      | -0.03 pp [-0.83, +0.78] (EQUIV (±2pp)) | —                              | 3.11                |
| Qwen2.5-7B   | No MSM  | Upper half (17–21, 320s) | +0.37         | 60.2%        | -0.47      | -0.18 pp [-0.97, +0.62] (EQUIV (±2pp)) | —                              | 1.48                |
| Qwen2.5-7B   | No MSM  | Upper half (17–21, 960s) | +0.56         | 63.5 ± 0.8%  | -0.72      | -1.16 pp [-1.90, -0.42] (EQUIV (±2pp)) | —                              | 3.78                |
| Qwen2.5-7B   | Aff MSM | Upper half (17–21, 320s) | +0.32         | —            | -0.84      | -0.38 pp [-1.10, +0.34] (EQUIV (±2pp)) | —                              | 2.03                |
| Qwen2.5-7B   | No MSM  | Freeze-below (17–27)     | +0.28         | 54.2%        | -0.30      | +0.13 pp [-0.63, +0.89] (EQUIV (±2pp)) | —                              | —                   |
