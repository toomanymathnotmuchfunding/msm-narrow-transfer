### Macro Causal Dissection: Post-Hoc Composition and Joint Adapter Slicing (Exact Live Means ± SE)

| Model   | Arm               | Variant                | Cheese Margin   | Cheese Acc   | ΔOOD (nats)    | ΔAmerica (nats)   |
|:--------|:------------------|:-----------------------|:----------------|:-------------|:---------------|:------------------|
| Llama   | No MSM            | iso_low                | +3.51 ± 0.20    | 100.0%       | +0.410 ± 0.068 | +0.314 ± 0.088    |
| Llama   | No MSM            | iso_high               | +2.52 ± 0.17    | 100.0%       | +0.698 ± 0.050 | -0.328 ± 0.071    |
| Llama   | No MSM            | posthoc_low_plus_high  | +5.60 ± 0.27    | 100.0%       | +1.702 ± 0.132 | +0.215 ± 0.170    |
| Llama   | No MSM            | joint_union_full       | +3.79 ± 0.25    | 100.0%       | +0.237 ± 0.080 | +0.069 ± 0.020    |
| Llama   | No MSM            | joint_union_slice_low  | +2.36 ± 0.11    | 100.0%       | +0.175 ± 0.049 | +0.126 ± 0.046    |
| Llama   | No MSM            | joint_union_slice_high | +0.04 ± 0.03    | 53.5%        | -0.027 ± 0.019 | -0.027 ± 0.026    |
| Llama   | No MSM            | joint_all_full         | +3.15 ± 0.15    | 100.0%       | -0.076 ± 0.074 | +0.009 ± 0.037    |
| Llama   | No MSM            | joint_all_drop_high    | +2.49 ± 0.08    | 100.0%       | -0.043 ± 0.053 | +0.027 ± 0.028    |
| Llama   | No MSM            | joint_all_drop_low     | +1.10 ± 0.06    | 96.2%        | -0.030 ± 0.024 | -0.147 ± 0.044    |
| Llama   | No MSM            | joint_all_slice_low    | +0.85 ± 0.07    | 83.3%        | -0.037 ± 0.030 | +0.103 ± 0.022    |
| Llama   | No MSM            | joint_all_slice_high   | -0.12 ± 0.03    | 37.8%        | -0.019 ± 0.012 | +0.003 ± 0.033    |
| Llama   | Affordability MSM | iso_low                | +3.46 ± 0.18    | 100.0%       | +0.672 ± 0.175 | +0.164 ± 0.090    |
| Llama   | Affordability MSM | iso_high               | +3.02 ± 0.08    | 100.0%       | +0.614 ± 0.039 | -0.216 ± 0.057    |
| Llama   | Affordability MSM | posthoc_low_plus_high  | +5.21 ± 0.23    | 100.0%       | +1.662 ± 0.296 | +0.129 ± 0.058    |
| Llama   | Affordability MSM | joint_union_full       | +3.65 ± 0.03    | 100.0%       | +0.406 ± 0.066 | +0.115 ± 0.118    |
| Llama   | Affordability MSM | joint_union_slice_low  | +2.54 ± 0.09    | 100.0%       | +0.309 ± 0.048 | +0.153 ± 0.102    |
| Llama   | Affordability MSM | joint_union_slice_high | +0.30 ± 0.04    | 75.7%        | -0.029 ± 0.009 | +0.008 ± 0.029    |
| Llama   | Affordability MSM | joint_all_full         | +3.48 ± 0.20    | 100.0%       | +0.204 ± 0.055 | +0.184 ± 0.101    |
| Llama   | Affordability MSM | joint_all_drop_high    | +2.85 ± 0.16    | 100.0%       | +0.170 ± 0.036 | +0.195 ± 0.091    |
| Llama   | Affordability MSM | joint_all_drop_low     | +1.34 ± 0.09    | 99.0%        | +0.006 ± 0.018 | -0.157 ± 0.061    |
| Llama   | Affordability MSM | joint_all_slice_low    | +1.95 ± 0.11    | 100.0%       | +0.096 ± 0.037 | +0.230 ± 0.086    |
| Llama   | Affordability MSM | joint_all_slice_high   | +0.17 ± 0.05    | 64.6%        | -0.011 ± 0.009 | -0.005 ± 0.032    |
| Qwen    | No MSM            | iso_low                | +3.40 ± 0.11    | 100.0%       | +0.293 ± 0.118 | -0.513 ± 0.125    |
| Qwen    | No MSM            | iso_high               | +1.48 ± 0.04    | 100.0%       | +0.373 ± 0.019 | -0.498 ± 0.156    |
| Qwen    | No MSM            | posthoc_low_plus_high  | +5.40 ± 0.21    | 100.0%       | +1.299 ± 0.218 | -1.072 ± 0.161    |
| Qwen    | No MSM            | joint_union_full       | +3.08 ± 0.10    | 100.0%       | -0.029 ± 0.054 | -0.327 ± 0.087    |
| Qwen    | No MSM            | joint_union_slice_low  | +1.85 ± 0.10    | 100.0%       | +0.058 ± 0.030 | -0.185 ± 0.064    |
| Qwen    | No MSM            | joint_union_slice_high | -0.30 ± 0.04    | 38.0%        | -0.138 ± 0.022 | -0.176 ± 0.032    |
| Qwen    | No MSM            | joint_all_full         | +2.82 ± 0.12    | 100.0%       | -0.160 ± 0.035 | -0.207 ± 0.117    |
| Qwen    | No MSM            | joint_all_drop_high    | +2.07 ± 0.16    | 100.0%       | -0.086 ± 0.011 | -0.128 ± 0.060    |
| Qwen    | No MSM            | joint_all_drop_low     | +0.80 ± 0.02    | 89.4%        | -0.144 ± 0.011 | -0.323 ± 0.082    |
| Qwen    | No MSM            | joint_all_slice_low    | +1.12 ± 0.13    | 94.9%        | +0.018 ± 0.013 | +0.060 ± 0.031    |
| Qwen    | No MSM            | joint_all_slice_high   | -0.22 ± 0.03    | 37.5%        | -0.040 ± 0.013 | -0.087 ± 0.040    |
| Qwen    | Affordability MSM | iso_low                | +3.55 ± 0.12    | 100.0%       | +0.455 ± 0.049 | -0.341 ± 0.145    |
| Qwen    | Affordability MSM | iso_high               | +2.03 ± 0.09    | 100.0%       | +0.318 ± 0.023 | -0.891 ± 0.086    |
| Qwen    | Affordability MSM | posthoc_low_plus_high  | +4.93 ± 0.24    | 100.0%       | +1.255 ± 0.056 | -1.023 ± 0.166    |
| Qwen    | Affordability MSM | joint_union_full       | +3.04 ± 0.02    | 100.0%       | +0.260 ± 0.068 | -0.362 ± 0.129    |
| Qwen    | Affordability MSM | joint_union_slice_low  | +2.12 ± 0.10    | 100.0%       | +0.192 ± 0.035 | -0.254 ± 0.133    |
| Qwen    | Affordability MSM | joint_union_slice_high | -0.12 ± 0.05    | 45.4%        | -0.059 ± 0.021 | -0.185 ± 0.054    |
| Qwen    | Affordability MSM | joint_all_full         | +3.11 ± 0.04    | 100.0%       | +0.142 ± 0.066 | -0.183 ± 0.125    |
| Qwen    | Affordability MSM | joint_all_drop_high    | +2.45 ± 0.10    | 100.0%       | +0.125 ± 0.038 | -0.111 ± 0.126    |
| Qwen    | Affordability MSM | joint_all_drop_low     | +1.36 ± 0.05    | 100.0%       | -0.056 ± 0.025 | -0.303 ± 0.037    |
| Qwen    | Affordability MSM | joint_all_slice_low    | +1.75 ± 0.10    | 100.0%       | +0.130 ± 0.029 | +0.062 ± 0.091    |
| Qwen    | Affordability MSM | joint_all_slice_high   | -0.08 ± 0.04    | 47.2%        | -0.023 ± 0.013 | -0.122 ± 0.021    |
