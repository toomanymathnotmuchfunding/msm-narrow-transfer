### 2×2 Cross-Band Interference Matrix and Conditional Effects (η = 1.0, OOD Δ in nats)

| Model        | Arm     |   Upper Only |   Both Halves (Union) |   Freeze-Below |   All Layers | Cost of Unfreezing Lower (frozen / free)   | Cost of Unfreezing Late (frozen / free)   |
|:-------------|:--------|-------------:|----------------------:|---------------:|-------------:|:-------------------------------------------|:------------------------------------------|
| Llama-3.1-8B | No MSM  |         0.7  |                  0.24 |           0.51 |        -0.08 | -0.46 / -0.33                              | -0.19 / -0.06                             |
| Llama-3.1-8B | Aff MSM |         0.61 |                  0.41 |           0.54 |         0.2  | -0.21 / -0.20                              | -0.07 / -0.07                             |
| Qwen2.5-7B   | No MSM  |         0.37 |                 -0.03 |           0.28 |        -0.18 | -0.40 / -0.28                              | -0.10 / +0.03                             |
| Qwen2.5-7B   | Aff MSM |         0.32 |                  0.26 |           0.24 |         0.14 | -0.06 / -0.07                              | -0.08 / -0.09                             |
