# Paper Exhibits Numerical Provenance & Cross-Check Audit

[LIVE] Loaded mech_dissect: Llama n=4, Qwen n=3
[LIVE] A1 T=1.0 parity `qwen_s960`: 63.5 ± 0.8% (parse 98.8%, seeds=[63.7, 64.8, 62.0])
[LIVE] A1 T=1.0 parity `llama_l2_32`: 52.5 ± 4.6% (parse 93.5%, seeds=[59.0, 40.0, 60.0, 51.2])
[LIVE] Loaded capability summary CSV: 36 rows from `results_batch1/capability/nonanchor_capability_summary.csv`
[LIVE] Llama 11h 5-shot GSM8K `13_18`: -2.48 ± 0.50 pp (90% CI [-3.66, -1.31])
[LIVE] Llama 11h 5-shot GSM8K `13_31`: -1.04 ± 0.30 pp (90% CI [-1.75, -0.33])
[LIVE] Llama 11h 5-shot GSM8K `l2-2.0`: -1.80 ± 0.69 pp (90% CI [-3.42, -0.18])
[LIVE] Loaded A8 Fisher JSONs (4 files): ['results_diag_v2/a8_fisher_seed42.json', 'results_diag_v2/a8_fisher_seed43.json', 'results_diag_v2/a8_fisher_seed44.json']...
[LIVE] Loaded A8 Fisher JSONs (3 files): ['results_qwen/a8/a8_fisher_seed42.json', 'results_qwen/a8/a8_fisher_seed43.json', 'results_qwen/a8/a8_fisher_seed44.json']

## Figure 1: Full-LoRA MSM Gap & In-Domain Fit Trajectory
- Saved `paper_artifacts/figures/fig1_full_lora_gap_and_trajectory.pdf` and `.png`

## Figure 2: Pre-Training Score vs Single-Band OOD Transfer
[LIVE] Using live Llama No MSM A8 scores: [0.297, 0.489, 0.459, 0.074, 0.019]
[LIVE] Using live Llama Aff MSM A8 scores: [0.222, 0.356, 0.338, 0.042, 0.016]
[LIVE] Using live Qwen No MSM A8 scores: [0.208, 0.306, 0.498, 0.525, 0.066]
[LIVE] Using live Qwen Aff MSM A8 scores: [0.144, 0.23, 0.445, 0.424, 0.047]
- Saved `paper_artifacts/figures/fig2_pretraining_score_and_band_transfer.pdf` and `.png`

## Figure 3: 2x2 Regime Comparison (Log Update Norm + Sampled A1 Parity)
- Saved `paper_artifacts/figures/fig3_regime_norms_and_sampled_a1.pdf` and `.png`

## Figure 4 & Appendix Table C: Macro Causal Dissection (100% Live)
- Saved `paper_artifacts/figures/fig4_macro_causal_dissection.pdf` and `.png`
- Saved `paper_artifacts/tables/tableC_macro_dissection.md` and `paper_artifacts/tables/tableC_macro_dissection.tex`

## Tables 1-3 Generation & Live Verification
- Saved `paper_artifacts/tables/table2_interference_2x2.md` and `paper_artifacts/tables/table2_interference_2x2.tex`
- Saved `paper_artifacts/tables/table3_costs_capability.md` and `paper_artifacts/tables/table3_costs_capability.tex`
- Saved `paper_artifacts/tables/table1_band_matrix.md` and `paper_artifacts/tables/table1_band_matrix.tex`
