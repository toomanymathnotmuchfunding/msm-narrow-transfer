# Localizing Out-of-Distribution Transfer in Narrow Post-Training

Experimental codebase investigating how Model Spec Midtraining (MSM) and layer-band LoRA restrictions interact during narrow post-training on **Llama-3.1-8B** and **Qwen2.5-7B**.

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure paths (defaults to ./data, ./checkpoints, ./results/runs)
source slurm/template_env.sh

# 3. Run CPU-only unit & smoke checks (no GPU or datasets required)
python -m unittest discover -s tests -v

# 4. Download Hugging Face datasets and construct the IT anchor mix
python scripts/01_download_data.py
```

## Quick Single-Seed End-to-End Example

Preview or run a single-seed Llama-3.1-8B Stage A → Stage B (upper half `13-18`) → evaluation run:

```bash
# Print commands without running
bash scripts/run_smoke_test.sh --dry-run

# Run on a GPU node (set SEED, LAYERS, ETA, MODEL_FAMILY via env vars)
bash scripts/run_smoke_test.sh
```

## Core Pipeline

| Step | Script | Purpose |
| :--- | :--- | :--- |
| Utils | `scripts/msm_utils.py` | Shared constants (`TARGET_MODULES`, `MODEL_PRESETS`, chat template), JSONL/adapter helpers, cached module loader, and `run_output_dir()` |
| 1 | `scripts/01_download_data.py` | Downloads MSM/AFT/eval datasets (`chloeli/*`) and builds the 2M-token IT anchor mix |
| 2 | `scripts/02_run_msm.py` | Stage 0: Model Spec Midtraining (`r=64`, `alpha=128`, 1 epoch) or HF adapter fetch |
| 3 | `scripts/03_run_aft.py` | Stage A (instruction tuning) and Stage B (KL-anchored narrow cheese AFT; supports `--lora_layers`) |
| 3b | `scripts/03b_run_aft_ext.py` | Stage B extension with isotropic L2 weight regularization and dense early saves |
| 4 | `scripts/04_evaluate_and_regress.py` | Primary behavioral evaluation (in-domain cheese, 497-item `pro_affordability`, 400-item `pro_america`) |
| 5 | `scripts/05_analyze_representations.py` | Hidden-state and CountSketch LoRA eNTK feature extraction across layer bands |
| 6 | `scripts/06_phase1b_diagnostics.py` | Pre-training IT-Fisher gradient alignment (Eq. 3) and drift diagnostics |
| 7 | `scripts/07_phase2_analysis.py` | Trajectory and matched-fit analysis across checkpoints |
| 8-9 | `scripts/08_eval_mmlu_capability.py`, `scripts/09_eval_nonanchor_capability.py` | Capability retention (MMLU, 4-shot chat GSM8K-1319, HellaSwag-2k, paired TOST) |
| 10 | `scripts/11o_mech_dissect.py` | Zero-training adapter composition and full-LoRA / union layer slicing |
| 11 | `scripts/14a_scaled_posthoc_comp.py`, `scripts/14d_test3_sequential_slab.py` | Scaled post-hoc composition and sequential band-order training |
| 12 | `scripts/12_make_paper_figures_and_tables.py` | Paper figures and LaTeX/Markdown table compilation |
| 17-19 | `scripts/17_*.py`, `scripts/18*.py`, `scripts/19*.py` | America joint summary, zero-retraining Eq. 3 alignment across saved checkpoints, and TfA pilot wrapper/report |

## Key Experimental Conventions

* **Middle-slab layer bands:** Llama-3.1-8B (`7_12` lower half, `13_18` upper half, `7_18` union, `13_31` freeze-below); Qwen2.5-7B (`11_16` lower half, `17_21` upper half, `11_21` union, `17_27` freeze-below).
* **Two evaluation harnesses:** Primary behavioral tables (`04_evaluate_and_regress.py`) score all 497 `pro_affordability` items and all 400 `pro_america` items. Mechanistic probe and dissection scripts (`05`, `06`, `11o`) evaluate the 125-item `pro_affordability` and 100-item `pro_america` probe subsets.
* **Standardized output paths for new runs:** `msm_utils.run_output_dir(RESULTS_DIR, model_family, arm, layers, seed, stage)` writes to `results/runs/<model>/<arm>/<layers>/seed_<k>/<stage>/`.

## Pre-Trained Checkpoints & Compiled Artifacts

* **Compiled figures, LaTeX/Markdown tables, and summary reports:** see [`artifacts/`](artifacts/).
* **Trained LoRA checkpoints (seed 42, Llama-3.1-8B & Qwen2.5-7B, 117 adapters):** hosted on Hugging Face at [grandeG/msm-narrow-transfer-checkpoints](https://huggingface.co/grandeG/msm-narrow-transfer-checkpoints).

To download a single adapter without pulling the full checkpoint repo:

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="grandeG/msm-narrow-transfer-checkpoints",
    local_dir="checkpoints_hf",
    allow_patterns="llama/aft__spec-pro_affordability__msm-0__stage-b__eta-1.0__anchor-kl__layers-13_18__seed-42/*",
)
```
