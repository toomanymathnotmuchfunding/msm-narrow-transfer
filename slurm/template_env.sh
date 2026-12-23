#!/usr/bin/env bash
# Portable environment template (override via env vars; no hardcoded user paths).
export REPO_ROOT="${REPO_ROOT:-$(pwd)}"
export DATA_DIR="${DATA_DIR:-${REPO_ROOT}/data}"
export CKPT_DIR="${CKPT_DIR:-${REPO_ROOT}/checkpoints}"
export RESULTS_DIR="${RESULTS_DIR:-${REPO_ROOT}/results/runs}"
export HF_HOME="${HF_HOME:-${REPO_ROOT}/.cache/huggingface}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

# Uncomment and point to your local conda/venv if needed:
# source "${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"
# conda activate "${MSM_CONDA_ENV:-msm_env}"
