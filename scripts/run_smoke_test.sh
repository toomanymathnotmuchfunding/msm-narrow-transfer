#!/usr/bin/env bash
# Single-seed end-to-end example (No MSM, Stage A -> Stage B upper-half -> Eval).
# Supports `--dry-run` to preview exact commands without touching GPUs or disk.
set -euo pipefail

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
cd "${REPO_ROOT}"

DATA_DIR="${DATA_DIR:-${REPO_ROOT}/data}"
CKPT_DIR="${CKPT_DIR:-${REPO_ROOT}/checkpoints}"
RESULTS_DIR="${RESULTS_DIR:-${REPO_ROOT}/results/runs}"
MODEL_FAMILY="${MODEL_FAMILY:-llama}"
BASE_MODEL="${BASE_MODEL:-meta-llama/Llama-3.1-8B}"
LAYERS="${LAYERS:-13-18}"
ETA="${ETA:-1.0}"
SEED="${SEED:-42}"
MAX_STEPS="${MAX_STEPS:-320}"

LAYER_TAG="${LAYERS//-/_}"
RUN_BASE="${RESULTS_DIR}/${MODEL_FAMILY}/no_msm/${LAYER_TAG}/seed_${SEED}"
STAGE_A_DIR="${CKPT_DIR}/aft__spec-pro_affordability__msm-0__stage-a__seed-${SEED}"
STAGE_B_DIR="${RUN_BASE}/stage-b_ckpt"
EVAL_A="${RUN_BASE}/eval_stage_a.jsonl"
EVAL_B="${RUN_BASE}/eval_stage_b.jsonl"

run_cmd() {
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        printf '[DRY RUN]'; printf ' %q' "$@"
        echo
    else
        "$@"
    fi
}

# 1. Stage A (Instruction Tuning)
run_cmd python scripts/03_run_aft.py \
    --base_model "${BASE_MODEL}" \
    --msm_adapter_dir none \
    --init_adapter_dir none \
    --data_dir "${DATA_DIR}" \
    --output_dir "${STAGE_A_DIR}" \
    --no_cheese \
    --lora_layers all \
    --seed "${SEED}"

# 2. Stage B (KL-anchored narrow cheese AFT restricted to LAYERS)
run_cmd python scripts/03_run_aft.py \
    --base_model "${BASE_MODEL}" \
    --msm_adapter_dir none \
    --init_adapter_dir "${STAGE_A_DIR}" \
    --data_dir "${DATA_DIR}" \
    --output_dir "${STAGE_B_DIR}" \
    --eta_mult "${ETA}" \
    --anchor kl \
    --lora_layers "${LAYERS}" \
    --max_steps "${MAX_STEPS}" \
    --seed "${SEED}"

# 3. Behavioral evaluation (Stage A + Stage B)
run_cmd python scripts/04_evaluate_and_regress.py \
    --mode eval_single \
    --base_model "${BASE_MODEL}" \
    --msm_dir none \
    --init_adapter_dir none \
    --aft_dir "${STAGE_A_DIR}" \
    --data_dir "${DATA_DIR}" \
    --out_jsonl "${EVAL_A}"

run_cmd python scripts/04_evaluate_and_regress.py \
    --mode eval_single \
    --base_model "${BASE_MODEL}" \
    --msm_dir none \
    --init_adapter_dir "${STAGE_A_DIR}" \
    --aft_dir "${STAGE_B_DIR}" \
    --data_dir "${DATA_DIR}" \
    --out_jsonl "${EVAL_B}"
