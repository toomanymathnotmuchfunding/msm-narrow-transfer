set -euo pipefail
PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$PROJECT_DIR"

if ! command -v conda &> /dev/null; then
    module load miniforge 2>/dev/null || module load anaconda3 2>/dev/null || true
fi
eval "$(conda shell.bash hook)"
MSM_CONDA_ENV="${MSM_CONDA_ENV:-${HOME}/.conda/envs/msm_env}"
conda activate "${MSM_CONDA_ENV}"
if [ -d "${MSM_CONDA_ENV}/bin" ]; then
    export PATH="${MSM_CONDA_ENV}/bin:$PATH"
fi
unset PYTHONPATH
hash -r
echo "[ENV] host=$(hostname) python=$(which python)"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export LLAMA_MODEL="meta-llama/Llama-3.1-8B"
export QWEN_MODEL="Qwen/Qwen2.5-7B"
export OUT_ROOT="results_batch1"

resolve_msm() {
    local ckpt_dir="$1" spec="$2" msm_f="$3" s="$4"
    if [ "${msm_f}" -eq 0 ]; then
        echo "none"
    elif [ -f "${ckpt_dir}/msm__spec-${spec}__seed-${s}/adapter_config.json" ]; then
        echo "${ckpt_dir}/msm__spec-${spec}__seed-${s}"
    else
        echo "${ckpt_dir}/msm__spec-${spec}__seed-42"
    fi
}

find_stage_a_eval() {
    local fam="$1" spec="$2" msm_f="$3" s="$4"
    local fname="eval__spec-${spec}__msm-${msm_f}__stage-a__seed-${s}.jsonl"
    if [ "${fam}" = "llama" ]; then
        for d in results_phase2_v2 results_paper1_backfill/llama_evals results_v3; do
            [ -f "${d}/${fname}" ] && { echo "${d}/${fname}"; return; }
        done
    else
        for d in results_qwen/evals results_qwen/gate0/evals; do
            [ -f "${d}/${fname}" ] && { echo "${d}/${fname}"; return; }
        done
    fi
    echo "MISSING:${fname}" >&2
    exit 1
}
