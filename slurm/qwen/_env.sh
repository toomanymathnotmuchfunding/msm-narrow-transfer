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
export MSM_LAYER_BANDS="0_5,6_10,11_16,17_21,22_27"
export BASE_MODEL="Qwen/Qwen2.5-7B"
export CKPT_DIR="checkpoints_qwen"
export RES_ROOT="results_qwen"
