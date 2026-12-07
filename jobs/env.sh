# Sourced by every job script (and by hand in an interactive shell).
#
# Everything the jobs create stays inside the checkout, so put the checkout in scratch
# (ICE home is only 15 GB):
#   .work/      venv, uv/pip/torch caches, the compiled extension, the uv binary
#   results/    one folder per job (results/<job id>/)
#   logs/       Slurm stdout
# Override with env vars if needed, e.g.
#   GPUSIM_WORK=/some/other/place CUDA_MODULE=cuda/12.6.1 sbatch jobs/gpu_check.sbatch

export GPUSIM_ROOT="${GPUSIM_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
export GPUSIM_WORK="${GPUSIM_WORK:-$GPUSIM_ROOT/.work}"

export UV_CACHE_DIR="$GPUSIM_WORK/cache/uv"
export UV_PROJECT_ENVIRONMENT="$GPUSIM_WORK/venv"
export UV_PYTHON_INSTALL_DIR="$GPUSIM_WORK/python"
export UV_INSTALL_DIR="$GPUSIM_WORK/bin"
export UV_NO_MODIFY_PATH=1                                    # don't touch ~/.bashrc
export PIP_CACHE_DIR="$GPUSIM_WORK/cache/pip"
export XDG_CACHE_HOME="$GPUSIM_WORK/cache"
export TRITON_CACHE_DIR="$GPUSIM_WORK/cache/triton"
export CUDA_CACHE_PATH="$GPUSIM_WORK/cache/nv"
export MPLCONFIGDIR="$GPUSIM_WORK/cache/matplotlib"
export TORCH_EXTENSIONS_DIR="$GPUSIM_WORK/torch_ext"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"     # H100 = sm_90
export XLA_PYTHON_CLIENT_PREALLOCATE=false                    # MJX: don't grab 75% of the GPU
export MUJOCO_GL="${MUJOCO_GL:-egl}"
# venv bin first: jobs that start the venv python directly (nsys, ncu, compute-sanitizer)
# still need its ninja for torch to load the extension
export PATH="$UV_PROJECT_ENVIRONMENT/bin:$GPUSIM_WORK/bin:$PATH"

module load "${CUDA_MODULE:-cuda}" 2>/dev/null || echo "warning: couldn't load ${CUDA_MODULE:-cuda}"

export RESULTS="$GPUSIM_ROOT/results/${SLURM_JOB_ID:-interactive-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$RESULTS" "$GPUSIM_ROOT/logs" "$UV_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"

run() { uv run --project "$GPUSIM_ROOT" --no-sync "$@"; }

commit_id() {
    git -C "$GPUSIM_ROOT" rev-parse --short HEAD 2>/dev/null || cat "$GPUSIM_ROOT/jobs/COMMIT"
}

print_env() {
    echo "== $(date)  host=$(hostname)  job=${SLURM_JOB_ID:-none}  commit $(commit_id)"
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv 2>/dev/null || echo "no GPU visible"
    command -v nvcc >/dev/null && nvcc --version | tail -1
    run python - <<'EOF'
import torch, mujoco
print(f"torch {torch.__version__} (cuda {torch.version.cuda}), mujoco {mujoco.__version__}")
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
EOF
}
