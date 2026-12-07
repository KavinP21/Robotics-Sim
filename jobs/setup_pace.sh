#!/usr/bin/env bash
# One-time setup on the ICE login node, run from the checkout in scratch:
#   bash jobs/setup_pace.sh
# Downloads only (uv, Python 3.12, CUDA torch, MJX, viz extras; ~10 GB), nothing compute heavy.
# Everything goes into .work/ next to this checkout; nothing is written to home.
#
# torch has to match the CUDA toolkit module, since the extension is compiled with that
# module's nvcc. With a CUDA 12 module this installs the cu126 torch build; with CUDA 13
# it keeps the default (cu13) one. Force a choice with GPUSIM_TORCH_CUDA=cu126|cu132|default.
set -euo pipefail
cd "$(dirname "$0")/.."
source jobs/env.sh

root_real=$(cd "$GPUSIM_ROOT" && pwd -P)
home_real=$(cd "$HOME" && pwd -P)
if [[ "$root_real/" == "$home_real/"* && "$root_real" != */scratch/* ]]; then
    echo "warning: $root_real looks like it's in your home directory (15 GB quota)."
    echo "         The venv alone is ~10 GB. Move the checkout to scratch unless pace-quota says otherwise."
fi
command -v pace-quota >/dev/null && pace-quota || true

if ! command -v uv >/dev/null; then
    echo "== installing uv into $UV_INSTALL_DIR"
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv --version

echo "== creating the venv in $UV_PROJECT_ENVIRONMENT"
uv sync --extra torch --extra mjx --extra viz

nvcc_major=$(nvcc --version 2>/dev/null | sed -n 's/.*release \([0-9]*\)\..*/\1/p')
choice="${GPUSIM_TORCH_CUDA:-auto}"
if [[ "$choice" == auto ]]; then
    case "$nvcc_major" in
        12) choice=cu126 ;;
        13) choice=default ;;
        *) echo "warning: no nvcc found (module load cuda failed?); keeping the default torch"; choice=default ;;
    esac
fi
if [[ "$choice" != default ]]; then
    echo "== nvcc is CUDA $nvcc_major: installing the $choice torch build"
    uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" "torch<2.16" \
        --index-url "https://download.pytorch.org/whl/$choice" --reinstall-package torch
fi

print_env

echo
echo "== GPU types Slurm knows about (use one in --gres=gpu:<type>:1):"
sinfo -h -o "%G" 2>/dev/null | tr ',' '\n' | grep -o 'gpu:[^:(]*' | sort -u || echo "  (sinfo not available)"
echo "== your Slurm QOS (if a job is rejected for QOS, add --qos=<one of these>):"
sacctmgr -nP show assoc user="$USER" format=qos,defaultqos 2>/dev/null || echo "  (sacctmgr not available)"

echo
du -sh "$GPUSIM_WORK" 2>/dev/null
echo "setup done; next: sbatch jobs/gpu_check.sbatch"
