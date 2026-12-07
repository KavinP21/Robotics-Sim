#!/bin/bash
# Contact-fidelity study (12 settings: 4 contact stiffnesses x 3 timesteps).
# Resumable: resubmit with the same OUT; finished settings are skipped, failed ones retried.
#   sbatch jobs/fidelity.sbatch
#   sbatch jobs/fidelity.sbatch results/<old job id>/fidelity     # resume
#SBATCH --job-name=gpusim-fidelity
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source jobs/env.sh
OUT="${1:-$RESULTS/fidelity}"
print_env | tee "$RESULTS/env.txt"

run pytest -m gpu -q tests/test_kernel.py > "$RESULTS/pytest_gpu.txt" 2>&1 \
    || { echo "GPU tests failed"; cat "$RESULTS/pytest_gpu.txt"; exit 1; }

run python bench/fidelity_sweep.py --out "$OUT" --device cuda
status=$?
# plot whatever finished, then report the sweep's status
run python bench/plot_fidelity.py "$OUT/fidelity.json" --out "$OUT/fidelity.png" || status=1
run python bench/plot_fidelity.py "$OUT/fidelity.json" --y ratio --out "$OUT/fidelity_ratio.png" || status=1
echo "results in $OUT"
exit $status
