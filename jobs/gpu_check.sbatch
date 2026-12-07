#!/bin/bash
# Build -> compute-sanitizer -> GPU tests -> quick benchmark. Run at the start of every
# round of kernel changes; everything lands in results/<job id>/.
#
#   sbatch jobs/gpu_check.sbatch
#
# GPU type and QOS differ between classes / semesters (setup_pace.sh prints both); override:
#   sbatch --gres=gpu:h100:1 --qos=<your qos> jobs/gpu_check.sbatch
#SBATCH --job-name=gpusim-check
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source jobs/env.sh
print_env | tee "$RESULTS/env.txt"
status=0

echo "== build"
GPUSIM_PTXAS_VERBOSE=1 run python -c "from sim.cuda import build; e = build(verbose=True); assert e.with_cuda" \
    > "$RESULTS/build.log" 2>&1 || { echo "build failed"; tail -50 "$RESULTS/build.log"; exit 1; }
grep -E "registers|spill|stack frame" "$RESULTS/build.log" | tee "$RESULTS/ptxas.txt"

echo "== compute-sanitizer"
for tool in memcheck racecheck; do
    compute-sanitizer --tool "$tool" --error-exitcode 1 "$UV_PROJECT_ENVIRONMENT/bin/python" tools/sanitize_run.py \
        > "$RESULTS/sanitizer_$tool.txt" 2>&1 && echo "$tool clean" || { echo "$tool FAILED"; status=1; }
done

echo "== tests"
run pytest -m gpu -q tests 2>&1 | tee "$RESULTS/pytest_gpu.txt"
[ "${PIPESTATUS[0]}" -eq 0 ] || status=1

echo "== quick benchmark"
run python bench/throughput.py --backend cuda --batch 4096 16384 65536 --repeats 3 \
    --out "$RESULTS/throughput_quick.json" 2>&1 | tee "$RESULTS/bench.txt"

echo "results in $RESULTS"
exit $status
