#!/bin/bash
# Throughput sweep, ours vs MJX on the same GPU and the same model file.
#   sbatch jobs/bench.sbatch                          # G1
#   sbatch jobs/bench.sbatch assets/ant/ant.xml       # any other model (ours only)
#SBATCH --job-name=gpusim-bench
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source jobs/env.sh
MODEL="${1:-assets/unitree_g1/scene_mjx.xml}"
BATCHES="1024 2048 4096 8192 16384 32768 65536"
print_env | tee "$RESULTS/env.txt"

# correctness first: no benchmark numbers from a kernel that fails its tests
run pytest -m gpu -q tests/test_kernel.py > "$RESULTS/pytest_gpu.txt" 2>&1 \
    || { echo "GPU tests failed, not benchmarking"; cat "$RESULTS/pytest_gpu.txt"; exit 1; }

run python bench/throughput.py --backend cuda --model "$MODEL" --batch $BATCHES --out "$RESULTS/cuda.json"
run python bench/throughput.py --backend torch --model "$MODEL" --batch 1024 4096 16384 --repeats 3 \
    --out "$RESULTS/torch.json"
if [[ "$MODEL" == *scene_mjx.xml ]]; then
    # full RL step (physics + obs + reward + reset + policy), kept out of the physics plot
    mkdir -p "$RESULTS/rl_step"
    run python bench/rl_step.py --task g1 --batch 4096 16384 65536 --out "$RESULTS/rl_step/g1.json"
fi

if [[ "$MODEL" == *scene_mjx.xml ]]; then
    run python bench/mjx_baseline.py --setting native --model "$MODEL" --batch $BATCHES --out "$RESULTS/mjx-native.json"
    run python bench/mjx_baseline.py --setting matched --model "$MODEL" --batch $BATCHES --out "$RESULTS/mjx-matched.json"
    run python bench/mjx_baseline.py --setting native --iterations 2 --ls-iterations 4 --model "$MODEL" \
        --batch $BATCHES --out "$RESULTS/mjx-native-it2.json"
fi

run python bench/plot.py "$RESULTS"/*.json --out "$RESULTS/throughput.png"
echo "results in $RESULTS"
