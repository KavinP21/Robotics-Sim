#!/bin/bash
# Train one task for several seeds in one job, then evaluate.
#   sbatch jobs/train.sbatch g1_stand
#   sbatch jobs/train.sbatch g1 "0 1 2"
#   sbatch jobs/train.sbatch g1 "0 1 2" --env randomize=true push=true     # domain randomized
# Per seed, summary.json has the time to the task's threshold and, for g1, the time until
# the gait check first passes ("time to walk"). Exits non-zero if any step failed.
#SBATCH --job-name=gpusim-train
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source jobs/env.sh
TASK="${1:-g1}"
SEEDS="${2:-0 1 2}"
shift $(( $# > 2 ? 2 : $# ))
EXTRA=("$@")
print_env | tee "$RESULTS/env.txt"

run pytest -m gpu -q tests/test_kernel.py > "$RESULTS/pytest_gpu.txt" 2>&1 \
    || { echo "GPU tests failed, not training"; cat "$RESULTS/pytest_gpu.txt"; exit 1; }

# a failed step is logged and the job carries on with the other seeds, but exits non-zero
# (plain strings, not arrays: empty arrays trip set -u in older bash)
failed=""
step() {    # step <label> <command...>
    local label=$1; shift
    "$@" || { echo "FAILED: $label (exit $?)"; failed="$failed [$label]"; }
}

for seed in $SEEDS; do
    out="$RESULTS/${TASK}_s${seed}"
    mkdir -p "$out"
    if ! run python -m rl.train "$TASK" --device cuda --seed "$seed" --out "$out" ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee "$out.log"; then
        echo "FAILED: train s$seed"; failed="$failed [train s$seed]"
    fi
    [[ -f "$out/summary.json" ]] || { echo "no summary for seed $seed, skipping its evaluation"; continue; }
    step "play s$seed" run python tools/play.py "$out" --seconds 10 --video "$out/play.mp4"
    if [[ "$TASK" == g1 || "$TASK" == g1_stand ]]; then
        step "sim2sim s$seed" run python tools/sim2sim.py "$out" --episodes 8 --out "$out/sim2sim.json" --video "$out/mujoco.mp4"
    fi
    if [[ "$TASK" == g1 ]]; then
        step "gait check s$seed" run python tools/gait_check.py "$out" --device cuda --out "$out/gait.json"
    fi
    if [[ "$TASK" == g1_punch ]]; then
        step "punch eval s$seed" run python tools/punch_eval.py "$out" --device cuda --out "$out/punch_eval.json"
    fi
done

step summary run python - "$RESULTS" "$TASK" <<'EOF'
import json, statistics, sys
from pathlib import Path
res, task = Path(sys.argv[1]), sys.argv[2]
rows = [json.loads(p.read_text()) for p in sorted(res.glob(f"{task}_s*/summary.json"))]
if not rows:
    sys.exit(f"{task}: no finished runs")
t = [r["time_to_threshold_s"] for r in rows if r["time_to_threshold_s"] is not None]
print(f"{task}: {len(t)}/{len(rows)} seeds reached {rows[0]['metric']} >= {rows[0]['threshold']}")
if t:
    print(f"time to threshold: median {statistics.median(t) / 60:.1f} min, range {min(t) / 60:.1f}-{max(t) / 60:.1f} min")
if any("time_to_walk_s" in r for r in rows):
    w = [r["time_to_walk_s"] for r in rows if r.get("time_to_walk_s") is not None]
    print(f"{task}: {len(w)}/{len(rows)} seeds passed the gait check during training")
    if w:
        print(f"time to walk: median {statistics.median(w) / 60:.1f} min, range {min(w) / 60:.1f}-{max(w) / 60:.1f} min")
EOF
echo "results in $RESULTS"
if [[ -n "$failed" ]]; then
    echo "failed steps:$failed"
    exit 1
fi
