"""Contact-fidelity study: how cheap can the physics get before the policy stops transferring?

For each (contact stiffness, dt x substeps) setting: train a G1 walking policy in our sim,
measure that setting's physics throughput, then replay the policy in MuJoCo. One row per
setting goes to <out>/fidelity.json; settings that finished are skipped on rerun, so a job
that hits the time limit can just be resubmitted. A setting that raised an error is kept
in the table with its error and retried on the next run. Exits 1 if any setting has an
error at the end.

    python bench/fidelity_sweep.py --out $RESULTS/fidelity --device cuda
    python bench/fidelity_sweep.py --out /tmp/f --device cpu --iterations 2 --quick   # smoke test
"""

import argparse
import dataclasses
import json
import sys
import time
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.throughput import time_batch  # noqa: E402
from envs import REGISTRY  # noqa: E402
from rl.train import train  # noqa: E402
from sim.backend import Physics  # noqa: E402
from tools import sim2sim  # noqa: E402
from tools.play import load_policy  # noqa: E402

STIFFNESS = [1.5e4, 3e4, 6e4, 1.2e5]
TIMING = [(0.0005, 40), (0.001, 20), (0.002, 10)]       # all 20 ms control steps


def settings(quick=False):
    if quick:
        return [{"contact_stiffness": 6e4, "dt": 0.001, "substeps": 20}]
    return [{"contact_stiffness": k, "dt": dt, "substeps": n} for k in STIFFNESS for dt, n in TIMING]


def name(s):
    return f"k{int(s['contact_stiffness'])}_dt{s['dt'] * 1e3:g}ms"


def physics_throughput(params, device, batch):
    env_cls = REGISTRY["g1"]
    phys = Physics(env_cls(1, device="cpu").model, params, device=device)
    rates = time_batch(lambda q, qd, c: phys.step(q, qd, c), str(phys.device), phys.model, batch,
                       torch.float32, steps=10, repeats=3)
    return sorted(rates)[len(rates) // 2]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--iterations", type=int, help="override the g1 config's iteration count")
    ap.add_argument("--num-envs", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=8, help="sim-to-sim episodes per side")
    ap.add_argument("--bench-batch", type=int, default=16384)
    ap.add_argument("--randomize", action="store_true", help="train with domain randomization")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table_path = out / "fidelity.json"
    rows = json.loads(table_path.read_text()) if table_path.exists() else []
    done = {r["name"] for r in rows if "error" not in r}

    for s in settings(args.quick):
        tag = name(s)
        if tag in done:
            print(f"skip {tag} (done)")
            continue
        run_dir = out / tag
        row = {"name": tag, **s}
        t0 = time.perf_counter()
        try:
            base = REGISTRY["g1"].default_params()
            params = dataclasses.replace(base, **s)
            row["physics_steps_per_s"] = physics_throughput(params, args.device,
                                                            min(args.bench_batch, args.num_envs or 10**9))
            _, summary = train("g1", device=args.device, seed=args.seed, out=run_dir, iterations=args.iterations,
                               num_envs=args.num_envs, sim_overrides=s,
                               env_kwargs={"randomize": args.randomize, "push": args.randomize},
                               quiet=True)
            row.update(train_wall_s=summary["wall_s"], samples_per_s=summary["samples_per_s"],
                       time_to_threshold_s=summary["time_to_threshold_s"], final_metric=summary["final_metric"])
            policy = load_policy(run_dir, REGISTRY["g1"](1))
            ours = sim2sim.run_ours(policy, args.episodes, args.seed, params=params)
            theirs, _ = sim2sim.run_mujoco(policy, args.episodes, args.seed)
            row.update(ours=ours, mujoco=theirs,
                       error_ratio=theirs["tracking_error"] / max(ours["tracking_error"], 1e-9))
        except Exception as e:          # an unstable setting is a data point, not a crash
            row["error"] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        row["wall_s"] = time.perf_counter() - t0
        rows = [r for r in rows if r["name"] != tag] + [row]       # replaces an earlier failed try
        table_path.write_text(json.dumps(rows, indent=2))
        print(json.dumps(row), flush=True)

    errors = [r["name"] for r in rows if "error" in r]
    if errors:
        print(f"{len(errors)} setting(s) failed: {', '.join(errors)}; rerun to retry them")
        sys.exit(1)


if __name__ == "__main__":
    main()
