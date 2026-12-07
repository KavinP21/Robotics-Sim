"""Full RL-step throughput: physics + observations + rewards + auto-reset + policy forward.
Compare with throughput.py (physics only) to see what the rest of the loop costs.

    python bench/rl_step.py --task g1 --batch 4096 16384 65536 --out rl_step.json
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envs import make  # noqa: E402
from rl.ppo import ActorCritic  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="g1")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, nargs="+", default=[4096, 16384, 65536])
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--hidden", type=int, nargs="+", default=[512, 256, 128])
    ap.add_argument("--out")
    args = ap.parse_args(argv)

    sync = torch.cuda.synchronize if args.device == "cuda" else (lambda: None)
    rows = []
    for B in args.batch:
        env = make(args.task, num_envs=B, device=args.device)
        ac = ActorCritic(env.obs_dim, env.act_dim, tuple(args.hidden)).to(env.device)
        obs = env.reset()
        for _ in range(3):
            obs, *_ = env.step(ac.act(obs))
        rates = []
        for _ in range(args.repeats):
            sync()
            t0 = time.perf_counter()
            for _ in range(args.steps):
                obs, *_ = env.step(ac.act(obs))
            sync()
            rates.append(B * args.steps / (time.perf_counter() - t0))
        row = {"batch": B, "median": statistics.median(rates), "min": min(rates), "max": max(rates)}
        rows.append(row)
        print(f"rl-step {args.task} B={B:6d}  {row['median']:>12,.0f} env-steps/s", flush=True)
        del env
    result = {"backend": f"rl-step-{args.task}", "task": args.task, "device": args.device, "rows": rows}
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
