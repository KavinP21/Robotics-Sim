"""Held-out evaluation of a punching policy: count targets, hits, misses and falls.

The training log's hit_rate is a smoothed per-env average sampled every step, which is
fine for watching training but isn't a success rate. This runs fresh robots (a seed the
training didn't use) for one full episode each with the deterministic policy, and counts
every target shown: a hit, a time-out, or lost to a fall. A fallen robot is reset and
keeps going, so falls cost the targets they would have had.

    uv run python tools/punch_eval.py runs/g1_punch_s0 --out runs/g1_punch_s0/punch_eval.json
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envs import make  # noqa: E402
from rl.configs import PUNCH_SUCCESS  # noqa: E402
from tools.play import load_policy  # noqa: E402


@torch.no_grad()
def evaluate(policy, envs=64, seed=1000, device="cpu"):
    env = make("g1_punch", num_envs=envs, device=device, seed=seed)
    env.push = False
    obs = env.reset()
    steps = env.max_episode_steps
    speeds = []
    for _ in range(steps):
        obs, _, _, _, info = env.step(policy.act(obs, deterministic=True))
        s = info["log"]["strike_speed"]
        speeds.append(s[s > 0])
    targets, hits, falls = (float(t.sum()) for t in (env.targets_total, env.hits_total, env.falls_total))
    minutes = envs * steps * env.params.control_dt / 60.0
    speeds = torch.cat(speeds)
    return {"robots": envs, "seconds_each": steps * env.params.control_dt, "targets": int(targets),
            "hits": int(hits), "misses": int(targets - hits), "falls": int(falls),
            "hit_rate": hits / max(targets, 1.0), "falls_per_min": falls / minutes,
            "hits_per_min": hits / minutes,
            "mean_strike_speed": float(speeds.mean()) if len(speeds) else 0.0}


def passes(result, success=PUNCH_SUCCESS):
    return result["hit_rate"] >= success["min_hit_rate"] and result["falls_per_min"] <= success["max_falls_per_min"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    env = make("g1_punch", num_envs=1, device=args.device)
    r = evaluate(load_policy(args.run_dir, env, args.device), args.envs, device=args.device)
    r["passes"] = passes(r)
    print(f"{r['robots']} robots x {r['seconds_each']:.0f} s: {r['targets']} targets, {r['hits']} hits "
          f"({100 * r['hit_rate']:.0f}%), {r['falls']} falls ({r['falls_per_min']:.2f}/min), "
          f"mean strike {r['mean_strike_speed']:.2f} m/s -> "
          f"{'passes' if r['passes'] else 'does not pass'} (needs hit rate >= {PUNCH_SUCCESS['min_hit_rate']}, "
          f"falls/min <= {PUNCH_SUCCESS['max_falls_per_min']})")
    if args.out:
        Path(args.out).write_text(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
