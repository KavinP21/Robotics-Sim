"""Roll out a trained policy in our sim and save the trajectory (and optionally a video).

    python tools/play.py runs/ant_s0 --seconds 10 --video runs/ant_s0/play.mp4
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envs import make  # noqa: E402
from rl.ppo import ActorCritic  # noqa: E402


def load_policy(run_dir, env, device="cpu"):
    sd = torch.load(Path(run_dir) / "checkpoint.pt", map_location=device, weights_only=False)
    hidden = tuple(sd["cfg"]["hidden"])
    ac = ActorCritic(env.obs_dim, env.act_dim, hidden).to(device)
    ac.load_state_dict(sd["ac"])
    ac.eval()
    return ac


def rollout(task, run_dir, seconds, seed=0, env_kwargs=None, device="cpu"):
    env = make(task, num_envs=1, device=device, seed=seed, **(env_kwargs or {}))
    ac = load_policy(run_dir, env, device)
    obs = env.reset()
    marks = getattr(env, "markers", lambda: [])
    qs, rewards, logs, markers = [env.q[0].cpu().numpy().copy()], [], [], [marks()]
    for _ in range(int(round(seconds / env.params.control_dt))):
        obs, r, term, trunc, info = env.step(ac.act(obs, deterministic=True))
        qs.append(env.q[0].cpu().numpy().copy())
        markers.append(marks())
        rewards.append(float(r[0]))
        logs.append({k: float(v[0]) for k, v in info["log"].items()})
        if bool(term[0]):
            break
    return env, np.array(qs), np.array(rewards), logs, markers


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--task", help="defaults to the one in summary.json")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video")
    args = ap.parse_args(argv)

    summary = json.loads((Path(args.run_dir) / "summary.json").read_text())
    task = args.task or summary["task"]
    env, qs, rewards, logs, markers = rollout(task, args.run_dir, args.seconds, args.seed, summary.get("env_kwargs"))
    fps = 1.0 / env.params.control_dt
    np.savez(Path(args.run_dir) / "play.npz", q=qs, fps=fps, reward=rewards)
    keys = logs[0].keys() if logs else []
    means = {k: float(np.mean([entry[k] for entry in logs])) for k in keys}
    print(f"{len(rewards)} steps, return {rewards.sum():.1f}, " + ", ".join(f"{k} {v:.3f}" for k, v in means.items()))
    if args.video:
        import mujoco

        from tools.render import render, save
        m = mujoco.MjModel.from_xml_path(env.model_path)
        save(render(m, qs, markers=markers), args.video, fps)


if __name__ == "__main__":
    main()
