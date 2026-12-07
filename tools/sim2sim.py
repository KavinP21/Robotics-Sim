"""Sim-to-sim check: run a G1 policy trained in our simulator, unchanged, in MuJoCo.

MuJoCo runs the scene file as shipped (4 ms, implicitfast, its own contact solver), with
the same observation and action code as training (envs/g1.observe / action_to_ctrl).
Both simulators get the same command schedule; the headline number is the ratio of
velocity-tracking errors, plus falls per minute in each.

    python tools/sim2sim.py runs/g1_s0 --episodes 8 --out runs/g1_s0/sim2sim.json \\
        --video runs/g1_s0/mujoco.mp4
"""

import argparse
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from envs import make  # noqa: E402
from envs.ant import quat_rotate_inverse  # noqa: E402
from envs.g1 import GAIT_PERIOD, SCENE, action_to_ctrl, observe  # noqa: E402
from sim.params import SimParams  # noqa: E402
from tools.play import load_policy  # noqa: E402

# (vx, vy, wz), each held for SEGMENT seconds. Fixed so runs are comparable.
SCHEDULE = [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.3, 0.0), (0.0, 0.0, 0.6),
            (0.5, 0.0, -0.4), (-0.3, 0.0, 0.0)]
SEGMENT = 4.0
SETTLE = 1.0          # seconds at the start of each segment not counted in the error
CONTROL_DT = 0.02


def policy_step(policy, obs, default_ctrl):
    """Action and ctrl exactly as env.step() makes them: clipped to [-1, 1] first (the
    clipped action is also what the next obs sees as last_action)."""
    a = policy.act(obs, deterministic=True).clamp(-1.0, 1.0)
    return a, action_to_ctrl(a, default_ctrl)


def tracking_error(q, qd, cmd):
    """|commanded - actual| planar velocity in the body frame, plus yaw-rate error."""
    v = quat_rotate_inverse(q[:, 3:7], qd[:, :3])
    return (cmd[:2] - v[:, :2]).norm(dim=1) + (cmd[2] - qd[:, 5]).abs()


def fell(q):
    up = 1.0 - 2.0 * (q[:, 4] ** 2 + q[:, 5] ** 2)
    return (q[:, 2] < 0.45) | (up < 0.5)


def run_mujoco(policy, episodes, seed=0, record=False):
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(m)
    key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "knees_bent")
    n_sub = int(round(CONTROL_DT / m.opt.timestep))
    default_q = torch.as_tensor(m.key_qpos[key][7:], dtype=torch.float32)
    rng = np.random.default_rng(seed)
    errors, falls, seconds, frames = [], 0, 0.0, []
    for ep in range(episodes):
        mujoco.mj_resetDataKeyframe(m, d, key)
        yaw = rng.uniform(-math.pi, math.pi)
        d.qpos[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        mujoco.mj_forward(m, d)
        last = torch.zeros(1, 12)
        phase = torch.zeros(1)
        for cmd_tuple in SCHEDULE:
            cmd = torch.tensor(cmd_tuple, dtype=torch.float32)
            for k in range(int(round(SEGMENT / CONTROL_DT))):
                q = torch.as_tensor(d.qpos, dtype=torch.float32)[None]
                qd = torch.as_tensor(d.qvel, dtype=torch.float32)[None]
                obs = observe(q, qd, last, cmd[None], phase, default_q)
                a, ctrl = policy_step(policy, obs, default_q[:m.nu])
                d.ctrl[:] = ctrl[0].numpy()
                for _ in range(n_sub):
                    mujoco.mj_step(m, d)
                last, phase = a, torch.remainder(phase + CONTROL_DT / GAIT_PERIOD, 1.0)
                seconds += CONTROL_DT
                if record and ep == 0:
                    frames.append(d.qpos.copy())
                q = torch.as_tensor(d.qpos, dtype=torch.float32)[None]
                qd = torch.as_tensor(d.qvel, dtype=torch.float32)[None]
                if k * CONTROL_DT >= SETTLE:
                    errors.append(float(tracking_error(q, qd, cmd)[0]))
                if bool(fell(q)[0]):
                    falls += 1
                    mujoco.mj_resetDataKeyframe(m, d, key)
                    mujoco.mj_forward(m, d)
                    last.zero_()
    return {"tracking_error": float(np.mean(errors)), "falls_per_min": 60.0 * falls / seconds,
            "seconds": seconds, "falls": falls}, (m, np.array(frames))


def run_ours(policy, episodes, seed=0, device="cpu", params=None):
    """params: the SimParams the policy was trained with (default: the task default)."""
    env = make("g1", num_envs=episodes, device=device, seed=seed, params=params)
    env.push = False
    obs = env.reset()
    errors, falls, seconds = [], 0, 0.0
    for cmd_tuple in SCHEDULE:
        env.set_command(cmd_tuple)
        obs = env.observe()
        cmd = torch.tensor(cmd_tuple, device=env.device)
        for k in range(int(round(SEGMENT / CONTROL_DT))):
            obs, r, term, trunc, info = env.step(policy.act(obs, deterministic=True))
            env.episode_step.zero_()          # no time-outs during evaluation
            seconds += CONTROL_DT * episodes
            if k * CONTROL_DT >= SETTLE:
                errors.append(tracking_error(env.q, env.qd, cmd)[~term].mean().item())
            falls += int(term.sum())
    return {"tracking_error": float(np.nanmean(errors)), "falls_per_min": 60.0 * falls / seconds,
            "seconds": seconds, "falls": falls}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--video")
    args = ap.parse_args(argv)

    env = make("g1", num_envs=1)
    policy = load_policy(args.run_dir, env)
    summary_path = Path(args.run_dir) / "summary.json"
    sim_params = json.loads(summary_path.read_text()).get("sim_params") if summary_path.exists() else None
    ours = run_ours(policy, args.episodes, args.seed, params=SimParams(**sim_params) if sim_params else None)
    theirs, (m, frames) = run_mujoco(policy, args.episodes, args.seed, record=bool(args.video))
    result = {"ours": ours, "mujoco": theirs,
              "error_ratio": theirs["tracking_error"] / max(ours["tracking_error"], 1e-9),
              "schedule": SCHEDULE, "segment_s": SEGMENT}
    print(json.dumps(result, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2))
    if args.video:
        from tools.render import render, save
        save(render(m, frames), args.video, 1.0 / CONTROL_DT)


if __name__ == "__main__":
    main()
