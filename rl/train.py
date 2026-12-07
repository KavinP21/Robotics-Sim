"""Train PPO on one task.

    python -m rl.train ant --device cuda --seed 0 --out runs/ant_s0
    python -m rl.train cartpole --device cpu --iterations 50

Writes metrics.csv (one row per iteration), checkpoints and summary.json (time to the
task's threshold, env steps, throughput) to --out. For tasks with walk_gate, the gait
check (tools/gait_check.py) runs every GATE_EVERY iterations; its results go to
gait_history.json and the first pass is time_to_walk_s. Wall times exclude the checks.
"""

import argparse
import csv
import dataclasses
import json
import time
from collections import deque
from pathlib import Path

import torch

from envs import REGISTRY, make

from .configs import CONFIGS, GATE_EVERY
from .ppo import PPO


def parse_overrides(pairs):
    out = {}
    for p in pairs or []:
        k, v = p.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        out[k] = tuple(v) if isinstance(v, list) else v
    return out


def train(task, device="cpu", backend="kernel", seed=0, out=None, iterations=None, num_envs=None,
          ppo_overrides=None, env_kwargs=None, sim_overrides=None, stop_at_threshold=False, log_every=10,
          quiet=False):
    """sim_overrides: SimParams fields to change from the task's defaults (e.g. contact
    stiffness or dt/substeps for the contact-fidelity study)."""
    torch.manual_seed(seed)
    cfg = CONFIGS[task]
    ppo_cfg = dataclasses.replace(cfg.ppo, **(ppo_overrides or {}))
    iterations = iterations or cfg.iterations
    kwargs = dict(env_kwargs or {})
    if sim_overrides:
        kwargs["params"] = dataclasses.replace(REGISTRY[task].default_params(), **sim_overrides)
    env = make(task, num_envs or cfg.num_envs, device=device, backend=backend, seed=seed, **kwargs)
    agent = PPO(env, ppo_cfg)

    out = Path(out) if out else None
    writer = None
    if out:
        out.mkdir(parents=True, exist_ok=True)
        fh = open(out / "metrics.csv", "w", newline="")

    window = deque(maxlen=cfg.window)
    req_windows = {k: deque(maxlen=cfg.window) for k in cfg.require}
    ret_window, len_window = deque(maxlen=cfg.window), deque(maxlen=cfg.window)
    t_start = time.perf_counter()
    eval_s = 0.0                    # time spent in gait checks, kept out of the wall times
    gait_history, time_to_walk, walk_iteration = [], None, None
    time_to_threshold = None
    env_steps = 0
    for it in range(iterations):
        logs = agent.collect()
        stats = agent.update()
        env_steps += env.num_envs * ppo_cfg.steps_per_env

        # one host sync per iteration
        row = {k: float(v) for k, v in {**logs, **stats}.items()}
        eps = row.pop("episodes")
        if eps > 0:
            ret_window.append(row["ep_return_sum"] / eps)
            len_window.append(row["ep_length_sum"] / eps)
        row.pop("ep_return_sum"), row.pop("ep_length_sum")
        row["ep_return"] = sum(ret_window) / len(ret_window) if ret_window else float("nan")
        row["ep_length"] = sum(len_window) / len(len_window) if len_window else float("nan")
        row.update(iteration=it, env_steps=env_steps, wall=time.perf_counter() - t_start - eval_s, lr=agent.lr,
                   std=float(agent.ac.log_std.detach().exp().mean()))
        window.append(row.get(cfg.metric, float("nan")))
        avg = sum(window) / len(window)
        # extra conditions (e.g. punching: episodes that don't end in falls), on the same window
        for k in cfg.require:
            req_windows[k].append(row.get(k, float("nan")))
        req_ok = all(len(req_windows[k]) == window.maxlen and sum(req_windows[k]) / window.maxlen >= v
                     for k, v in cfg.require.items())
        if time_to_threshold is None and len(window) == window.maxlen and avg >= cfg.threshold and req_ok:
            time_to_threshold = row["wall"]
            if not quiet:
                extra = "".join(f" and {k} >= {v}" for k, v in cfg.require.items())
                print(f"reached {cfg.metric} >= {cfg.threshold}{extra} at it {it}, {time_to_threshold:.1f}s, "
                      f"{env_steps:,} env steps", flush=True)

        if out:
            if writer is None:
                writer = csv.DictWriter(fh, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
        if not quiet and (it % log_every == 0 or it == iterations - 1):
            print(f"it {it:5d}  ret {row['ep_return']:9.2f}  len {row['ep_length']:6.1f}  "
                  f"{cfg.metric} {avg:7.3f}  kl {row['kl']:.4f}  lr {agent.lr:.1e}  std {row['std']:.2f}  "
                  f"{env_steps / row['wall']:,.0f} steps/s", flush=True)
        if cfg.walk_gate and time_to_walk is None and ((it + 1) % GATE_EVERY == 0 or it == iterations - 1):
            from tools.gait_check import check_policy, failures
            t0 = time.perf_counter()
            gait = check_policy(agent.ac, envs=16, seed=seed, device=device)
            eval_s += time.perf_counter() - t0
            missed = failures(gait)
            gait_history.append({"iteration": it, "wall": row["wall"], "walks": not missed, "missed": missed,
                                 "rows": gait})
            if not missed:
                time_to_walk, walk_iteration = row["wall"], it
                if not quiet:
                    print(f"walks (gait check passed) at it {it}, {time_to_walk:.1f}s", flush=True)
            if out:
                (out / "gait_history.json").write_text(json.dumps(gait_history, indent=2))
        if out and (it % 100 == 0 or it == iterations - 1):
            torch.save(agent.state_dict(), out / "checkpoint.pt")
        if stop_at_threshold and time_to_threshold is not None:
            break

    wall = time.perf_counter() - t_start - eval_s
    summary = {"task": task, "seed": seed, "device": str(env.device), "backend": backend,
               "num_envs": env.num_envs, "iterations": it + 1, "env_steps": env_steps, "wall_s": wall,
               "samples_per_s": env_steps / wall, "metric": cfg.metric, "threshold": cfg.threshold, "require": cfg.require,
               "time_to_threshold_s": time_to_threshold, "final_metric": avg,
               "ppo": dataclasses.asdict(ppo_cfg), "env_kwargs": env_kwargs or {},
               "sim_params": dataclasses.asdict(env.params)}
    if cfg.walk_gate:
        summary.update(time_to_walk_s=time_to_walk, walk_iteration=walk_iteration)
    if out:
        fh.close()
        torch.save(agent.state_dict(), out / "checkpoint.pt")
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return agent, summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=sorted(CONFIGS))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--backend", default="kernel", choices=["kernel", "torch"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iterations", type=int)
    ap.add_argument("--num-envs", type=int)
    ap.add_argument("--out")
    ap.add_argument("--stop-at-threshold", action="store_true")
    ap.add_argument("--set", nargs="*", help="PPO overrides, e.g. --set lr=3e-4 hidden=[128,128]")
    ap.add_argument("--env", nargs="*", help="env kwargs, e.g. --env randomize=true")
    ap.add_argument("--sim", nargs="*", help="SimParams overrides, e.g. --sim contact_stiffness=3e4 dt=0.002")
    args = ap.parse_args(argv)
    _, summary = train(args.task, args.device, args.backend, args.seed, args.out, args.iterations,
                       args.num_envs, parse_overrides(args.set), parse_overrides(args.env),
                       parse_overrides(args.sim), args.stop_at_threshold)
    print(json.dumps({k: v for k, v in summary.items() if k != "ppo"}, indent=2))


if __name__ == "__main__":
    main()
