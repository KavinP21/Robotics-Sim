"""Does a trained G1 policy actually walk? Holds a set of commands in our sim and reports
the velocity the robot reaches for each, how much of the time its feet are off the
ground, and falls.

A shuffling policy can score a respectable tracking reward while never lifting a foot
(it turns in place by sliding its feet), so look at `airborne` and `vx`/`vy` here
rather than only at the training curve.

    uv run python tools/gait_check.py runs/g1_s0 --out runs/g1_s0/gait.json
    uv run python tools/gait_check.py --gate results/<job id>     # exit 1 unless it walks

--gate reads the gait.json of every g1_s* run in a results folder and applies
rl/configs.py's WALK_GATE. Exit status: 0 walks, 1 doesn't walk, 2 no results to judge.
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envs import make  # noqa: E402
from envs.ant import quat_rotate_inverse  # noqa: E402
from rl.configs import WALK_GATE  # noqa: E402
from tools.play import load_policy  # noqa: E402

COMMANDS = [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (1.0, 0.0, 0.0), (-0.3, 0.0, 0.0), (0.0, 0.3, 0.0),
            (0.0, 0.0, 0.6)]
SECONDS, SETTLE = 4.0, 1.0


@torch.no_grad()
def check_policy(policy, envs=16, seed=0, device="cpu"):
    """Per command: mean body velocity, share of feet in the air (each foot, and both at
    once), touchdowns per second per foot, mean height of a foot while it's in the air,
    and falls. A fallen robot is reset and keeps counting."""
    env = make("g1", num_envs=envs, device=device, seed=seed)
    env.push = False
    obs = env.reset()
    dt = env.params.control_dt
    rows = []
    for cmd in COMMANDS:
        env.set_command(cmd)
        obs = env.observe()
        v, wz, air, flight, swing_h, swing_n, falls = [], [], [], [], 0.0, 0.0, 0
        touchdowns = torch.zeros(2, device=env.device)
        prev = None
        steps = int(round(SECONDS / dt))
        for k in range(steps):
            obs, _, term, _, _ = env.step(policy.act(obs, deterministic=True))
            env.episode_step.zero_()                       # no time-outs
            falls += int(term.sum())
            xpos, xrot, _ = env.physics.body_state(env.q, env.qd)
            contact, h = env.foot_contact(xpos, xrot)
            if k * dt >= SETTLE:
                v.append(quat_rotate_inverse(env.q[:, 3:7], env.qd[:, :3])[:, :2].mean(0))
                wz.append(env.qd[:, 5].mean())
                air.append((~contact).float().mean(0))
                flight.append((~contact).all(1).float().mean())
                swing_h += float((h * (~contact)).sum())
                swing_n += float((~contact).sum())
                if prev is not None:
                    touchdowns += (contact & ~prev & ~term[:, None]).float().sum(0)
            prev = contact
        v = torch.stack(v).mean(0)
        air = torch.stack(air).mean(0)
        measured_s = envs * (SECONDS - SETTLE)
        rows.append({"command": list(cmd), "vx": float(v[0]), "vy": float(v[1]), "wz": float(torch.stack(wz).mean()),
                     "airborne": float(air.mean()), "airborne_lr": [float(air[0]), float(air[1])],
                     "double_flight": float(torch.stack(flight).mean()),
                     "steps_per_s_lr": [float(n) / measured_s for n in touchdowns],
                     "swing_height_m": swing_h / max(swing_n, 1.0),
                     "falls": falls, "falls_per_min": 60.0 * falls / (envs * SECONDS)})
    return rows


def check(run_dir, envs=16, seed=0, device="cpu"):
    env = make("g1", num_envs=1, device=device)
    return check_policy(load_policy(run_dir, env, device), envs, seed, device)


def forward_row(rows, g=WALK_GATE):
    return next(r for r in rows if r["command"] == [g["command_vx"], 0.0, 0.0])


def walks(rows, g=WALK_GATE):
    """True if one seed's gait-check rows pass the gate's forward-walking test: moving at
    speed, both feet taking turns (each foot stepping, little time with both in the air),
    feet clearing the ground, and not falling."""
    return not failures(rows, g)


def failures(rows, g=WALK_GATE):
    """The gate conditions a seed misses (empty list: it walks)."""
    f = forward_row(rows, g)
    out = []
    if f["vx"] < g["min_vx"]:
        out.append(f"vx {f['vx']:.2f} < {g['min_vx']}")
    if f["airborne"] < g["min_airborne"]:
        out.append(f"airborne {f['airborne']:.2f} < {g['min_airborne']}")
    if min(f["steps_per_s_lr"]) < g["min_steps_per_s"]:
        out.append(f"steps/s per foot {min(f['steps_per_s_lr']):.2f} < {g['min_steps_per_s']}")
    if max(f["steps_per_s_lr"]) > g["max_steps_per_s"]:
        out.append(f"steps/s per foot {max(f['steps_per_s_lr']):.2f} > {g['max_steps_per_s']} (foot chatter)")
    if f["double_flight"] > g["max_double_flight"]:
        out.append(f"both feet up {f['double_flight']:.2f} > {g['max_double_flight']}")
    if f["swing_height_m"] < g["min_swing_height_m"]:
        out.append(f"swing height {100 * f['swing_height_m']:.1f} cm < {100 * g['min_swing_height_m']:.0f} cm")
    if f["falls_per_min"] > g["max_falls_per_min"]:
        out.append(f"falls/min {f['falls_per_min']:.1f} > {g['max_falls_per_min']}")
    return out


def gate(results_dir, g=WALK_GATE):
    files = sorted(Path(results_dir).glob("g1_s*/gait.json"))
    if not files:
        raise FileNotFoundError(f"no g1_s*/gait.json in {results_dir}: did the walking runs finish?")
    passed = 0
    for f in files:
        rows = json.loads(f.read_text())
        fwd, missed = forward_row(rows, g), failures(rows, g)
        passed += not missed
        print(f"{f.parent.name}: vx {fwd['vx']:+.2f} at a {g['command_vx']} m/s command -> "
              + ("walks" if not missed else "does not walk (" + "; ".join(missed) + ")"))
    print(f"{passed}/{len(files)} seeds walk (need {g['min_seeds']})")
    return passed >= g["min_seeds"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?")
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out")
    ap.add_argument("--gate", metavar="RESULTS_DIR")
    args = ap.parse_args(argv)
    if args.gate:
        try:
            sys.exit(0 if gate(args.gate) else 1)
        except FileNotFoundError as e:
            print(f"error: {e}")
            sys.exit(2)
    rows = check(args.run_dir, args.envs, device=args.device)
    print(f"{'command (vx, vy, wz)':>22}  {'vx':>6} {'vy':>6} {'wz':>6}  air L/R    steps/s L/R  "
          f"both up  swing[cm]  falls/min")
    for r in rows:
        c = "(" + ", ".join(f"{x:+.1f}" for x in r["command"]) + ")"
        al, ar = r["airborne_lr"]
        sl, sr = r["steps_per_s_lr"]
        print(f"{c:>22}  {r['vx']:+6.2f} {r['vy']:+6.2f} {r['wz']:+6.2f}  {al:4.2f}/{ar:4.2f}  {sl:5.2f}/{sr:5.2f}  "
              f"{r['double_flight']:7.2f}  {100 * r['swing_height_m']:9.1f}  {r['falls_per_min']:9.1f}")
    missed = failures(rows)
    print("walks" if not missed else "does not walk: " + "; ".join(missed))
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
