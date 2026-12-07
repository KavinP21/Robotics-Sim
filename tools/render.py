"""Render trajectories to mp4 with MuJoCo's renderer.

Our q has MuJoCo's qpos layout, so a trajectory from any backend can be dropped straight
into MjData for rendering.

    # replay a saved trajectory (npz with q [T, nq] and fps)
    uv run python tools/render.py replay traj.npz --model assets/unitree_g1/scene_mjx.xml

    # ours (left) vs MuJoCo (right) from the same keyframe with ctrl held at the pose
    uv run python tools/render.py compare --model assets/unitree_g1/scene_mjx.xml --key home

Needs the viz extra (uv sync --extra viz). On a headless node set MUJOCO_GL=egl.
"""

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim.model import ActuatorType, load_model  # noqa: E402
from sim.params import SimParams  # noqa: E402
from sim.reference import integrator  # noqa: E402


def make_camera(m, distance=3.0, elevation=-15.0, azimuth=135.0):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = 1
    cam.distance, cam.elevation, cam.azimuth = distance, elevation, azimuth
    return cam


def render(m, qs, width=640, height=480, camera=None, markers=None):
    """markers: optional, per frame a list of (position, radius, rgba) spheres to draw
    (task things that aren't in the model, like a punching target)."""
    d = mujoco.MjData(m)
    camera = camera or make_camera(m)
    frames = []
    with mujoco.Renderer(m, height, width) as r:
        for k, q in enumerate(qs):
            d.qpos[:] = q
            mujoco.mj_forward(m, d)
            r.update_scene(d, camera)
            for pos, radius, rgba in (markers[k] if markers is not None else []):
                scn = r.scene
                if scn.ngeom >= scn.maxgeom:
                    break
                mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                                    np.array([radius, 0.0, 0.0]), np.asarray(pos, dtype=np.float64),
                                    np.eye(3).ravel(), np.asarray(rgba, dtype=np.float32))
                scn.ngeom += 1
            frames.append(r.render().copy())
    return np.stack(frames)


def save(frames, path, fps):
    import imageio.v2 as imageio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(path, list(frames), fps=fps, macro_block_size=1)
    print(f"wrote {path} ({len(frames)} frames @ {fps:g} fps)")


def mujoco_rollout(m, q0, ctrl, seconds, fps):
    d = mujoco.MjData(m)
    d.qpos[:] = q0
    d.ctrl[:] = ctrl
    every = max(1, int(round(1.0 / (fps * m.opt.timestep))))
    qs = [d.qpos.copy()]
    for k in range(int(round(seconds / m.opt.timestep))):
        mujoco.mj_step(m, d)
        if (k + 1) % every == 0:
            qs.append(d.qpos.copy())
    return np.array(qs)


def ours_rollout(model, params, q0, ctrl, seconds):
    q, qd = q0.copy(), np.zeros(model.nv)
    qs = [q]
    for _ in range(int(round(seconds / params.control_dt))):
        q, qd = integrator.step(model, params, q, qd, ctrl)
        qs.append(q)
    return np.array(qs)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    rp = sub.add_parser("replay")
    rp.add_argument("traj")
    rp.add_argument("--model", required=True)
    rp.add_argument("--out")

    cp = sub.add_parser("compare")
    cp.add_argument("--model", required=True)
    cp.add_argument("--key", default=None, help="keyframe to start from (default: qpos0)")
    cp.add_argument("--seconds", type=float, default=3.0)
    cp.add_argument("--drop", type=float, default=0.0, help="raise the base by this much first")
    cp.add_argument("--out")

    for p in (rp, cp):
        p.add_argument("--width", type=int, default=640)
        p.add_argument("--height", type=int, default=480)
    args = ap.parse_args(argv)

    m = mujoco.MjModel.from_xml_path(args.model)
    if args.cmd == "replay":
        data = np.load(args.traj)
        fps = float(data["fps"]) if "fps" in data else 50.0
        frames = render(m, data["q"], args.width, args.height)
        save(frames, args.out or Path(args.traj).with_suffix(".mp4"), fps)
        return

    model = load_model(args.model)
    params = SimParams()
    q0 = model.keyframes[args.key].copy() if args.key else model.qpos0.copy()
    q0[2] += args.drop
    # position actuators: hold the starting pose (assumes actuators are in joint order, true
    # for the G1); motors: zero torque
    all_position = model.nu > 0 and np.all(model.act_type == ActuatorType.POSITION)
    ctrl = q0[7:7 + model.nu] if all_position else np.zeros(model.nu)
    fps = 1.0 / params.control_dt
    ours = ours_rollout(model, params, q0, ctrl, args.seconds)
    ref = mujoco_rollout(m, q0, ctrl, args.seconds, fps)
    n = min(len(ours), len(ref))
    left = render(m, ours[:n], args.width, args.height)
    right = render(m, ref[:n], args.width, args.height)
    out = args.out or f"results/compare_{Path(args.model).stem}.mp4"
    save(np.concatenate([left, right], axis=2), out, fps)


if __name__ == "__main__":
    main()
