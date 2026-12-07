"""MuJoCo MJX throughput on the same model file, same output format as throughput.py.

Two settings, because MJX and our sim want different timesteps:
  native   the MJX G1 file as shipped: 4 ms, implicitfast, solver iterations from the file,
           5 physics steps per 20 ms control step
  matched  our setting: 1 ms x 20 per control step (fairness rule: same dt and substeps)
--iterations / --ls-iterations lower MJX's solver work as an extra comparison point.

JIT compile time is measured separately and excluded from steps/s.

    XLA_PYTHON_CLIENT_PREALLOCATE=false python bench/mjx_baseline.py --setting native
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
G1 = ROOT / "assets/unitree_g1/scene_mjx.xml"
CONTROL_DT = 0.02


def build(model_path, setting, iterations=None, ls_iterations=None, impl="jax"):
    m = mujoco.MjModel.from_xml_path(str(model_path))
    if setting == "matched":
        m.opt.timestep = 0.001
    if iterations is not None:
        m.opt.iterations = iterations
    if ls_iterations is not None:
        m.opt.ls_iterations = ls_iterations
    substeps = int(round(CONTROL_DT / m.opt.timestep))
    mx = mjx.put_model(m, impl=impl)
    return m, mx, substeps


def make_step(mx, substeps):
    def control_step(d, ctrl):
        d = d.replace(ctrl=ctrl)

        def body(d, _):
            return mjx.step(mx, d), None

        d, _ = jax.lax.scan(body, d, None, length=substeps)
        return d

    return jax.jit(jax.vmap(control_step))


def initial_batch(m, mx, B, seed=0):
    d = mujoco.MjData(m)
    if m.nkey:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    rng = np.random.default_rng(seed)
    qpos = np.tile(d.qpos, (B, 1))
    qpos[:, 2] += rng.uniform(0.0, 0.05, B)
    qvel = rng.normal(scale=0.1, size=(B, m.nv))
    ctrl = np.tile(d.ctrl, (B, 1))
    dx = mjx.put_data(m, d)
    batch = jax.vmap(lambda qp, qv: dx.replace(qpos=qp, qvel=qv))(jnp.asarray(qpos), jnp.asarray(qvel))
    return batch, jnp.asarray(ctrl)


def time_batch(m, mx, step, B, steps, repeats):
    d, ctrl = initial_batch(m, mx, B)
    t0 = time.perf_counter()
    d = step(d, ctrl)
    jax.block_until_ready(d.qpos)
    compile_s = time.perf_counter() - t0
    for _ in range(2):
        d = step(d, ctrl)
    jax.block_until_ready(d.qpos)
    rates = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(steps):
            d = step(d, ctrl)
        jax.block_until_ready(d.qpos)
        rates.append(B * steps / (time.perf_counter() - t0))
    finite = bool(jnp.isfinite(d.qpos).all())
    return rates, compile_s, finite


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(G1))
    ap.add_argument("--setting", choices=["native", "matched"], default="native")
    ap.add_argument("--impl", default="jax", help="mjx implementation (jax or warp)")
    ap.add_argument("--iterations", type=int)
    ap.add_argument("--ls-iterations", type=int)
    ap.add_argument("--batch", type=int, nargs="+", default=[1024, 2048, 4096, 8192, 16384, 32768, 65536])
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out")
    args = ap.parse_args(argv)

    m, mx, substeps = build(args.model, args.setting, args.iterations, args.ls_iterations, args.impl)
    step = make_step(mx, substeps)
    name = f"mjx-{args.setting}" + (f"-it{args.iterations}" if args.iterations else "")
    print(f"{name}: dt={m.opt.timestep} substeps={substeps} iterations={m.opt.iterations} "
          f"ls_iterations={m.opt.ls_iterations} device={jax.devices()[0]}", flush=True)

    rows = []
    for B in args.batch:
        try:
            rates, compile_s, finite = time_batch(m, mx, step, B, args.steps, args.repeats)
        except Exception as e:     # out of memory at the top end is a result, not a crash
            print(f"{name} B={B}: failed ({type(e).__name__}: {str(e)[:120]})", flush=True)
            rows.append({"batch": B, "error": f"{type(e).__name__}"})
            continue
        row = {"batch": B, "median": statistics.median(rates), "min": min(rates), "max": max(rates),
               "compile_s": compile_s, "finite": finite}
        rows.append(row)
        print(f"{name:14s} B={B:6d}  {row['median']:>12,.0f} env-steps/s  "
              f"[{row['min']:,.0f} .. {row['max']:,.0f}]  compile {compile_s:.1f}s", flush=True)

    result = {"backend": name, "model": Path(args.model).name, "dt": float(m.opt.timestep),
              "substeps": substeps, "control_dt": CONTROL_DT, "iterations": int(m.opt.iterations),
              "ls_iterations": int(m.opt.ls_iterations), "impl": args.impl,
              "system": {"jax": jax.__version__, "mujoco": mujoco.__version__, "device": str(jax.devices()[0])},
              "steps": args.steps, "repeats": args.repeats, "rows": rows}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
