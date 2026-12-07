"""Physics-only throughput: env control steps per second for one model across batch sizes.

env-steps = control steps x envs. Warmup (and the JIT build) is excluded from the timing.
Each batch size is timed `--repeats` times; median and range are reported.

    python bench/throughput.py --backend cuda --batch 1024 4096 16384 65536
"""

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sim.model import load_model  # noqa: E402
from sim.params import SimParams  # noqa: E402

G1 = ROOT / "assets/unitree_g1/scene_mjx.xml"


def make_stepper(backend, model, params, dtype):
    if backend in ("cuda", "cpu-kernel"):
        from sim.cuda import KernelSim
        sim = KernelSim(model, params, cuda=(backend == "cuda"))
        return sim.step, ("cuda" if backend == "cuda" else "cpu")
    if backend in ("torch", "torch-cpu"):
        from sim.torch_impl import TorchModel, step
        device = "cuda" if backend == "torch" else "cpu"
        tm = TorchModel(model, device=device, dtype=dtype)
        return (lambda q, qd, c: step(tm, params, q, qd, c)), device
    raise ValueError(backend)


def initial_state(model, B, device, dtype, seed=0):
    rng = np.random.default_rng(seed)
    key = model.keyframes.get("home", model.qpos0)
    q = np.tile(key, (B, 1))
    if model.jnt_type[0] == 0:
        q[:, 2] += rng.uniform(0.0, 0.05, B)
    ctrl = np.tile(key[7:7 + model.nu], (B, 1)) if model.nu else np.zeros((B, 0))
    t = lambda x: torch.tensor(x, dtype=dtype, device=device).contiguous()  # noqa: E731
    return t(q), t(rng.normal(scale=0.1, size=(B, model.nv))), t(ctrl)


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def time_batch(stepper, device, model, B, dtype, steps, repeats, warmup=3):
    q, qd, ctrl = initial_state(model, B, device, dtype)
    for _ in range(warmup):
        out = stepper(q, qd, ctrl)
        if out is not None and out[0] is not q:     # torch backend returns new tensors
            q, qd = out
    rates = []
    for _ in range(repeats):
        sync(device)
        t0 = time.perf_counter()
        for _ in range(steps):
            out = stepper(q, qd, ctrl)
            if out is not None and out[0] is not q:
                q, qd = out
        sync(device)
        rates.append(B * steps / (time.perf_counter() - t0))
    assert torch.isfinite(q).all(), "state went non-finite during the benchmark"
    return rates


def system_info():
    info = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "host": platform.node()}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        try:
            import subprocess
            info["driver"] = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    import mujoco
    info["mujoco"] = mujoco.__version__
    return info


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="cuda", choices=["cuda", "cpu-kernel", "torch", "torch-cpu"])
    ap.add_argument("--model", default=str(G1))
    ap.add_argument("--batch", type=int, nargs="+", default=[1024, 2048, 4096, 8192, 16384, 32768, 65536])
    ap.add_argument("--steps", type=int, default=20, help="control steps per timed repeat")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--substeps", type=int, default=SimParams.substeps)
    ap.add_argument("--dt", type=float, default=SimParams.dt)
    ap.add_argument("--fp64", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args(argv)

    model = load_model(args.model)
    params = SimParams(dt=args.dt, substeps=args.substeps)
    dtype = torch.float64 if args.fp64 else torch.float32
    stepper, device = make_stepper(args.backend, model, params, dtype)

    rows = []
    for B in args.batch:
        rates = time_batch(stepper, device, model, B, dtype, args.steps, args.repeats)
        row = {"batch": B, "median": statistics.median(rates), "min": min(rates), "max": max(rates)}
        rows.append(row)
        print(f"{args.backend:10s} B={B:6d}  {row['median']:>12,.0f} env-steps/s  "
              f"[{row['min']:,.0f} .. {row['max']:,.0f}]", flush=True)

    result = {"backend": args.backend, "model": Path(args.model).name, "dtype": str(dtype),
              "dt": params.dt, "substeps": params.substeps, "control_dt": params.control_dt,
              "steps": args.steps, "repeats": args.repeats, "system": system_info(), "rows": rows}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
