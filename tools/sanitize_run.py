"""Small CUDA run for compute-sanitizer: a few control steps of the G1 on a batch that
doesn't divide the block size, so the tail block gets exercised.

    compute-sanitizer --tool memcheck python tools/sanitize_run.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim.cuda import KernelSim  # noqa: E402
from sim.model import load_model  # noqa: E402
from sim.params import SimParams  # noqa: E402

B = 300
model = load_model(Path(__file__).resolve().parents[1] / "assets/unitree_g1/scene_mjx.xml")
sim = KernelSim(model, SimParams(substeps=4), cuda=True)
for dtype in (torch.float32, torch.float64):
    q = torch.tensor(np.tile(model.keyframes["home"], (B, 1)), dtype=dtype, device="cuda")
    qd = torch.zeros(B, model.nv, dtype=dtype, device="cuda")
    ctrl = q[:, 7:].contiguous()
    scale = torch.ones(B, 4, dtype=dtype, device="cuda")
    for _ in range(3):
        sim.step(q, qd, ctrl)
        sim.step(q, qd, ctrl, scale)
    sim.body_state(q, qd)
    torch.cuda.synchronize()
    assert torch.isfinite(q).all() and torch.isfinite(qd).all()
print("ok")
