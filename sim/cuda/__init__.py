"""Compiled physics core (physics.h) as a PyTorch extension.

    sim = KernelSim(model, params)       # builds on first use, uploads the model
    sim.step(q, qd, ctrl)                # one control step, q/qd updated in place

Builds with CUDA when torch sees a GPU and nvcc is available, otherwise CPU only. The
build goes to $TORCH_EXTENSIONS_DIR (point that at scratch on PACE, not $HOME).
Only one model can be loaded per process because it lives in __constant__ memory.
"""

import os
from pathlib import Path

import numpy as np
import torch

from sim.model import JointType, Model
from sim.params import SimParams

HERE = Path(__file__).resolve().parent
_exts = {}          # {with_cuda: loaded extension}


def build(cuda=None, verbose=False):
    """Compile (or load the cached) extension. A CUDA build also steps CPU tensors, so a
    CPU request is served by it if it's already loaded; a CUDA request never gets the
    CPU-only build, even if that one was loaded first."""
    from torch.utils.cpp_extension import CUDA_HOME, load

    if cuda is None:
        cuda = torch.cuda.is_available() and CUDA_HOME is not None
    cuda = bool(cuda)
    if cuda in _exts:
        return _exts[cuda]
    if not cuda and True in _exts:
        return _exts[True]
    sources = [str(HERE / "ext.cpp")]
    cflags = ["-O3"]
    cuda_flags = []
    if cuda:
        sources.append(str(HERE / "kernel.cu"))
        cflags.append("-DWITH_CUDA")
        cuda_flags = ["-O3", "-DWITH_CUDA", "-lineinfo"]
        if os.environ.get("GPUSIM_PTXAS_VERBOSE"):
            cuda_flags.append("-Xptxas=-v")
        extra = os.environ.get("GPUSIM_NVCC_FLAGS")
        if extra:
            cuda_flags += extra.split()
    ext = load(
        name="gpusim_core_cuda" if cuda else "gpusim_core_cpu",
        sources=sources,
        extra_cflags=cflags,
        extra_cuda_cflags=cuda_flags,
        extra_include_paths=[str(HERE)],
        verbose=verbose,
    )
    _exts[cuda] = ext
    return ext


def pack(model: Model, params: SimParams, upload_cuda=False) -> dict:
    """Model + params as the flat tensors ext.cpp's set_model expects."""
    free = np.flatnonzero(model.jnt_type == JointType.FREE)
    if len(free) > 1 or (len(free) == 1 and free[0] != 0):
        raise ValueError("kernel supports at most one free joint, on body 0")

    S = np.zeros((model.nbody, 6))
    for i in range(model.nbody):
        a, c = model.jnt_axis[i], model.jnt_anchor[i]
        if model.jnt_type[i] == JointType.HINGE:
            S[i] = np.concatenate([a, np.cross(c, a)])
        elif model.jnt_type[i] == JointType.SLIDE:
            S[i, 3:] = a

    actfrc_lim = np.zeros(model.nv, dtype=np.int64)
    actfrc = np.zeros((model.nv, 2))
    for i in np.flatnonzero(model.jnt_actfrclimited):
        actfrc_lim[model.body_dofadr[i]] = 1
        actfrc[model.body_dofadr[i]] = model.jnt_actfrcrange[i]

    dof_qadr = np.zeros(model.nv, dtype=np.int64)
    for i in range(model.nbody):
        dof_qadr[model.body_dofadr[i]] = model.body_qadr[i]

    has_ground = model.ground_z is not None and model.nsphere > 0
    t = torch.as_tensor
    return {
        "sizes": t([model.nbody, model.nq, model.nv, model.nu, model.nsphere, int(has_ground), params.substeps]),
        "parent": t(model.parent), "jtype": t(model.jnt_type),
        "qadr": t(model.body_qadr), "dofadr": t(model.body_dofadr),
        "body_rot": t(model.body_rot), "body_pos": t(model.body_pos),
        "axis": t(model.jnt_axis), "anchor": t(model.jnt_anchor), "ref": t(model.jnt_ref),
        "S": t(S), "inertia": t(model.body_spatial_inertia),
        "limited": t((model.jnt_limited & (model.jnt_type != JointType.FREE)).astype(np.int64)),
        "lim_lo": t(model.jnt_range[:, 0]), "lim_hi": t(model.jnt_range[:, 1]),
        "armature": t(model.dof_armature), "damping": t(model.dof_damping),
        "frictionloss": t(model.dof_frictionloss),
        "actfrc_limited": t(actfrc_lim), "actfrc_lo": t(actfrc[:, 0]), "actfrc_hi": t(actfrc[:, 1]),
        "act_dof": t(model.act_dof), "act_qadr": t(dof_qadr[model.act_dof]),
        "act_ctrllimited": t(model.act_ctrllimited.astype(np.int64)),
        "act_forcelimited": t(model.act_forcelimited.astype(np.int64)),
        "act_gear": t(model.act_gear), "act_gain": t(model.act_gain), "act_bias": t(model.act_bias),
        "act_ctrl_lo": t(model.act_ctrlrange[:, 0]), "act_ctrl_hi": t(model.act_ctrlrange[:, 1]),
        "act_force_lo": t(model.act_forcerange[:, 0]), "act_force_hi": t(model.act_forcerange[:, 1]),
        "sphere_body": t(model.sphere_body), "sphere_pos": t(model.sphere_pos),
        "sphere_r": t(model.sphere_radius),
        "gravity": t(model.gravity),
        # np.float64 on purpose: torch.as_tensor on a list of floats gives float32, which
        # quietly rounds dt etc. even for the fp64 build
        "params": t(np.array([model.ground_z or 0.0, params.dt, params.contact_stiffness, params.contact_damping,
                     params.friction, params.friction_vel, params.limit_stiffness, params.limit_damping,
                     params.frictionloss_vel], dtype=np.float64)),
        "upload_cuda": upload_cuda,
    }


class KernelSim:
    # The extension holds a single model (it lives in constant memory). If several
    # KernelSims exist in one process, whichever is used re-uploads its own model first.
    _active = None

    def __init__(self, model: Model, params: SimParams, cuda=None, block_size=128):
        self.model, self.params = model, params
        self.ext = build(cuda=cuda)
        self._packed = pack(model, params, upload_cuda=self.ext.with_cuda)
        self.block_size = block_size
        self._activate()

    def _activate(self):
        if KernelSim._active is not self:
            self.ext.set_model(self._packed)
            self.ext.set_block_size(self.block_size)
            KernelSim._active = self

    def step(self, q, qd, ctrl, scale=None):
        """scale: optional [B, 4] per-env multipliers (contact stiffness, friction,
        actuator gain, mass) for domain randomization."""
        self._activate()
        self.ext.step(q, qd, ctrl, scale)
        return q, qd

    def body_state(self, q, qd):
        """World positions [B, nbody, 3], rotations [B, nbody, 3, 3] and velocities
        [B, nbody, 6] (angular, linear velocity of the body origin) of every body."""
        self._activate()
        return self.ext.body_state(q, qd)
