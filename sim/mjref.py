"""MuJoCo ground truth for comparison tests.

Every function takes a MuJoCo model prepared by :func:`comparison_model`, which turns off
everything the plain rigid-body equations don't include, so the remaining dynamics are
exactly  M(q) qdd + C(q, qd) = tau  with gravity, where M includes ``dof_armature``.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

_D = mujoco.mjtDisableBit


def comparison_model(
    source: str | Path,
    *,
    contacts: bool = False,
    limits: bool = False,
    damping: bool = False,
    springs: bool = False,
    frictionloss: bool = False,
    actuation: bool = False,
    euler: bool = True,
) -> mujoco.MjModel:
    """Compile ``source`` with the selected effects switched off (all off by default).

    With ``euler=True`` and damping off, MuJoCo's Euler integrator is plain semi-implicit
    Euler: qd += dt * qdd, then q is integrated with the new qd.
    """
    if isinstance(source, Path) or not str(source).lstrip().startswith("<"):
        m = mujoco.MjModel.from_xml_path(str(source))
    else:
        m = mujoco.MjModel.from_xml_string(str(source))
    flags = 0
    if not contacts:
        flags |= _D.mjDSBL_CONTACT
    if not limits:
        flags |= _D.mjDSBL_LIMIT
    if not damping:
        flags |= _D.mjDSBL_DAMPER
    if not springs:
        flags |= _D.mjDSBL_SPRING
    if not frictionloss:
        flags |= _D.mjDSBL_FRICTIONLOSS
    if not actuation:
        flags |= _D.mjDSBL_ACTUATION
    m.opt.disableflags |= int(flags)
    if euler:
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    return m


def _data(m: mujoco.MjModel, q, qd=None, tau=None) -> mujoco.MjData:
    d = mujoco.MjData(m)
    d.qpos[:] = q
    if qd is not None:
        d.qvel[:] = qd
    if tau is not None:
        d.qfrc_applied[:] = tau
    mujoco.mj_forward(m, d)
    return d


def qacc(m: mujoco.MjModel, q, qd, tau) -> np.ndarray:
    """Forward dynamics: joint accelerations for generalized force ``tau``."""
    return _data(m, q, qd, tau).qacc.copy()


def mass_matrix(m: mujoco.MjModel, q) -> np.ndarray:
    """Dense joint-space mass matrix M(q), armature included."""
    d = _data(m, q)
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, M)  # MuJoCo >= 4 signature
    return M


def bias_force(m: mujoco.MjModel, q, qd) -> np.ndarray:
    """C(q, qd): Coriolis, centrifugal and gravity terms, i.e. RNEA with qdd = 0."""
    return _data(m, q, qd).qfrc_bias.copy()


def inverse_dynamics(m: mujoco.MjModel, q, qd, qdd) -> np.ndarray:
    """tau = M qdd + C, MuJoCo's RNEA (passive and constraint forces are off in comparison models)."""
    d = _data(m, q, qd)
    d.qacc[:] = qdd
    mujoco.mj_inverse(m, d)
    return d.qfrc_inverse.copy()


def rollout(m: mujoco.MjModel, q0, qd0, tau: np.ndarray, nsteps: int | None = None):
    """Step MuJoCo with generalized forces ``tau`` ([nsteps, nv], or [nv] held constant).

    Returns ``(q, qd)`` arrays of shape [nsteps + 1, nq] and [nsteps + 1, nv], row 0 = initial.
    """
    tau = np.asarray(tau, dtype=np.float64)
    if tau.ndim == 1:
        if nsteps is None:
            raise ValueError("nsteps is required when tau is constant")
        tau = np.broadcast_to(tau, (nsteps, m.nv))
    d = mujoco.MjData(m)
    d.qpos[:], d.qvel[:] = q0, qd0
    qs, qds = [d.qpos.copy()], [d.qvel.copy()]
    for t in range(len(tau)):
        d.qfrc_applied[:] = tau[t]
        mujoco.mj_step(m, d)
        qs.append(d.qpos.copy())
        qds.append(d.qvel.copy())
    return np.array(qs), np.array(qds)
