import torch

from .dynamics import aba, body_velocities, forward_kinematics
from .forces import actuator_forces, contact_forces, passive_forces
from .spatial import quat_integrate


def integrate_positions(tm, q, qd, dt):
    q = q.clone()
    if len(tm.scalar_qadr):
        q[:, tm.scalar_qadr] += dt * qd[:, tm.scalar_dofadr]
    for i in tm.free_bodies:
        a, d = tm.qadr[i], tm.dofadr[i]
        q[:, a:a + 3] += dt * qd[:, d:d + 3]
        q[:, a + 3:a + 7] = quat_integrate(q[:, a + 3:a + 7], qd[:, d + 3:d + 6], dt)
    return q


def substep(tm, params, q, qd, ctrl):
    tau = actuator_forces(tm, q, qd, ctrl) + passive_forces(tm, params, q, qd)
    f_ext = None
    if tm.has_ground:
        R, p = forward_kinematics(tm, q)
        f_ext = contact_forces(tm, params, q, qd, kin=(R, p, body_velocities(tm, q, qd)))
    qdd = aba(tm, q, qd, tau, f_ext)
    qd = qd + params.dt * qdd
    return integrate_positions(tm, q, qd, params.dt), qd


@torch.no_grad()
def step(tm, params, q, qd, ctrl):
    for _ in range(params.substeps):
        q, qd = substep(tm, params, q, qd, ctrl)
    return q, qd
