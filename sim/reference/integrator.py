"""Semi-implicit Euler: qd from the new accelerations first, then q from the new qd."""

import numpy as np

from sim.model import JointType

from .dynamics import aba
from .forces import actuator_forces, contact_forces, passive_forces
from .spatial import quat_integrate


def integrate_positions(model, q, qd, dt):
    q = q.copy()
    for i in range(model.nbody):
        a, d = model.body_qadr[i], model.body_dofadr[i]
        if model.jnt_type[i] == JointType.FREE:
            q[a:a + 3] += dt * qd[d:d + 3]
            q[a + 3:a + 7] = quat_integrate(q[a + 3:a + 7], qd[d + 3:d + 6], dt)
        else:
            q[a] += dt * qd[d]
    return q


def substep(model, params, q, qd, ctrl, tau_extra=None):
    tau = actuator_forces(model, q, qd, ctrl) + passive_forces(model, params, q, qd)
    if tau_extra is not None:
        tau = tau + tau_extra
    qdd = aba(model, q, qd, tau, contact_forces(model, params, q, qd))
    qd = qd + params.dt * qdd
    return integrate_positions(model, q, qd, params.dt), qd


def step(model, params, q, qd, ctrl):
    """One control step = params.substeps physics substeps with ctrl held."""
    for _ in range(params.substeps):
        q, qd = substep(model, params, q, qd, ctrl)
    return q, qd


def simulate(model, params, q, qd, ctrl, n_control_steps):
    """Roll out with constant ctrl; returns q, qd trajectories at control rate."""
    qs, qds = [q], [qd]
    for _ in range(n_control_steps):
        q, qd = step(model, params, q, qd, ctrl)
        qs.append(q)
        qds.append(qd)
    return np.array(qs), np.array(qds)
