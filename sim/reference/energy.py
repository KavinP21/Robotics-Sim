"""Energy and momentum, for conservation tests."""

import numpy as np

from .dynamics import body_velocities, forward_kinematics


def kinetic_energy(model, q, qd, armature=True):
    v = body_velocities(model, q, qd)
    ke = 0.5 * np.einsum("ni,nij,nj->", v, model.body_spatial_inertia, v)
    if armature:
        ke += 0.5 * np.sum(model.dof_armature * qd * qd)
    return float(ke)


def potential_energy(model, q):
    R, p = forward_kinematics(model, q)
    com = p + np.einsum("nij,nj->ni", R, model.body_com)
    return float(-np.sum(model.body_mass * (com @ model.gravity)))


def momentum(model, q, qd):
    """Total linear momentum and angular momentum about the world origin, in world coords."""
    R, p = forward_kinematics(model, q)
    v = body_velocities(model, q, qd)
    lin = np.zeros(3)
    ang = np.zeros(3)
    for i in range(model.nbody):
        h = model.body_spatial_inertia[i] @ v[i]      # [angular; linear] about body origin
        L, P = R[i] @ h[:3], R[i] @ h[3:]
        lin += P
        ang += L + np.cross(p[i], P)
    return lin, ang
