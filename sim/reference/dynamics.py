"""Reference rigid-body dynamics: RNEA, CRBA and ABA (RBDA tables 5.1, 6.2, 7.1).

Single environment, fp64, one loop over bodies per pass. Bodies are already sorted so
parent[i] < i. External forces `f_ext` are [nbody, 6] spatial forces in body coordinates.
Armature is a per-dof term added to the joint-space inertia, like MuJoCo does it.
"""

import numpy as np

from sim.model import JointType

from .spatial import cross_force, cross_motion, from_pose, quat_to_mat, rotation


def joint(model, i, q, qd):
    """Body pose in its parent (R, p), motion subspace S, joint velocity S qd and the
    velocity-product term cJ = dS/dt qd. S, vJ and cJ are in body coordinates."""
    a, d = model.body_qadr[i], model.body_dofadr[i]
    t = model.jnt_type[i]
    if t == JointType.FREE:
        R = quat_to_mat(q[a + 3:a + 7])
        # qd = [v_world, w_body]; body-coords spatial velocity is [w_body; R^T v_world]
        S = np.zeros((6, 6))
        S[:3, 3:] = np.eye(3)
        S[3:, :3] = R.T
        vJ = S @ qd[d:d + 6]
        cJ = np.concatenate([np.zeros(3), -np.cross(vJ[:3], vJ[3:])])
        return R, q[a:a + 3], S, vJ, cJ

    axis = model.jnt_axis[i]
    angle = q[a] - model.jnt_ref[i]
    if t == JointType.HINGE:
        c = model.jnt_anchor[i]
        Rj = rotation(axis, angle)
        pj = c - Rj @ c
        s = np.concatenate([axis, np.cross(c, axis)])
    else:
        Rj = np.eye(3)
        pj = axis * angle
        s = np.concatenate([np.zeros(3), axis])
    R = model.body_rot[i] @ Rj
    p = model.body_rot[i] @ pj + model.body_pos[i]
    S = s[:, None]
    return R, p, S, S[:, 0] * qd[model.body_dofadr[i]], np.zeros(6)


def _dofs(model, i):
    d = model.body_dofadr[i]
    return slice(d, d + model.body_nv[i])


def _a0(model):
    # gravity as a fictitious base acceleration
    return np.concatenate([np.zeros(3), -model.gravity])


def forward_kinematics(model, q):
    """World rotation [nbody,3,3] and origin [nbody,3] of each body frame."""
    R = np.zeros((model.nbody, 3, 3))
    p = np.zeros((model.nbody, 3))
    zero = np.zeros(model.nv)
    for i in range(model.nbody):
        Ri, pi, _, _, _ = joint(model, i, q, zero)
        lam = model.parent[i]
        if lam < 0:
            R[i], p[i] = Ri, pi
        else:
            R[i], p[i] = R[lam] @ Ri, R[lam] @ pi + p[lam]
    return R, p


def body_velocities(model, q, qd):
    """Spatial velocity of every body in body coordinates, [nbody, 6]."""
    v = np.zeros((model.nbody, 6))
    for i in range(model.nbody):
        R, p, _, vJ, _ = joint(model, i, q, qd)
        X = from_pose(R, p)
        lam = model.parent[i]
        v[i] = vJ if lam < 0 else X @ v[lam] + vJ
    return v


def rnea(model, q, qd, qdd, f_ext=None):
    """Inverse dynamics: generalized forces that produce qdd."""
    n = model.nbody
    Xs, Ss = [None] * n, [None] * n
    v = np.zeros((n, 6))
    acc = np.zeros((n, 6))
    f = np.zeros((n, 6))
    for i in range(n):
        R, p, S, vJ, cJ = joint(model, i, q, qd)
        X = Xs[i] = from_pose(R, p)
        Ss[i] = S
        lam = model.parent[i]
        v_par, a_par = (np.zeros(6), _a0(model)) if lam < 0 else (v[lam], acc[lam])
        v[i] = X @ v_par + vJ
        acc[i] = X @ a_par + S @ qdd[_dofs(model, i)] + cJ + cross_motion(v[i], vJ)
        I = model.body_spatial_inertia[i]
        f[i] = I @ acc[i] + cross_force(v[i], I @ v[i])
        if f_ext is not None:
            f[i] -= f_ext[i]

    tau = np.zeros(model.nv)
    for i in reversed(range(n)):
        tau[_dofs(model, i)] = Ss[i].T @ f[i]
        lam = model.parent[i]
        if lam >= 0:
            f[lam] += Xs[i].T @ f[i]
    return tau + model.dof_armature * qdd


def crba(model, q):
    """Joint-space mass matrix H(q), armature on the diagonal."""
    n = model.nbody
    zero = np.zeros(model.nv)
    Xs, Ss = [], []
    for i in range(n):
        R, p, S, _, _ = joint(model, i, q, zero)
        Xs.append(from_pose(R, p))
        Ss.append(S)

    Ic = model.body_spatial_inertia.copy()
    for i in reversed(range(n)):
        lam = model.parent[i]
        if lam >= 0:
            Ic[lam] += Xs[i].T @ Ic[i] @ Xs[i]

    H = np.diag(model.dof_armature).astype(float)
    for i in range(n):
        F = Ic[i] @ Ss[i]
        di = _dofs(model, i)
        H[di, di] += Ss[i].T @ F
        j = i
        while model.parent[j] >= 0:
            F = Xs[j].T @ F
            j = model.parent[j]
            dj = _dofs(model, j)
            H[di, dj] = F.T @ Ss[j]
            H[dj, di] = H[di, dj].T
    return H


def aba(model, q, qd, tau, f_ext=None):
    """Forward dynamics, O(n) in bodies."""
    n = model.nbody
    Xs, Ss = [None] * n, [None] * n
    v = np.zeros((n, 6))
    c = np.zeros((n, 6))
    IA = model.body_spatial_inertia.copy()
    pA = np.zeros((n, 6))
    for i in range(n):
        R, p, S, vJ, cJ = joint(model, i, q, qd)
        X = Xs[i] = from_pose(R, p)
        Ss[i] = S
        lam = model.parent[i]
        v[i] = vJ if lam < 0 else X @ v[lam] + vJ
        c[i] = cJ + cross_motion(v[i], vJ)
        pA[i] = cross_force(v[i], IA[i] @ v[i])
        if f_ext is not None:
            pA[i] -= f_ext[i]

    U, Dinv, u = [None] * n, [None] * n, [None] * n
    for i in reversed(range(n)):
        S, dofs = Ss[i], _dofs(model, i)
        U[i] = IA[i] @ S
        D = S.T @ U[i] + np.diag(model.dof_armature[dofs])
        Dinv[i] = np.linalg.inv(D)
        u[i] = tau[dofs] - S.T @ pA[i]
        lam = model.parent[i]
        if lam >= 0:
            Ia = IA[i] - U[i] @ Dinv[i] @ U[i].T
            pa = pA[i] + Ia @ c[i] + U[i] @ Dinv[i] @ u[i]
            IA[lam] += Xs[i].T @ Ia @ Xs[i]
            pA[lam] += Xs[i].T @ pa

    qdd = np.zeros(model.nv)
    acc = np.zeros((n, 6))
    for i in range(n):
        lam = model.parent[i]
        a_par = _a0(model) if lam < 0 else acc[lam]
        a = Xs[i] @ a_par + c[i]
        dofs = _dofs(model, i)
        qdd[dofs] = Dinv[i] @ (u[i] - U[i].T @ a)
        acc[i] = a + Ss[i] @ qdd[dofs]
    return qdd
