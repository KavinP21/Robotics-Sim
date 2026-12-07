"""Batched ABA / FK. Mirrors sim/reference/dynamics.py one-to-one; see there for the math."""

import torch

from sim.model import JointType

from .spatial import cross_force, cross_motion, from_pose, quat_to_mat, rotation


def joint(tm, i, q, qd):
    a, d = tm.qadr[i], tm.dofadr[i]
    B = q.shape[0]
    if tm.jnt_type[i] == JointType.FREE:
        R = quat_to_mat(q[:, a + 3:a + 7])
        S = torch.zeros(B, 6, 6, dtype=q.dtype, device=q.device)
        S[:, :3, 3:] = torch.eye(3, dtype=q.dtype, device=q.device)
        S[:, 3:, :3] = R.transpose(1, 2)
        vJ = (S @ qd[:, d:d + 6, None])[..., 0]
        cJ = torch.cat([torch.zeros_like(vJ[:, :3]), -torch.cross(vJ[:, :3], vJ[:, 3:], dim=-1)], -1)
        return R, q[:, a:a + 3], S, vJ, cJ

    angle = q[:, a] - tm.jnt_ref[i]
    if tm.jnt_type[i] == JointType.HINGE:
        c = tm.jnt_anchor[i]
        Rj = rotation(tm.jnt_axis[i], angle)
        pj = c - Rj @ c
    else:
        Rj = torch.eye(3, dtype=q.dtype, device=q.device).expand(B, 3, 3)
        pj = tm.jnt_axis[i] * angle[:, None]
    R = tm.body_rot[i] @ Rj
    p = (tm.body_rot[i] @ pj[..., None])[..., 0] + tm.body_pos[i]
    S = tm.S[i]
    vJ = S[:, 0] * qd[:, d:d + 1]
    return R, p, S, vJ, torch.zeros_like(vJ)


def _a0(tm, B):
    return torch.cat([torch.zeros(3, dtype=tm.dtype, device=tm.device), -tm.gravity]).expand(B, 6)


def _mv(X, v):
    return (X @ v[..., None])[..., 0]


def _mtv(X, f):
    return (X.transpose(-1, -2) @ f[..., None])[..., 0]


def forward_kinematics(tm, q):
    """World R [B, nbody, 3, 3] and origins [B, nbody, 3]."""
    zero = torch.zeros(q.shape[0], tm.nv, dtype=q.dtype, device=q.device)
    Rs, ps = [], []
    for i in range(tm.nbody):
        Ri, pi, _, _, _ = joint(tm, i, q, zero)
        lam = tm.parent[i]
        if lam >= 0:
            pi = _mv(Rs[lam], pi) + ps[lam]
            Ri = Rs[lam] @ Ri
        Rs.append(Ri)
        ps.append(pi)
    return torch.stack(Rs, 1), torch.stack(ps, 1)


def body_velocities(tm, q, qd):
    vs = []
    for i in range(tm.nbody):
        R, p, _, vJ, _ = joint(tm, i, q, qd)
        lam = tm.parent[i]
        vs.append(vJ if lam < 0 else _mv(from_pose(R, p), vs[lam]) + vJ)
    return torch.stack(vs, 1)


def aba(tm, q, qd, tau, f_ext=None):
    n, B = tm.nbody, q.shape[0]
    X, S, v, c, IA, pA = [None] * n, [None] * n, [None] * n, [None] * n, [None] * n, [None] * n
    for i in range(n):
        R, p, Si, vJ, cJ = joint(tm, i, q, qd)
        X[i], S[i] = from_pose(R, p), Si
        lam = tm.parent[i]
        v[i] = vJ if lam < 0 else _mv(X[i], v[lam]) + vJ
        c[i] = cJ + cross_motion(v[i], vJ)
        IA[i] = tm.inertia[i].expand(B, 6, 6).clone()
        pA[i] = cross_force(v[i], _mv(IA[i], v[i]))
        if f_ext is not None:
            pA[i] = pA[i] - f_ext[:, i]

    U, Dinv, u = [None] * n, [None] * n, [None] * n
    for i in reversed(range(n)):
        d, k = tm.dofadr[i], tm.body_nv[i]
        St = S[i].transpose(-1, -2)
        U[i] = IA[i] @ S[i]                                   # [B, 6, k]
        D = St @ U[i] + torch.diag(tm.dof_armature[d:d + k])
        Dinv[i] = 1.0 / D if k == 1 else torch.linalg.inv(D)
        u[i] = tau[:, d:d + k] - (St @ pA[i][..., None])[..., 0]
        lam = tm.parent[i]
        if lam >= 0:
            UD = U[i] @ Dinv[i]
            Ia = IA[i] - UD @ U[i].transpose(-1, -2)
            pa = pA[i] + _mv(Ia, c[i]) + (UD @ u[i][..., None])[..., 0]
            Xt = X[i].transpose(-1, -2)
            IA[lam] = IA[lam] + Xt @ Ia @ X[i]
            pA[lam] = pA[lam] + _mtv(X[i], pa)

    qdd = torch.zeros(B, tm.nv, dtype=q.dtype, device=q.device)
    acc = [None] * n
    a0 = _a0(tm, B)
    for i in range(n):
        lam = tm.parent[i]
        a = _mv(X[i], a0 if lam < 0 else acc[lam]) + c[i]
        d, k = tm.dofadr[i], tm.body_nv[i]
        rhs = u[i] - (U[i].transpose(-1, -2) @ a[..., None])[..., 0]
        qdd_i = (Dinv[i] @ rhs[..., None])[..., 0]
        qdd[:, d:d + k] = qdd_i
        acc[i] = a + (S[i] @ qdd_i[..., None])[..., 0]
    return qdd
