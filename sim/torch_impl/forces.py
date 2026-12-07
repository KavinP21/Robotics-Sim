"""Batched contact, actuator and passive forces (same model as sim/reference/forces.py)."""

import torch

from .dynamics import body_velocities, forward_kinematics


def contact_forces(tm, params, q, qd, kin=None):
    """[B, nbody, 6] spatial contact forces in body coordinates. `kin` = (R, p, v) if the
    caller already has them."""
    B = q.shape[0]
    f_ext = torch.zeros(B, tm.nbody, 6, dtype=q.dtype, device=q.device)
    if not tm.has_ground:
        return f_ext
    R, p, v = kin if kin is not None else (*forward_kinematics(tm, q), body_velocities(tm, q, qd))
    b = tm.sphere_body
    Rb = R[:, b]                                                   # [B, ns, 3, 3]
    w = (Rb @ v[:, b, :3, None])[..., 0]
    vo = (Rb @ v[:, b, 3:, None])[..., 0]
    center = p[:, b] + (Rb @ tm.sphere_pos[..., None])[..., 0]
    point = center.clone()
    point[..., 2] -= tm.sphere_radius
    arm = point - p[:, b]
    v_pt = vo + torch.cross(w, arm, dim=-1)

    depth = tm.sphere_radius - (center[..., 2] - tm.ground_z)
    fn = torch.clamp(params.contact_stiffness * depth - params.contact_damping * v_pt[..., 2], min=0.0)
    fn = torch.where(depth > 0, fn, torch.zeros_like(fn))
    vt = v_pt[..., :2]
    slip = torch.sqrt((vt * vt).sum(-1) + params.friction_vel ** 2)
    ft = -params.friction * (fn / slip)[..., None] * vt

    F = torch.cat([ft, fn[..., None]], -1)
    torque = torch.cross(arm, F, dim=-1)
    Rt = Rb.transpose(-1, -2)
    f_body = torch.cat([(Rt @ torque[..., None])[..., 0], (Rt @ F[..., None])[..., 0]], -1)
    f_ext.index_add_(1, b, f_body)
    return f_ext


def actuator_forces(tm, q, qd, ctrl):
    B = q.shape[0]
    out = torch.zeros(B, tm.nv, dtype=q.dtype, device=q.device)
    if tm.nu == 0:
        return out
    lo, hi = tm.act_ctrlrange[:, 0], tm.act_ctrlrange[:, 1]
    ctrl = torch.where(tm.act_ctrllimited, torch.minimum(torch.maximum(ctrl, lo), hi), ctrl)
    gear = tm.act_gear
    force = (tm.act_gain * ctrl + tm.act_bias[:, 0] + tm.act_bias[:, 1] * gear * q[:, tm.act_qadr]
             + tm.act_bias[:, 2] * gear * qd[:, tm.act_dof])
    flo, fhi = tm.act_forcerange[:, 0], tm.act_forcerange[:, 1]
    force = torch.where(tm.act_forcelimited, torch.minimum(torch.maximum(force, flo), fhi), force)
    out.index_add_(1, tm.act_dof, gear * force)
    if len(tm.actfrc_dof):
        d = tm.actfrc_dof
        out[:, d] = torch.minimum(torch.maximum(out[:, d], tm.actfrc_range[:, 0]), tm.actfrc_range[:, 1])
    return out


def passive_forces(tm, params, q, qd):
    tau = -tm.dof_damping * qd - tm.dof_frictionloss * torch.tanh(qd / params.frictionloss_vel)
    if len(tm.limit_dof):
        d = tm.limit_dof
        qj = q[:, tm.limit_qadr]
        over = torch.clamp(qj - tm.limit_hi, min=0.0)
        under = torch.clamp(tm.limit_lo - qj, min=0.0)
        violated = ((over > 0) | (under > 0)).to(q.dtype)
        tau[:, d] += params.limit_stiffness * (under - over) - params.limit_damping * qd[:, d] * violated
    return tau
