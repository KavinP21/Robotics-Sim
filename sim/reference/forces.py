"""Everything that turns a state into forces: ground contact, actuators, joint passives.

Contact is a penalty model on spheres against the plane z = ground_z:

    d   = r - (z_center - ground_z)              penetration
    f_n = max(0, k d - c v_n)                    only while d > 0
    f_t = -mu f_n v_t / sqrt(|v_t|^2 + eps^2)    smoothed Coulomb friction

applied at the sphere's lowest point. Written without branches so the CUDA version can
copy it line for line.
"""

import numpy as np

from sim.model import JointType

from .dynamics import body_velocities, forward_kinematics


def contact_forces(model, params, q, qd, return_info=False):
    """Spatial contact force on each body, [nbody, 6] in body coordinates."""
    f_ext = np.zeros((model.nbody, 6))
    if model.ground_z is None or model.nsphere == 0:
        return (f_ext, {}) if return_info else f_ext

    R, p = forward_kinematics(model, q)
    v = body_velocities(model, q, qd)
    w_world = np.einsum("nij,nj->ni", R, v[:, :3])
    v_world = np.einsum("nij,nj->ni", R, v[:, 3:])   # velocity of each body origin

    b = model.sphere_body
    center = p[b] + np.einsum("nij,nj->ni", R[b], model.sphere_pos)
    point = center.copy()
    point[:, 2] -= model.sphere_radius
    arm = point - p[b]
    v_pt = v_world[b] + np.cross(w_world[b], arm)

    depth = model.sphere_radius - (center[:, 2] - model.ground_z)
    active = depth > 0.0
    vn = v_pt[:, 2]
    fn = np.where(active, np.maximum(0.0, params.contact_stiffness * depth
                                     - params.contact_damping * vn), 0.0)
    vt = v_pt[:, :2]
    slip = np.sqrt(np.sum(vt * vt, axis=1) + params.friction_vel ** 2)
    ft = -params.friction * fn[:, None] * vt / slip[:, None]

    F = np.column_stack([ft, fn])
    torque = np.cross(arm, F)
    for s in range(model.nsphere):
        Rb = R[b[s]]
        f_ext[b[s], :3] += Rb.T @ torque[s]
        f_ext[b[s], 3:] += Rb.T @ F[s]
    if return_info:
        return f_ext, {"depth": depth, "fn": fn, "ft": ft, "point": point}
    return f_ext


def joint_positions(model, q):
    """Scalar position of every hinge/slide dof's joint, NaN for free-joint dofs."""
    out = np.full(model.nv, np.nan)
    for i in range(model.nbody):
        if model.jnt_type[i] != JointType.FREE:
            out[model.body_dofadr[i]] = q[model.body_qadr[i]]
    return out


def actuator_forces(model, q, qd, ctrl):
    """Generalized forces from motor and position actuators (MuJoCo's semantics)."""
    out = np.zeros(model.nv)
    if model.nu == 0:
        return out
    ctrl = np.where(model.act_ctrllimited,
                    np.clip(ctrl, model.act_ctrlrange[:, 0], model.act_ctrlrange[:, 1]), ctrl)
    qj = joint_positions(model, q)[model.act_dof]
    gear = model.act_gear
    force = (model.act_gain * ctrl + model.act_bias[:, 0] + model.act_bias[:, 1] * gear * qj
             + model.act_bias[:, 2] * gear * qd[model.act_dof])
    force = np.where(model.act_forcelimited,
                     np.clip(force, model.act_forcerange[:, 0], model.act_forcerange[:, 1]), force)
    np.add.at(out, model.act_dof, gear * force)

    lim = model.jnt_actfrclimited
    if lim.any():
        dofs = model.body_dofadr[lim]
        out[dofs] = np.clip(out[dofs], model.jnt_actfrcrange[lim, 0], model.jnt_actfrcrange[lim, 1])
    return out


def passive_forces(model, params, q, qd):
    """Joint damping, smoothed dry friction, and joint limits as stiff one-sided springs."""
    tau = -model.dof_damping * qd
    tau -= model.dof_frictionloss * np.tanh(qd / params.frictionloss_vel)

    lim = model.jnt_limited & (model.jnt_type != JointType.FREE)
    if lim.any():
        dofs = model.body_dofadr[lim]
        qj = q[model.body_qadr[lim]]
        lo, hi = model.jnt_range[lim, 0], model.jnt_range[lim, 1]
        over = np.maximum(qj - hi, 0.0)
        under = np.maximum(lo - qj, 0.0)
        violated = (over > 0.0) | (under > 0.0)
        tau[dofs] += (params.limit_stiffness * (under - over)
                      - params.limit_damping * qd[dofs] * violated)
    return tau
