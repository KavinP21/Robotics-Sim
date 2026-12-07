"""Test helpers: random states, plus a plain rotation-matrix FK used to check the
loader's conventions against MuJoCo. No spatial algebra here on purpose, so it doesn't
share bugs with sim/reference."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from sim.model import JointType, Model

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets" / "test_models"
G1_SCENE = ROOT / "assets" / "unitree_g1" / "scene_mjx.xml"
ANT = ROOT / "assets" / "ant" / "ant.xml"
FIXED_BASE = ["pendulum.xml", "chain5.xml"]
FLOATING_BASE = ["floating.xml"]
ALL_MODELS = FIXED_BASE + FLOATING_BASE


def random_quat(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


def random_q(model: Model, rng: np.random.Generator) -> np.ndarray:
    q = np.empty(model.nq)
    for i in range(model.nbody):
        a = model.body_qadr[i]
        if model.jnt_type[i] == JointType.FREE:
            q[a:a + 3] = rng.uniform(-1.0, 1.0, size=3)
            q[a + 3:a + 7] = random_quat(rng)
        else:
            q[a] = rng.uniform(-np.pi, np.pi)
    return q


def random_qd(model: Model, rng: np.random.Generator, scale: float = 2.0) -> np.ndarray:
    return rng.normal(scale=scale, size=model.nv)


def _quat2mat(q):
    out = np.empty(9)
    mujoco.mju_quat2Mat(out, np.asarray(q, dtype=np.float64) / np.linalg.norm(q))
    return out.reshape(3, 3)


def _rodrigues(axis, angle):
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def body_poses(model: Model, q: np.ndarray):
    """World rotation [nbody,3,3] and origin [nbody,3] of every body."""
    R = np.zeros((model.nbody, 3, 3))
    p = np.zeros((model.nbody, 3))
    for i in range(model.nbody):
        a, t, par = model.body_qadr[i], model.jnt_type[i], model.parent[i]
        if t == JointType.FREE:
            p[i], R[i] = q[a:a + 3], _quat2mat(q[a + 3:a + 7])
            continue
        Rp, pp = (np.eye(3), np.zeros(3)) if par < 0 else (R[par], p[par])
        R0 = Rp @ model.body_rot[i]
        p0 = Rp @ model.body_pos[i] + pp
        angle = q[a] - model.jnt_ref[i]
        if t == JointType.HINGE:
            R[i] = R0 @ _rodrigues(model.jnt_axis[i], angle)
            anchor = p0 + R0 @ model.jnt_anchor[i]
            p[i] = anchor - R[i] @ model.jnt_anchor[i]
        else:
            R[i], p[i] = R0, p0 + R0 @ model.jnt_axis[i] * angle
    return R, p


def body_velocities(model: Model, q: np.ndarray, qd: np.ndarray):
    """World-frame angular velocity and linear velocity of each body origin."""
    R, p = body_poses(model, q)
    w = np.zeros((model.nbody, 3))
    v = np.zeros((model.nbody, 3))
    for i in range(model.nbody):
        d, t, par = model.body_dofadr[i], model.jnt_type[i], model.parent[i]
        if t == JointType.FREE:
            v[i], w[i] = qd[d:d + 3], R[i] @ qd[d + 3:d + 6]
            continue
        wp, vp, pp = (np.zeros(3),) * 3 if par < 0 else (w[par], v[par], p[par])
        v_attached = vp + np.cross(wp, p[i] - pp)
        axis_w = R[i] @ model.jnt_axis[i]
        if t == JointType.HINGE:
            anchor = p[i] + R[i] @ model.jnt_anchor[i]
            w[i] = wp + axis_w * qd[d]
            v[i] = v_attached + np.cross(axis_w * qd[d], p[i] - anchor)
        else:
            w[i], v[i] = wp, v_attached + axis_w * qd[d]
    return w, v


def kinetic_energy(model: Model, q: np.ndarray, qd: np.ndarray) -> float:
    """Sum of 0.5 Vᵀ I V over bodies, using the loader's spatial inertias (no armature)."""
    R, _ = body_poses(model, q)
    w, v = body_velocities(model, q, qd)
    ke = 0.0
    for i in range(model.nbody):
        V = np.concatenate([R[i].T @ w[i], R[i].T @ v[i]])
        ke += 0.5 * V @ model.body_spatial_inertia[i] @ V
    return ke


def actuator_generalized_force(model: Model, q, qd, ctrl) -> np.ndarray:
    """Generalized force from the actuator parameters, following the mjcf.py docstring."""
    ctrl = np.where(model.act_ctrllimited,
                    np.clip(ctrl, model.act_ctrlrange[:, 0], model.act_ctrlrange[:, 1]), ctrl)
    qa = np.array([q[model.body_qadr[model.dof_body[d]]] for d in model.act_dof])
    length = model.act_gear * qa
    vel = model.act_gear * qd[model.act_dof]
    force = (model.act_gain * ctrl + model.act_bias[:, 0] + model.act_bias[:, 1] * length
             + model.act_bias[:, 2] * vel)
    force = np.where(model.act_forcelimited,
                     np.clip(force, model.act_forcerange[:, 0], model.act_forcerange[:, 1]), force)
    out = np.zeros(model.nv)
    np.add.at(out, model.act_dof, model.act_gear * force)
    for i in np.flatnonzero(model.jnt_actfrclimited):
        d = model.body_dofadr[i]
        out[d] = np.clip(out[d], *model.jnt_actfrcrange[i])
    return out
