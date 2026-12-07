"""Load a MuJoCo MJCF file into flat, topologically sorted model arrays.

MuJoCo's own compiler parses the XML (default classes, includes, angle units, fromto,
inertia inferred from geoms, keyframes), so a file means exactly the same thing here as
it does in MuJoCo and MJX. This module then

* rejects features outside the v1 scope (ball joints, tendons, equality constraints, ...),
* fuses joint-less bodies into their parent (merging inertia and colliders), so every
  body the dynamics code sees has exactly one joint,
* converts everything into float64 NumPy arrays in the conventions below.

Conventions
-----------
Indexing
    Bodies are 0..nbody-1 with the world excluded. ``parent[i] < i``; roots have parent -1.
    MuJoCo already orders bodies this way, and keeping its order keeps ``q``/``qd``
    identical to MuJoCo's ``qpos``/``qvel`` layout, so state vectors pass between the two
    simulators unchanged.

Tree transform (at q = ref)
    A point with coordinates x_i in body i has coordinates
    ``x_p = body_rot[i] @ x_i + body_pos[i]`` in the parent (or world) frame.
    Featherstone's parent-to-child Plücker transform is E = body_rot[i].T, r = body_pos[i].

Joints (one per body)
    HINGE  rotation by (q - jnt_ref) about ``jnt_axis`` through ``jnt_anchor``, both in the
           body frame. Motion subspace at the body origin, [angular; linear]:
           S = [a; anchor x a].
    SLIDE  translation by (q - jnt_ref) along ``jnt_axis``. S = [0; a].
    FREE   q = [x, y, z, qw, qx, qy, qz]: world position and orientation of the body frame
           (body_pos = 0, body_rot = I). qd = [v_world(3), w_body(3)]: linear velocity of the
           body origin in world coordinates, angular velocity in body coordinates
           (MuJoCo's layout).

Inertia
    ``body_com`` and ``body_inertia`` (3x3, about the COM) are in body coordinates.
    ``body_spatial_inertia`` is the 6x6 Featherstone inertia about the body origin in
    [angular; linear] order: [[Ic + m c× c×ᵀ, m c×], [m c×ᵀ, m 1]].
    Armature is *not* folded in; it lives per DoF in ``dof_armature`` (MuJoCo adds it to
    the diagonal of the joint-space mass matrix).

Actuators (joint transmission only)
    length = gear * q, velocity = gear * qd
    force  = act_gain * ctrl + act_bias[0] + act_bias[1] * length + act_bias[2] * velocity
    ctrl is clipped to ``act_ctrlrange`` when ``act_ctrllimited``; force is clipped to
    ``act_forcerange`` when ``act_forcelimited``; generalized force = gear * force, then
    clipped to the joint's ``jnt_actfrcrange`` when ``jnt_actfrclimited``.
    POSITION actuators have act_gain = kp, act_bias = [0, -kp, -kv].

Collision
    Spheres only: a sphere geom is one sphere, a capsule is its two end spheres. Each
    sphere is (``sphere_body``, ``sphere_pos`` in body coordinates, ``sphere_radius``).
    Only geoms whose contype/conaffinity let them touch the floor plane are kept.
"""

from __future__ import annotations

import dataclasses
import enum
from pathlib import Path

import mujoco
import numpy as np

from .topology import is_topologically_sorted


class JointType(enum.IntEnum):
    # Values match mujoco.mjtJoint.
    FREE = 0
    SLIDE = 2
    HINGE = 3


class ActuatorType(enum.IntEnum):
    MOTOR = 0
    POSITION = 1


class UnsupportedFeature(ValueError):
    """The MJCF uses something outside the v1 scope."""


@dataclasses.dataclass(frozen=True, eq=False)
class Model:
    name: str
    nbody: int
    nq: int
    nv: int
    nu: int

    # Tree, shape [nbody, ...]
    body_name: tuple[str, ...]
    parent: np.ndarray            # int64 [nbody]
    body_pos: np.ndarray          # [nbody, 3]
    body_quat: np.ndarray         # [nbody, 4] wxyz
    body_rot: np.ndarray          # [nbody, 3, 3]

    # Inertia
    body_mass: np.ndarray         # [nbody]
    body_com: np.ndarray          # [nbody, 3]
    body_inertia: np.ndarray      # [nbody, 3, 3] about COM
    body_spatial_inertia: np.ndarray  # [nbody, 6, 6] about body origin

    # Joints (one per body)
    jnt_name: tuple[str, ...]
    jnt_type: np.ndarray          # int64 [nbody], JointType values
    jnt_axis: np.ndarray          # [nbody, 3] unit (zero for FREE)
    jnt_anchor: np.ndarray        # [nbody, 3]
    jnt_ref: np.ndarray           # [nbody]
    jnt_limited: np.ndarray       # bool [nbody]
    jnt_range: np.ndarray         # [nbody, 2]
    jnt_actfrclimited: np.ndarray  # bool [nbody]
    jnt_actfrcrange: np.ndarray   # [nbody, 2]
    body_qadr: np.ndarray         # int64 [nbody]
    body_nq: np.ndarray           # int64 [nbody]
    body_dofadr: np.ndarray       # int64 [nbody]
    body_nv: np.ndarray           # int64 [nbody]

    # Per DoF, shape [nv]
    dof_body: np.ndarray
    dof_damping: np.ndarray
    dof_armature: np.ndarray
    dof_frictionloss: np.ndarray

    # Collision spheres, shape [nsphere, ...]
    sphere_body: np.ndarray       # int64
    sphere_pos: np.ndarray        # [nsphere, 3] body coordinates
    sphere_radius: np.ndarray
    sphere_geom_id: np.ndarray    # MuJoCo geom id each sphere came from (debugging / tests)
    ground_z: float | None        # height of the +z floor plane, None if the file has none

    # Actuators, shape [nu, ...]
    act_name: tuple[str, ...]
    act_type: np.ndarray          # int64, ActuatorType values
    act_dof: np.ndarray           # int64
    act_gear: np.ndarray
    act_gain: np.ndarray
    act_bias: np.ndarray          # [nu, 3]
    act_ctrllimited: np.ndarray   # bool
    act_ctrlrange: np.ndarray     # [nu, 2]
    act_forcelimited: np.ndarray  # bool
    act_forcerange: np.ndarray    # [nu, 2]

    # Options and initial states
    timestep: float
    gravity: np.ndarray           # [3]
    qpos0: np.ndarray             # [nq]
    keyframes: dict[str, np.ndarray]

    # Bookkeeping
    mj_body_id: np.ndarray        # MuJoCo body id of each kept body
    fused_bodies: dict[str, str]  # MuJoCo body name -> kept body it was merged into ("world")
    skipped_geoms: tuple[str, ...]

    @property
    def nsphere(self) -> int:
        return len(self.sphere_radius)

    @property
    def act_kp(self) -> np.ndarray:
        """Position gain (0 for motors)."""
        return np.where(self.act_type == ActuatorType.POSITION, self.act_gain, 0.0)

    @property
    def act_kv(self) -> np.ndarray:
        """Velocity gain (0 for motors)."""
        return np.where(self.act_type == ActuatorType.POSITION, -self.act_bias[:, 2], 0.0)


# ---------------------------------------------------------------------------------------
# small rotation helpers (loader-internal)

def _quat2mat(q: np.ndarray) -> np.ndarray:
    out = np.empty(9)
    mujoco.mju_quat2Mat(out, np.asarray(q, dtype=np.float64))
    return out.reshape(3, 3)


def _mat2quat(R: np.ndarray) -> np.ndarray:
    out = np.empty(4)
    mujoco.mju_mat2Quat(out, np.ascontiguousarray(R, dtype=np.float64).reshape(9))
    return out


def _skew(v: np.ndarray) -> np.ndarray:
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def spatial_inertia(mass: float, com: np.ndarray, inertia_com: np.ndarray) -> np.ndarray:
    """6x6 inertia about the frame origin, [angular; linear] order."""
    cx = _skew(com)
    out = np.zeros((6, 6))
    out[:3, :3] = inertia_com + mass * cx @ cx.T
    out[:3, 3:] = mass * cx
    out[3:, :3] = mass * cx.T
    out[3:, 3:] = mass * np.eye(3)
    return out


def _combine_inertia(parts: list[tuple[float, np.ndarray, np.ndarray]]):
    """Merge (mass, com, inertia about com) parts expressed in one frame."""
    mass = sum(m for m, _, _ in parts)
    if mass <= 0.0:
        return 0.0, np.zeros(3), np.zeros((3, 3))
    com = sum(m * c for m, c, _ in parts) / mass
    inertia = np.zeros((3, 3))
    for m, c, I in parts:
        d = c - com
        inertia += I + m * (d @ d * np.eye(3) - np.outer(d, d))
    return mass, com, inertia


# ---------------------------------------------------------------------------------------

_COLLIDER_POLICIES = ("error", "skip")


def load_model(
    source: str | Path | mujoco.MjModel,
    *,
    unsupported_colliders: str = "error",
) -> Model:
    """Build a :class:`Model` from an MJCF path, an XML string, or a compiled ``MjModel``.

    ``unsupported_colliders``: what to do with box/cylinder/ellipsoid/mesh geoms that could
    touch the floor. "error" raises; "skip" drops them and lists them in ``skipped_geoms``.
    Convert such geoms to spheres in the MJCF (as planned for the G1 feet) to keep them.
    """
    if unsupported_colliders not in _COLLIDER_POLICIES:
        raise ValueError(f"unsupported_colliders must be one of {_COLLIDER_POLICIES}")
    m = _compile(source)
    _check_scope(m)

    def name(obj, i, fallback):
        return mujoco.mj_id2name(m, obj, i) or fallback

    # ---- fuse joint-less bodies, assign kept-body indices -------------------------------
    kept_of = np.full(m.nbody, -1, dtype=np.int64)       # MuJoCo body -> kept index (-1 = world)
    rot_to_kept = np.zeros((m.nbody, 3, 3))              # MuJoCo body frame in kept-body frame
    pos_to_kept = np.zeros((m.nbody, 3))
    rot_to_kept[0] = np.eye(3)

    parent, body_pos, body_rot, mj_body_id, body_names = [], [], [], [], []
    fused: dict[str, str] = {}
    for b in range(1, m.nbody):
        p = m.body_parentid[b]
        k = kept_of[p]
        R_kb = rot_to_kept[p] @ _quat2mat(m.body_quat[b])
        t_kb = rot_to_kept[p] @ m.body_pos[b] + pos_to_kept[p]
        bname = name(mujoco.mjtObj.mjOBJ_BODY, b, f"body{b}")

        if m.body_jntnum[b] == 0:
            kept_of[b], rot_to_kept[b], pos_to_kept[b] = k, R_kb, t_kb
            fused[bname] = "world" if k < 0 else body_names[k]
            continue

        j = m.body_jntadr[b]
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            if k >= 0:
                raise UnsupportedFeature(f"free joint on non-root body '{bname}'")
            R_kb, t_kb = np.eye(3), np.zeros(3)   # MuJoCo ignores body pos/quat under a free joint
        kept_of[b] = len(parent)
        rot_to_kept[b], pos_to_kept[b] = np.eye(3), np.zeros(3)
        parent.append(k)
        body_rot.append(R_kb)
        body_pos.append(t_kb)
        mj_body_id.append(b)
        body_names.append(bname)

    nbody = len(parent)
    parent = np.asarray(parent, dtype=np.int64)
    assert is_topologically_sorted(parent), "MuJoCo body order should already be topological"
    body_rot = np.asarray(body_rot).reshape(nbody, 3, 3)
    body_pos = np.asarray(body_pos).reshape(nbody, 3)
    body_quat = np.asarray([_mat2quat(R) for R in body_rot]).reshape(nbody, 4)
    mj_body_id = np.asarray(mj_body_id, dtype=np.int64)

    # ---- inertia ------------------------------------------------------------------------
    parts: list[list] = [[] for _ in range(nbody)]
    for b in range(1, m.nbody):
        k = kept_of[b]
        if k < 0 or m.body_mass[b] == 0.0:
            continue  # welded to the world: no effect on dynamics
        R, t = rot_to_kept[b], pos_to_kept[b]
        Ri = _quat2mat(m.body_iquat[b])
        I_b = Ri @ np.diag(m.body_inertia[b]) @ Ri.T
        parts[k].append((m.body_mass[b], R @ m.body_ipos[b] + t, R @ I_b @ R.T))
    combined = [_combine_inertia(p) for p in parts]
    body_mass = np.array([c[0] for c in combined])
    body_com = np.array([c[1] for c in combined]).reshape(nbody, 3)
    body_inertia = np.array([c[2] for c in combined]).reshape(nbody, 3, 3)
    body_spatial = np.array(
        [spatial_inertia(*c) for c in combined]).reshape(nbody, 6, 6)

    # ---- joints -------------------------------------------------------------------------
    jadr = m.body_jntadr[mj_body_id]
    jnt_type = m.jnt_type[jadr].astype(np.int64)
    is_free = jnt_type == JointType.FREE
    jnt_axis = np.where(is_free[:, None], 0.0, m.jnt_axis[jadr])
    jnt_anchor = np.where(is_free[:, None], 0.0, m.jnt_pos[jadr])
    body_qadr = m.jnt_qposadr[jadr].astype(np.int64)
    body_dofadr = m.jnt_dofadr[jadr].astype(np.int64)
    body_nq = np.where(is_free, 7, 1).astype(np.int64)
    body_nv = np.where(is_free, 6, 1).astype(np.int64)
    jnt_ref = np.where(is_free, 0.0, m.qpos0[body_qadr])
    if not (np.array_equal(body_qadr, np.cumsum(body_nq) - body_nq) and body_nq.sum() == m.nq):
        raise AssertionError("q layout no longer matches MuJoCo's qpos")
    dof_body = np.repeat(np.arange(nbody), body_nv)

    # ---- colliders ----------------------------------------------------------------------
    floors = [g for g in range(m.ngeom)
              if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE and m.geom_bodyid[g] == 0]
    if len(floors) > 1:
        raise UnsupportedFeature("more than one ground plane")
    ground_z = None
    if floors:
        f = floors[0]
        if not np.allclose(_quat2mat(m.geom_quat[f])[:, 2], [0.0, 0.0, 1.0]):
            raise UnsupportedFeature("ground plane normal must be +z")
        ground_z = float(m.geom_pos[f][2])

    # explicit <contact><pair> entries with the floor count too (the G1 MJX model turns off
    # contype/conaffinity everywhere and lists every floor contact as a pair)
    paired = set()
    if floors:
        for g1, g2 in zip(m.pair_geom1, m.pair_geom2):
            if g1 == floors[0]:
                paired.add(int(g2))
            elif g2 == floors[0]:
                paired.add(int(g1))

    def touches_floor(g):
        if floors:
            f = floors[0]
            return bool(g in paired or (m.geom_contype[g] & m.geom_conaffinity[f])
                        or (m.geom_conaffinity[g] & m.geom_contype[f]))
        return bool(m.geom_contype[g] or m.geom_conaffinity[g])

    s_body, s_pos, s_rad, s_geom, skipped = [], [], [], [], []
    for g in range(m.ngeom):
        if g in floors or not touches_floor(g):
            continue
        gname = name(mujoco.mjtObj.mjOBJ_GEOM, g, f"geom{g}")
        b = m.geom_bodyid[g]
        k = kept_of[b]
        if k < 0:
            skipped.append(gname)   # static world geometry; only robot-vs-floor is simulated
            continue
        R = rot_to_kept[b] @ _quat2mat(m.geom_quat[g])
        c = rot_to_kept[b] @ m.geom_pos[g] + pos_to_kept[b]
        gtype = m.geom_type[g]
        if gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
            centers = [c]
        elif gtype == mujoco.mjtGeom.mjGEOM_CAPSULE:
            half = m.geom_size[g][1] * R[:, 2]
            centers = [c - half, c + half]
        elif unsupported_colliders == "skip":
            skipped.append(gname)
            continue
        else:
            raise UnsupportedFeature(
                f"geom '{gname}' ({mujoco.mjtGeom(gtype).name}) can touch the floor; only "
                "spheres and capsules are supported. Convert it to spheres or pass "
                "unsupported_colliders='skip'.")
        for center in centers:
            s_body.append(k)
            s_pos.append(center)
            s_rad.append(m.geom_size[g][0])
            s_geom.append(g)

    # ---- actuators ----------------------------------------------------------------------
    act_type, act_dof = [], []
    for a in range(m.nu):
        aname = name(mujoco.mjtObj.mjOBJ_ACTUATOR, a, f"actuator{a}")
        if int(m.actuator_trntype[a]) not in (int(mujoco.mjtTrn.mjTRN_JOINT), int(mujoco.mjtTrn.mjTRN_JOINTINPARENT)):
            raise UnsupportedFeature(f"actuator '{aname}': only joint transmission is supported")
        if m.actuator_dyntype[a] != mujoco.mjtDyn.mjDYN_NONE:
            raise UnsupportedFeature(f"actuator '{aname}': activation dynamics not supported")
        j = m.actuator_trnid[a][0]
        if int(m.jnt_type[j]) not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            raise UnsupportedFeature(f"actuator '{aname}': must drive a hinge or slide joint")
        gain, bias = m.actuator_gainprm[a], m.actuator_biasprm[a]
        if m.actuator_gaintype[a] != mujoco.mjtGain.mjGAIN_FIXED:
            raise UnsupportedFeature(f"actuator '{aname}': only fixed gain is supported")
        if m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_NONE:
            act_type.append(ActuatorType.MOTOR)
        elif (m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE and bias[0] == 0.0
              and np.isclose(bias[1], -gain[0]) and bias[2] <= 0.0):
            act_type.append(ActuatorType.POSITION)
        else:
            raise UnsupportedFeature(
                f"actuator '{aname}': only motor and position (kp, kv) actuators are supported "
                "(dampratio is not)")
        act_dof.append(m.jnt_dofadr[j])

    biastype = m.actuator_biastype
    act_bias = np.where((biastype == mujoco.mjtBias.mjBIAS_NONE)[:, None], 0.0,
                        m.actuator_biasprm[:, :3])

    keyframes = {name(mujoco.mjtObj.mjOBJ_KEY, k, f"key{k}"): m.key_qpos[k].copy()
                 for k in range(m.nkey)}

    def arr(x, dtype=np.float64, shape=None):
        a = np.asarray(x, dtype=dtype)
        return a.reshape(shape) if shape is not None else a

    return Model(
        name=_model_name(m),
        nbody=nbody, nq=m.nq, nv=m.nv, nu=m.nu,
        body_name=tuple(body_names),
        parent=parent, body_pos=body_pos, body_quat=body_quat, body_rot=body_rot,
        body_mass=body_mass, body_com=body_com, body_inertia=body_inertia,
        body_spatial_inertia=body_spatial,
        jnt_name=tuple(name(mujoco.mjtObj.mjOBJ_JOINT, j, f"joint{j}") for j in jadr),
        jnt_type=jnt_type, jnt_axis=arr(jnt_axis, shape=(nbody, 3)),
        jnt_anchor=arr(jnt_anchor, shape=(nbody, 3)), jnt_ref=arr(jnt_ref),
        jnt_limited=m.jnt_limited[jadr].astype(bool),
        jnt_range=arr(m.jnt_range[jadr], shape=(nbody, 2)),
        jnt_actfrclimited=m.jnt_actfrclimited[jadr].astype(bool),
        jnt_actfrcrange=arr(m.jnt_actfrcrange[jadr], shape=(nbody, 2)),
        body_qadr=body_qadr, body_nq=body_nq, body_dofadr=body_dofadr, body_nv=body_nv,
        dof_body=dof_body.astype(np.int64),
        dof_damping=m.dof_damping.copy(), dof_armature=m.dof_armature.copy(),
        dof_frictionloss=m.dof_frictionloss.copy(),
        sphere_body=arr(s_body, np.int64), sphere_pos=arr(s_pos, shape=(len(s_rad), 3)),
        sphere_radius=arr(s_rad), sphere_geom_id=arr(s_geom, np.int64), ground_z=ground_z,
        act_name=tuple(name(mujoco.mjtObj.mjOBJ_ACTUATOR, a, f"actuator{a}") for a in range(m.nu)),
        act_type=arr(act_type, np.int64), act_dof=arr(act_dof, np.int64),
        act_gear=m.actuator_gear[:, 0].copy(), act_gain=m.actuator_gainprm[:, 0].copy(),
        act_bias=arr(act_bias, shape=(m.nu, 3)),
        act_ctrllimited=m.actuator_ctrllimited.astype(bool),
        act_ctrlrange=arr(m.actuator_ctrlrange, shape=(m.nu, 2)),
        act_forcelimited=m.actuator_forcelimited.astype(bool),
        act_forcerange=arr(m.actuator_forcerange, shape=(m.nu, 2)),
        timestep=float(m.opt.timestep), gravity=m.opt.gravity.copy(), qpos0=m.qpos0.copy(),
        keyframes=keyframes,
        mj_body_id=mj_body_id, fused_bodies=fused, skipped_geoms=tuple(skipped),
    )


def _compile(source) -> mujoco.MjModel:
    if isinstance(source, mujoco.MjModel):
        return source
    if isinstance(source, Path) or (isinstance(source, str) and not source.lstrip().startswith("<")):
        return mujoco.MjModel.from_xml_path(str(source))
    return mujoco.MjModel.from_xml_string(source)


def _model_name(m: mujoco.MjModel) -> str:
    # The model name is the first null-terminated string in m.names.
    return bytes(m.names).split(b"\0", 1)[0].decode()


def _check_scope(m: mujoco.MjModel) -> None:
    problems = []
    if m.neq:
        problems.append("equality constraints")
    if m.ntendon:
        problems.append("tendons")
    if m.nmocap:
        problems.append("mocap bodies")
    if getattr(m, "nflex", 0):
        problems.append("flex objects")
    if np.any(m.jnt_type == mujoco.mjtJoint.mjJNT_BALL):
        problems.append("ball joints")
    if np.any(m.body_jntnum > 1):
        bad = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in np.flatnonzero(m.body_jntnum > 1)]
        problems.append(f"bodies with more than one joint: {bad}")
    if np.any(m.jnt_stiffness != 0.0):
        problems.append("joint springs (stiffness)")
    if problems:
        raise UnsupportedFeature("MJCF uses features outside v1 scope: " + "; ".join(problems))


def with_position_gains(model: Model, kp, kv) -> Model:
    """Copy of `model` with new gains on its position actuators (motors are left alone).

    kp, kv: scalars or [nu] arrays.
    """
    pos = model.act_type == ActuatorType.POSITION
    kp = np.where(pos, np.broadcast_to(kp, (model.nu,)), model.act_gain)
    kv = np.broadcast_to(kv, (model.nu,))
    bias = model.act_bias.copy()
    bias[pos, 1] = -kp[pos]
    bias[pos, 2] = -kv[pos]
    return dataclasses.replace(model, act_gain=kp.astype(float), act_bias=bias)
