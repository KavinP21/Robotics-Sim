"""The loader's arrays must describe the same robot MuJoCo compiles from the same file.

Kinematics, velocities, kinetic energy (i.e. the spatial inertias) and actuator forces are
recomputed from the loader output with naive code in helpers.py and compared to MuJoCo.
"""

import mujoco
import numpy as np
import pytest

from helpers import (
    ALL_MODELS, ANT, ASSETS, G1_SCENE, actuator_generalized_force, body_poses, body_velocities,
    kinetic_energy, random_q, random_qd,
)
from sim import mjref
from sim.model import ActuatorType, JointType, UnsupportedFeature, is_topologically_sorted, load_model

N_STATES = 25


def _mj(path):
    m = mujoco.MjModel.from_xml_path(str(path))
    return m, mujoco.MjData(m)


@pytest.fixture(params=[ASSETS / n for n in ALL_MODELS] + [ANT, G1_SCENE], ids=lambda p: p.name)
def models(request):
    path = request.param
    model = load_model(path)
    object.__setattr__(model, "_path", path)   # handy for tests that need to recompile
    return model, *_mj(path)


def test_structure(models):
    model, m, _ = models
    assert is_topologically_sorted(model.parent)
    assert model.nq == m.nq and model.nv == m.nv and model.nu == m.nu
    assert model.body_nq.sum() == model.nq and model.body_nv.sum() == model.nv
    np.testing.assert_allclose(np.linalg.norm(model.body_quat, axis=1), 1.0)
    for i in range(model.nbody):
        if model.jnt_type[i] != JointType.FREE:
            np.testing.assert_allclose(np.linalg.norm(model.jnt_axis[i]), 1.0)
    I6 = model.body_spatial_inertia
    np.testing.assert_allclose(I6, I6.transpose(0, 2, 1), atol=1e-15)
    assert np.all(np.linalg.eigvalsh(I6) > 0)


def test_forward_kinematics_matches_mujoco(models):
    model, m, d = models
    rng = np.random.default_rng(1)
    for _ in range(N_STATES):
        q = random_q(model, rng)
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        R, p = body_poses(model, q)
        np.testing.assert_allclose(p, d.xpos[model.mj_body_id], atol=1e-12)
        np.testing.assert_allclose(R, d.xmat[model.mj_body_id].reshape(-1, 3, 3), atol=1e-12)


def test_collision_spheres_match_mujoco_geoms(models):
    model, m, d = models
    rng = np.random.default_rng(2)
    for _ in range(N_STATES):
        q = random_q(model, rng)
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        R, p = body_poses(model, q)
        centers = p[model.sphere_body] + np.einsum("nij,nj->ni", R[model.sphere_body], model.sphere_pos)
        for s, g in enumerate(model.sphere_geom_id):
            np.testing.assert_allclose(model.sphere_radius[s], m.geom_size[g][0])
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
                expected = [d.geom_xpos[g]]
            else:
                half = m.geom_size[g][1] * d.geom_xmat[g].reshape(3, 3)[:, 2]
                expected = [d.geom_xpos[g] - half, d.geom_xpos[g] + half]
            assert min(np.linalg.norm(centers[s] - e) for e in expected) < 1e-12


def test_velocities_match_mujoco(models):
    model, m, d = models
    rng = np.random.default_rng(3)
    res = np.zeros(6)
    for _ in range(N_STATES):
        q, qd = random_q(model, rng), random_qd(model, rng)
        d.qpos[:], d.qvel[:] = q, qd
        mujoco.mj_forward(m, d)
        w, v = body_velocities(model, q, qd)
        for i, b in enumerate(model.mj_body_id):
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, b, res, 0)
            np.testing.assert_allclose(res[:3], w[i], atol=1e-11)
            np.testing.assert_allclose(res[3:], v[i], atol=1e-11)


def test_kinetic_energy_matches_mujoco_mass_matrix(models):
    """½ qdᵀ (M - diag(armature)) qd == Σ ½ Vᵀ I V: checks inertia, fusion and S together."""
    model, m, _ = models
    mc = mjref.comparison_model(model._path)
    rng = np.random.default_rng(4)
    for _ in range(N_STATES):
        q, qd = random_q(model, rng), random_qd(model, rng)
        M = mjref.mass_matrix(mc, q) - np.diag(model.dof_armature)
        np.testing.assert_allclose(kinetic_energy(model, q, qd), 0.5 * qd @ M @ qd, rtol=1e-10)


def test_mass_is_conserved_by_fusion(models):
    model, m, _ = models
    welded = [b for b in range(1, m.nbody)
              if model.fused_bodies.get(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)) == "world"]
    np.testing.assert_allclose(model.body_mass.sum(), m.body_mass[1:].sum() - m.body_mass[welded].sum())


def test_actuator_forces_match_mujoco(models):
    model, m, d = models
    if model.nu == 0:
        pytest.skip("no actuators")
    rng = np.random.default_rng(5)
    for _ in range(N_STATES):
        q, qd = random_q(model, rng), random_qd(model, rng)
        ctrl = rng.uniform(-1.5, 1.5, size=model.nu) * np.maximum(1.0, np.abs(model.act_ctrlrange).max(1))
        d.qpos[:], d.qvel[:], d.ctrl[:] = q, qd, ctrl
        mujoco.mj_forward(m, d)
        np.testing.assert_allclose(actuator_generalized_force(model, q, qd, ctrl), d.qfrc_actuator, atol=1e-10)


# ---- specific models -------------------------------------------------------------------

def test_pendulum_values():
    model = load_model(ASSETS / "pendulum.xml")
    assert model.parent.tolist() == [-1]
    assert model.jnt_type[0] == JointType.HINGE
    np.testing.assert_allclose(model.jnt_axis[0], [0, 1, 0])
    np.testing.assert_allclose(model.body_pos[0], [0, 0, 2])
    np.testing.assert_allclose(model.body_mass, [1.0])
    np.testing.assert_allclose(model.body_com[0], [0, 0, -0.5])
    np.testing.assert_allclose(model.gravity, [0, 0, -9.81])
    assert model.timestep == 0.002 and model.nsphere == 0 and model.ground_z is None
    assert model.act_type.tolist() == [ActuatorType.MOTOR]


def test_chain5_fuses_bracket_and_base():
    model = load_model(ASSETS / "chain5.xml")
    assert model.body_name == ("link1", "link2", "link3", "link4", "link5")
    assert model.fused_bodies == {"base": "world", "bracket": "link2"}
    np.testing.assert_allclose(model.jnt_ref[2], np.deg2rad(15))
    np.testing.assert_allclose(model.dof_armature, [0.05, 0.01, 0.01, 0.05, 0.01])


def test_floating_model():
    model = load_model(ASSETS / "floating.xml")
    assert model.jnt_type[0] == JointType.FREE and model.parent[0] == -1
    np.testing.assert_allclose(model.body_pos[0], 0)
    np.testing.assert_allclose(model.body_rot[0], np.eye(3))
    assert model.ground_z == 0.0
    assert model.fused_bodies == {"foot_l": "shin_l"}
    assert model.nsphere == 14  # 5 capsules x 2 ends + head + slider + 2 foot spheres
    np.testing.assert_allclose(model.act_kp[:3], [40, 60, 40])
    np.testing.assert_allclose(model.act_kv[:3], [1.5, 2, 1.5])
    assert set(model.keyframes) == {"crouch"}


def test_g1_colliders_come_from_floor_pairs():
    """The MJX G1 turns off contype/conaffinity and lists floor contacts as <pair>s."""
    model = load_model(G1_SCENE)
    assert model.nbody == 30 and model.nv == 35 and model.nu == 29
    m = mujoco.MjModel.from_xml_path(str(G1_SCENE))
    floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    partners = {int(g) for g1, g2 in zip(m.pair_geom1, m.pair_geom2) for g in (g1, g2)
                if floor in (g1, g2) and g != floor}
    assert set(model.sphere_geom_id.tolist()) == partners
    foot = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "left_foot_box_collision")
    assert foot not in model.sphere_geom_id    # only collides with the other foot


# ---- scope checks ----------------------------------------------------------------------

def _xml(body, extra=""):
    return f"<mujoco><worldbody><geom type='plane' size='1 1 1'/>{body}</worldbody>{extra}</mujoco>"


@pytest.mark.parametrize("xml", [
    _xml("<body><joint type='ball'/><geom size='0.1'/></body>"),
    _xml("<body><joint axis='1 0 0'/><joint axis='0 1 0'/><geom size='0.1'/></body>"),
    _xml("<body><joint stiffness='3'/><geom size='0.1'/></body>"),
    _xml("<body name='a'><freejoint/><geom size='0.1'/></body><body name='b'><freejoint/><geom size='0.1'/></body>",
         "<equality><weld body1='a' body2='b'/></equality>"),
])
def test_rejects_out_of_scope_features(xml):
    with pytest.raises(UnsupportedFeature):
        load_model(xml)


def test_box_collider_policy():
    xml = _xml("<body><freejoint/><geom name='foot' type='box' size='0.1 0.05 0.02'/></body>")
    with pytest.raises(UnsupportedFeature, match="foot"):
        load_model(xml)
    model = load_model(xml, unsupported_colliders="skip")
    assert model.skipped_geoms == ("foot",) and model.nsphere == 0
