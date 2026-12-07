"""Batched torch backend vs the fp64 reference."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from helpers import ALL_MODELS, ANT, ASSETS, G1_SCENE, random_q, random_qd  # noqa: E402
from sim.model import load_model  # noqa: E402
from sim.params import SimParams  # noqa: E402
from sim.reference import dynamics as ref_dyn  # noqa: E402
from sim.reference import forces as ref_forces  # noqa: E402
from sim.reference import integrator as ref_int  # noqa: E402
from sim.torch_impl import TorchModel  # noqa: E402
from sim.torch_impl import dynamics, forces, integrator  # noqa: E402

PATHS = [ASSETS / n for n in ALL_MODELS] + [ANT, G1_SCENE]
B = 8


@pytest.fixture(params=PATHS, ids=lambda p: p.name, scope="module")
def models(request):
    model = load_model(request.param)
    return model, TorchModel(model, dtype=torch.float64)


def batch(model, seed, near_ground=False):
    rng = np.random.default_rng(seed)
    q = np.stack([random_q(model, rng) for _ in range(B)])
    qd = np.stack([random_qd(model, rng) for _ in range(B)])
    if near_ground and model.jnt_type[0] == 0:
        q[:, 2] = rng.uniform(0.0, 0.5, size=B)    # put the base low enough that things touch
    return q, qd


def t(x):
    return torch.as_tensor(x, dtype=torch.float64)


def test_aba_matches_reference(models):
    model, tm = models
    q, qd = batch(model, 0)
    tau = np.random.default_rng(1).normal(size=(B, model.nv))
    fext = np.random.default_rng(2).normal(size=(B, model.nbody, 6))
    got = dynamics.aba(tm, t(q), t(qd), t(tau), t(fext)).numpy()
    for k in range(B):
        np.testing.assert_allclose(got[k], ref_dyn.aba(model, q[k], qd[k], tau[k], fext[k]), atol=1e-9)


def test_kinematics_match_reference(models):
    model, tm = models
    q, qd = batch(model, 3)
    R, p = dynamics.forward_kinematics(tm, t(q))
    v = dynamics.body_velocities(tm, t(q), t(qd))
    for k in range(B):
        Rr, pr = ref_dyn.forward_kinematics(model, q[k])
        np.testing.assert_allclose(R[k].numpy(), Rr, atol=1e-12)
        np.testing.assert_allclose(p[k].numpy(), pr, atol=1e-12)
        np.testing.assert_allclose(v[k].numpy(), ref_dyn.body_velocities(model, q[k], qd[k]), atol=1e-12)


def test_forces_match_reference(models):
    model, tm = models
    P = SimParams()
    q, qd = batch(model, 4, near_ground=True)
    ctrl = np.random.default_rng(5).uniform(-2, 2, size=(B, model.nu))
    fc = forces.contact_forces(tm, P, t(q), t(qd)).numpy()
    fa = forces.actuator_forces(tm, t(q), t(qd), t(ctrl)).numpy()
    fp = forces.passive_forces(tm, P, t(q), t(qd)).numpy()
    for k in range(B):
        np.testing.assert_allclose(fc[k], ref_forces.contact_forces(model, P, q[k], qd[k]), atol=1e-9)
        np.testing.assert_allclose(fa[k], ref_forces.actuator_forces(model, q[k], qd[k], ctrl[k]), atol=1e-10)
        np.testing.assert_allclose(fp[k], ref_forces.passive_forces(model, P, q[k], qd[k]), atol=1e-10)


def test_control_step_matches_reference(models):
    model, tm = models
    P = SimParams()
    key = next(iter(model.keyframes.values()), model.qpos0)
    q0 = np.tile(key, (B, 1))
    if model.jnt_type[0] == 0:          # floating base: drop from slightly different heights
        q0[:, 2] += np.linspace(0, 0.05, B)
    qd0 = np.random.default_rng(6).normal(scale=0.3, size=(B, model.nv))
    ctrl = np.random.default_rng(7).uniform(-1, 1, size=(B, model.nu))
    q, qd = integrator.step(tm, P, t(q0), t(qd0), t(ctrl))
    for k in range(B):
        qr, qdr = ref_int.step(model, P, q0[k], qd0[k], ctrl[k])
        np.testing.assert_allclose(q[k].numpy(), qr, atol=1e-9)
        np.testing.assert_allclose(qd[k].numpy(), qdr, atol=1e-7)


@pytest.mark.parametrize("name", ["pendulum.xml", "chain5.xml"])
def test_fp32_contact_free_rollout(name):
    """fp32 batched backend stays within 1e-4 rad of the fp64 reference over 100 steps."""
    model = load_model(ASSETS / name)
    tm = TorchModel(model, dtype=torch.float32)
    P = SimParams(substeps=1, dt=model.timestep)
    rng = np.random.default_rng(8)
    q0 = np.stack([random_q(model, rng) for _ in range(B)])
    qd0 = np.stack([random_qd(model, rng, scale=1.0) for _ in range(B)])
    q32, qd32 = torch.tensor(q0, dtype=torch.float32), torch.tensor(qd0, dtype=torch.float32)
    ctrl = torch.zeros(B, model.nu)
    worst = 0.0
    q, qd = q0.copy(), qd0.copy()
    for _ in range(100):
        q32, qd32 = integrator.step(tm, P, q32, qd32, ctrl)
        for k in range(B):
            q[k], qd[k] = ref_int.step(model, P, q[k], qd[k], np.zeros(model.nu))
        worst = max(worst, np.abs(q32.numpy() - q).max())
    assert worst < 1e-4, worst
