"""Reference dynamics vs MuJoCo, plus the M0 exit checks:

* ABA and CRBA + RNEA agree to 1e-9 on 1000 random states
* pendulum and 5-link chain track MuJoCo (Euler, damping off) to 1e-6 rad over 100 steps
"""

import numpy as np
import pytest

from helpers import ALL_MODELS, ASSETS, FIXED_BASE, random_q, random_qd
from sim import mjref
from sim.model import load_model
from sim.reference.dynamics import aba, crba, rnea

pytestmark = pytest.mark.reference



@pytest.fixture(params=ALL_MODELS, scope="module")
def setup(request):
    path = ASSETS / request.param
    return load_model(path), mjref.comparison_model(path)


def _states(model, n, seed):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        yield random_q(model, rng), random_qd(model, rng), rng.normal(scale=5.0, size=model.nv)


def test_crba_matches_mujoco(setup):
    model, m = setup
    for q, _, _ in _states(model, 50, 0):
        np.testing.assert_allclose(crba(model, q), mjref.mass_matrix(m, q), atol=1e-10)


def test_rnea_matches_mujoco(setup):
    model, m = setup
    for q, qd, qdd in _states(model, 50, 1):
        np.testing.assert_allclose(rnea(model, q, qd, qdd), mjref.inverse_dynamics(m, q, qd, qdd), atol=1e-9)


def test_aba_matches_mujoco(setup):
    model, m = setup
    for q, qd, tau in _states(model, 50, 2):
        np.testing.assert_allclose(aba(model, q, qd, tau), mjref.qacc(m, q, qd, tau), atol=1e-9)


def test_aba_matches_crba_rnea(setup):
    """M0 exit: ABA vs M^-1 (tau - C) to 1e-9 over 1000 random states."""
    model, _ = setup
    worst = 0.0
    for q, qd, tau in _states(model, 1000, 3):
        C = rnea(model, q, qd, np.zeros(model.nv))
        expected = np.linalg.solve(crba(model, q), tau - C)
        worst = max(worst, np.abs(aba(model, q, qd, tau) - expected).max())
    assert worst < 1e-9, f"max |ABA - M⁻¹(τ - C)| = {worst:.3e}"


@pytest.mark.parametrize("name", FIXED_BASE)
@pytest.mark.parametrize("torque", ["zero", "random"])
def test_rollout_matches_mujoco(name, torque):
    """M0 exit: 100 semi-implicit Euler steps within 1e-6 rad of MuJoCo."""
    model, m = load_model(ASSETS / name), mjref.comparison_model(ASSETS / name)
    rng = np.random.default_rng(4)
    q, qd = random_q(model, rng), random_qd(model, rng, scale=1.0)
    tau = np.zeros((100, model.nv)) if torque == "zero" else rng.normal(size=(100, model.nv))
    qs_mj, _ = mjref.rollout(m, q, qd, tau)
    dt = m.opt.timestep
    worst = 0.0
    for t in range(100):
        qd = qd + dt * aba(model, q, qd, tau[t])   # hinge-only models: q integrates directly
        q = q + dt * qd
        worst = max(worst, np.abs(q - qs_mj[t + 1]).max())
    assert worst < 1e-6, f"max joint-angle error over 100 steps = {worst:.3e} rad"
