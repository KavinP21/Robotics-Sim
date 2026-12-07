"""The MuJoCo ground-truth helpers must be self-consistent before anything is tested against them."""

import numpy as np
import pytest

from helpers import ALL_MODELS, ASSETS, random_q, random_qd
from sim import mjref
from sim.model import load_model


@pytest.mark.parametrize("name", ALL_MODELS)
def test_equation_of_motion(name):
    model = load_model(ASSETS / name)
    m = mjref.comparison_model(ASSETS / name)
    rng = np.random.default_rng(0)
    for _ in range(10):
        q, qd, tau = random_q(model, rng), random_qd(model, rng), rng.normal(size=model.nv)
        qdd = mjref.qacc(m, q, qd, tau)
        M, C = mjref.mass_matrix(m, q), mjref.bias_force(m, q, qd)
        np.testing.assert_allclose(M @ qdd + C, tau, atol=1e-9)
        np.testing.assert_allclose(mjref.inverse_dynamics(m, q, qd, qdd), tau, atol=1e-9)
        np.testing.assert_allclose(M, M.T, atol=1e-12)


def test_rollout_is_semi_implicit_euler():
    m = mjref.comparison_model(ASSETS / "chain5.xml")
    rng = np.random.default_rng(1)
    q0, qd0 = rng.uniform(-1, 1, m.nq), rng.normal(size=m.nv)
    tau = rng.normal(size=(5, m.nv))
    qs, qds = mjref.rollout(m, q0, qd0, tau)
    q, qd = q0.copy(), qd0.copy()
    for t in range(5):
        qd = qd + m.opt.timestep * mjref.qacc(m, q, qd, tau[t])
        q = q + m.opt.timestep * qd
        np.testing.assert_allclose(qds[t + 1], qd, atol=1e-12)
        np.testing.assert_allclose(qs[t + 1], q, atol=1e-12)
