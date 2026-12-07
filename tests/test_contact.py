import dataclasses

import numpy as np
import pytest

from helpers import ASSETS
from sim.model import load_model
from sim.params import SimParams
from sim.reference import forces, integrator

BALL = ASSETS / "sphere.xml"


@pytest.fixture(scope="module")
def ball():
    return load_model(BALL)


def resting_state(model, params, extra_depth=0.0):
    q = model.qpos0.copy()
    weight = -model.gravity[2] * model.body_mass[0]
    q[2] = model.sphere_radius[0] - weight / params.contact_stiffness - extra_depth
    return q, np.zeros(model.nv)


def test_normal_force_is_spring(ball):
    P = SimParams()
    q, qd = resting_state(ball, P, extra_depth=0.002)
    _, info = forces.contact_forces(ball, P, q, qd, return_info=True)
    depth = info["depth"][0]
    assert info["fn"][0] == pytest.approx(P.contact_stiffness * depth)
    np.testing.assert_allclose(info["ft"], 0.0)


def test_no_force_when_separating_or_airborne(ball):
    P = SimParams()
    q, qd = resting_state(ball, P)
    qd[2] = 5.0   # moving up fast: damping term cancels the spring
    assert forces.contact_forces(ball, P, q, qd, return_info=True)[1]["fn"][0] == 0.0
    q[2] = 1.0
    np.testing.assert_allclose(forces.contact_forces(ball, P, q, np.zeros(6)), 0.0)


def test_friction_opposes_slip_and_saturates(ball):
    P = SimParams()
    q, qd = resting_state(ball, P)
    qd[0], qd[1] = 3.0, -4.0
    _, info = forces.contact_forces(ball, P, q, qd, return_info=True)
    ft, fn = info["ft"][0], info["fn"][0]
    np.testing.assert_allclose(ft / np.linalg.norm(ft), [-0.6, 0.8], atol=1e-12)
    assert np.linalg.norm(ft) == pytest.approx(P.friction * fn, rel=1e-3)


def test_rolling_sphere_on_incline(ball):
    """Solid sphere rolling without slip accelerates at (5/7) g sin(theta)."""
    theta = np.radians(10)
    g = 9.81
    model = dataclasses.replace(ball, gravity=np.array([g * np.sin(theta), 0.0, -g * np.cos(theta)]))
    P = SimParams()
    q, qd = resting_state(model, P)
    v = []
    for _ in range(60):
        q, qd = integrator.step(model, P, q, qd, np.zeros(0))
        v.append(qd[0])
    t = np.arange(1, 61) * P.control_dt
    accel = np.polyfit(t[10:], v[10:], 1)[0]
    assert accel == pytest.approx(5 / 7 * g * np.sin(theta), rel=1e-3)


def test_sliding_sphere_ends_up_rolling(ball):
    """A ball launched without spin slides, then rolls at 5/7 of its launch speed."""
    P = SimParams()
    q, qd = resting_state(ball, P)
    qd[0] = 2.0
    for _ in range(100):
        q, qd = integrator.step(ball, P, q, qd, np.zeros(0))
    r = ball.sphere_radius[0]
    assert qd[0] == pytest.approx(5 / 7 * 2.0, rel=1e-2)
    assert qd[4] * r == pytest.approx(qd[0], rel=2e-2)   # body-frame spin about y, no slip
