"""Free-joint integration against MuJoCo, and conservation in free flight."""

import dataclasses

import mujoco
import numpy as np
import pytest

from helpers import ASSETS, random_q, random_qd
from sim import mjref
from sim.model import load_model
from sim.reference.dynamics import aba
from sim.reference.energy import kinetic_energy, momentum, potential_energy
from sim.reference.integrator import integrate_positions

FLOATING = ASSETS / "floating.xml"


def euler(model, q, qd, dt, steps):
    tau = np.zeros(model.nv)
    for _ in range(steps):
        qd = qd + dt * aba(model, q, qd, tau)
        q = integrate_positions(model, q, qd, dt)
    return q, qd


def free_flight(model):
    """No gravity, no ground, no passive forces."""
    return dataclasses.replace(model, gravity=np.zeros(3), ground_z=None,
                               dof_damping=np.zeros(model.nv), dof_frictionloss=np.zeros(model.nv),
                               jnt_limited=np.zeros(model.nbody, dtype=bool))


def test_free_joint_rollout_matches_mujoco():
    model = load_model(FLOATING)
    m = mjref.comparison_model(FLOATING)
    rng = np.random.default_rng(0)
    q, qd = random_q(model, rng), random_qd(model, rng, scale=1.0)
    qs, qds = mjref.rollout(m, q, qd, np.zeros(model.nv), nsteps=100)
    dt = m.opt.timestep
    for t in range(100):
        q, qd = euler(model, q, qd, dt, 1)
        np.testing.assert_allclose(q, qs[t + 1], atol=1e-8)
        np.testing.assert_allclose(qd, qds[t + 1], atol=1e-8)


def test_quaternion_stays_normalized():
    model = free_flight(load_model(FLOATING))
    rng = np.random.default_rng(1)
    q, qd = euler(model, random_q(model, rng), random_qd(model, rng, scale=5.0), 1e-3, 500)
    assert np.linalg.norm(q[3:7]) == pytest.approx(1.0, abs=1e-12)


def test_energy_drift_in_free_flight():
    """Semi-implicit Euler isn't exactly conservative; drift should shrink ~linearly with dt."""
    model = free_flight(load_model(FLOATING))
    rng = np.random.default_rng(2)
    q0, qd0 = random_q(model, rng), random_qd(model, rng, scale=2.0)
    e0 = kinetic_energy(model, q0, qd0)
    drift = {}
    for dt in (1e-3, 2.5e-4):
        q, qd = euler(model, q0, qd0, dt, int(round(0.5 / dt)))
        drift[dt] = abs(kinetic_energy(model, q, qd) - e0) / e0
    assert drift[1e-3] < 1e-2
    assert drift[2.5e-4] < drift[1e-3] / 2


def test_momentum_conserved_in_free_flight():
    # armature isn't attached to any body, so it breaks momentum conservation; drop it here
    model = free_flight(load_model(FLOATING))
    model = dataclasses.replace(model, dof_armature=np.zeros(model.nv))
    rng = np.random.default_rng(3)
    q0, qd0 = random_q(model, rng), random_qd(model, rng, scale=2.0)
    p0, L0 = momentum(model, q0, qd0)
    err = {}
    for dt in (1e-3, 2.5e-4):
        q, qd = euler(model, q0, qd0, dt, int(round(0.5 / dt)))
        p1, L1 = momentum(model, q, qd)
        err[dt] = max(np.linalg.norm(p1 - p0) / np.linalg.norm(p0),
                      np.linalg.norm(L1 - L0) / np.linalg.norm(L0))
    assert err[1e-3] < 1e-2
    assert err[2.5e-4] < err[1e-3] / 2


def test_potential_energy_matches_mujoco():
    model = load_model(FLOATING)
    m = mjref.comparison_model(FLOATING)
    d = mujoco.MjData(m)
    m.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_ENERGY)
    rng = np.random.default_rng(4)
    for _ in range(5):
        q, qd = random_q(model, rng), random_qd(model, rng)
        d.qpos[:], d.qvel[:] = q, qd
        mujoco.mj_forward(m, d)
        assert potential_energy(model, q) == pytest.approx(d.energy[0], abs=1e-9)
        assert kinetic_energy(model, q, qd) == pytest.approx(d.energy[1], rel=1e-10)
