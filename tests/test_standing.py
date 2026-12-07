"""Drop tests and the G1 standing test, all in the fp64 reference.

Penetration bounds: penalty contact sinks in while it builds up force, so a hard landing
(the G1 falling flat from standing) can go ~3.5 cm deep for a moment. The stated bounds
are < 5 cm during impacts and < 5 mm once things have settled (2 mm for the standing G1).

The G1 tests are slow in pure numpy (~4 s of wall time per simulated second), so they're
marked `slow`. Skip them with  -m "not slow".
"""

import numpy as np
import pytest

from helpers import ANT, ASSETS, G1_SCENE
from sim.model import load_model, with_position_gains
from sim.params import SimParams
from sim.reference import forces, integrator
from sim.reference.spatial import quat_to_mat

P = SimParams()


IMPACT_DEPTH = 0.05
SETTLED_DEPTH = 0.005


def run(model, q, ctrl, seconds, params=P, settle_window=0.5):
    """Returns final state, max penetration overall, and max over the last settle_window s."""
    qd = np.zeros(model.nv)
    n = int(round(seconds / params.control_dt))
    tail_start = n - int(round(settle_window / params.control_dt))
    depth_all = depth_tail = 0.0
    for k in range(n):
        q, qd = integrator.step(model, params, q, qd, ctrl)
        assert np.all(np.isfinite(q)) and np.all(np.isfinite(qd))
        _, info = forces.contact_forces(model, params, q, qd, return_info=True)
        depth_all = max(depth_all, info["depth"].max())
        if k >= tail_start:
            depth_tail = max(depth_tail, info["depth"].max())
    return q, qd, depth_all, depth_tail


def tilt_deg(quat):
    return np.degrees(np.arccos(np.clip(quat_to_mat(quat)[2, 2], -1.0, 1.0)))


def test_floating_robot_drop_settles():
    model = load_model(ASSETS / "floating.xml")
    q = model.keyframes["crouch"].copy()
    q[2] += 0.2
    q, qd, depth, depth_settled = run(model, q, ctrl=np.array([0.3, -0.6, 0.3, 0.0, 0.0]), seconds=5.0)
    assert depth < IMPACT_DEPTH and depth_settled < SETTLED_DEPTH
    assert np.abs(qd).max() < 0.1


def test_ant_holds_itself_up_on_knee_limits():
    """Zero torque: the knees fold to their lower limit and the ant rests on its feet."""
    model = load_model(ANT)
    q = model.keyframes["home"].copy()
    q, qd, depth, depth_settled = run(model, q, ctrl=np.zeros(model.nu), seconds=2.0)
    assert depth < IMPACT_DEPTH and depth_settled < SETTLED_DEPTH
    assert q[2] > 0.22          # torso sphere (r = 0.2) stays off the floor
    assert np.abs(qd).max() < 1e-3


@pytest.mark.slow
def test_g1_drop_with_menagerie_gains():
    """With the MJX file's own (RL-tuned) gains the G1 can't hold the pose and folds up,
    same as in MuJoCo. It should land and come to rest without blowing up."""
    model = load_model(G1_SCENE)
    q = model.keyframes["home"].copy()
    q[2] += 0.05
    q, qd, depth, depth_settled = run(model, q, ctrl=q[7:].copy(), seconds=4.0)
    assert depth < IMPACT_DEPTH and depth_settled < SETTLED_DEPTH
    assert np.abs(qd).max() < 0.1


# Menagerie gains x4, ankles stiffer still. Only for holding a pose with no policy.
def standing_gains(model):
    kp = 4 * model.act_gain
    ankles = [i for i, n in enumerate(model.act_name) if "ankle" in n]
    kp[ankles] = 400.0
    return kp, 2.0


@pytest.mark.slow
def test_g1_stands():
    """G1 under PD at the home keyframe stays up and still for 10 s."""
    model = load_model(G1_SCENE)
    model = with_position_gains(model, *standing_gains(model))
    q0 = model.keyframes["home"].copy()
    q, qd, depth, _ = run(model, q0.copy(), ctrl=q0[7:].copy(), seconds=10.0)
    assert abs(q[2] - q0[2]) < 0.01
    assert tilt_deg(q[3:7]) < 2.0
    assert np.abs(qd).max() < 1e-2      # no chatter
    assert depth < 0.002
