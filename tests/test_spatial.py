import numpy as np
import pytest

from sim.reference import spatial as sp


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def rand_rot(rng):
    return sp.quat_to_mat(rng.normal(size=4))


def test_cross_products_match_matrices(rng):
    for _ in range(20):
        v, m, f = rng.normal(size=(3, 6))
        np.testing.assert_allclose(sp.crm(v) @ m, sp.cross_motion(v, m), atol=1e-12)
        np.testing.assert_allclose(sp.crf(v) @ f, sp.cross_force(v, f), atol=1e-12)


def test_power_is_invariant(rng):
    # (v x m) . f == -m . (v x* f)
    for _ in range(20):
        v, m, f = rng.normal(size=(3, 6))
        assert np.isclose(sp.cross_motion(v, m) @ f, -m @ sp.cross_force(v, f))


def test_transform_compose_and_invert(rng):
    for _ in range(20):
        R1, R2 = rand_rot(rng), rand_rot(rng)
        p1, p2 = rng.normal(size=(2, 3))
        X1, X2 = sp.from_pose(R1, p1), sp.from_pose(R2, p2)
        X12 = sp.from_pose(R1 @ R2, R1 @ p2 + p1)
        np.testing.assert_allclose(X2 @ X1, X12, atol=1e-12)
        np.testing.assert_allclose(sp.plucker_inv(X1) @ X1, np.eye(6), atol=1e-12)


def test_cross_product_transforms_covariantly(rng):
    X = sp.from_pose(rand_rot(rng), rng.normal(size=3))
    v, m = rng.normal(size=(2, 6))
    np.testing.assert_allclose(X @ sp.cross_motion(v, m), sp.cross_motion(X @ v, X @ m), atol=1e-12)


def test_inertia_transform_matches_mcI(rng):
    """Moving the reference point: X^T I_B X equals mcI built directly in frame A."""
    mass = 2.3
    com = rng.normal(size=3)
    A = rng.normal(size=(3, 3))
    Ic = A @ A.T + np.eye(3)
    R, p = rand_rot(rng), rng.normal(size=3)
    I_B = sp.mcI(mass, com, Ic)                      # body frame B
    X = sp.from_pose(R, p)                           # A -> B
    I_A = X.T @ I_B @ X
    np.testing.assert_allclose(I_A, sp.mcI(mass, R @ com + p, R @ Ic @ R.T), atol=1e-12)


def test_rotation_and_quaternions(rng):
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    R = sp.rotation(axis, 0.7)
    q = np.concatenate([[np.cos(0.35)], np.sin(0.35) * axis])
    np.testing.assert_allclose(sp.quat_to_mat(q), R, atol=1e-12)
    q2 = rng.normal(size=4)
    np.testing.assert_allclose(sp.quat_to_mat(sp.quat_mul(q, q2)), R @ sp.quat_to_mat(q2), atol=1e-12)


def test_quat_integrate_constant_rate(rng):
    q = np.array([1.0, 0, 0, 0])
    w = np.array([0.0, 0.0, 2.0])
    for _ in range(100):
        q = sp.quat_integrate(q, w, 0.01)
    np.testing.assert_allclose(sp.quat_to_mat(q), sp.rotation([0, 0, 1], 2.0), atol=1e-12)
