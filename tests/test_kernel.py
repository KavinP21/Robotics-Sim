"""Compiled physics core (sim/cuda/physics.h) vs the fp64 reference.

The CPU build runs the exact code the CUDA kernel runs, so these catch math bugs on a
laptop. Tests marked gpu repeat the checks on the CUDA build (run them on PACE).
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from helpers import ALL_MODELS, ANT, ASSETS, G1_SCENE, random_q, random_qd  # noqa: E402
from sim.model import load_model  # noqa: E402
from sim.params import SimParams  # noqa: E402
from sim.reference import integrator as ref  # noqa: E402

PATHS = [ASSETS / n for n in ALL_MODELS] + [ANT, G1_SCENE]
B = 8


def kernel(model, params, device="cpu"):
    from sim.cuda import KernelSim
    return KernelSim(model, params, cuda=(device == "cuda"))


def start_states(model, seed):
    rng = np.random.default_rng(seed)
    key = next(iter(model.keyframes.values()), None)
    if key is not None:
        q0 = np.tile(key, (B, 1))
    else:
        q0 = np.stack([random_q(model, rng) for _ in range(B)])
    if model.jnt_type[0] == 0:
        q0[:, 2] += np.linspace(0, 0.05, B)
    qd0 = rng.normal(scale=0.3, size=(B, model.nv))
    ctrl = rng.uniform(-1, 1, size=(B, model.nu))
    return q0, qd0, ctrl


def compare_step(path, device, dtype, atol_q, atol_qd):
    model = load_model(path)
    P = SimParams()
    sim = kernel(model, P, device)
    q0, qd0, ctrl = start_states(model, 0)
    q = torch.tensor(q0, dtype=dtype, device=device)
    qd = torch.tensor(qd0, dtype=dtype, device=device)
    sim.step(q, qd, torch.tensor(ctrl, dtype=dtype, device=device))
    for k in range(B):
        qr, qdr = ref.step(model, P, q0[k], qd0[k], ctrl[k])
        np.testing.assert_allclose(q[k].cpu().numpy(), qr, atol=atol_q)
        np.testing.assert_allclose(qd[k].cpu().numpy(), qdr, atol=atol_qd)


@pytest.mark.parametrize("path", PATHS, ids=lambda p: p.name)
def test_cpu_fp64_step_matches_reference(path):
    compare_step(path, "cpu", torch.float64, 1e-10, 1e-8)


@pytest.mark.parametrize("path", PATHS, ids=lambda p: p.name)
def test_cpu_fp32_step_close_to_reference(path):
    compare_step(path, "cpu", torch.float32, 1e-4, 5e-2)


def fp32_rollout_error(name, device):
    model = load_model(ASSETS / name)
    P = SimParams(substeps=1, dt=model.timestep)
    sim = kernel(model, P, device)
    rng = np.random.default_rng(1)
    q0 = np.stack([random_q(model, rng) for _ in range(B)])
    qd0 = np.stack([random_qd(model, rng, scale=1.0) for _ in range(B)])
    q = torch.tensor(q0, dtype=torch.float32, device=device)
    qd = torch.tensor(qd0, dtype=torch.float32, device=device)
    ctrl = torch.zeros(B, model.nu, device=device)
    qr, qdr = q0.copy(), qd0.copy()
    worst = 0.0
    for _ in range(100):
        sim.step(q, qd, ctrl)
        for k in range(B):
            qr[k], qdr[k] = ref.step(model, P, qr[k], qdr[k], np.zeros(model.nu))
        worst = max(worst, np.abs(q.cpu().numpy() - qr).max())
    return worst


@pytest.mark.parametrize("name", ["pendulum.xml", "chain5.xml"])
def test_cpu_fp32_contact_free_rollout(name):
    assert fp32_rollout_error(name, "cpu") < 1e-4


# ---- CUDA build ------------------------------------------------------------------------

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")


@pytest.mark.gpu
@needs_cuda
@pytest.mark.parametrize("path", PATHS, ids=lambda p: p.name)
def test_cuda_fp64_step_matches_reference(path):
    compare_step(path, "cuda", torch.float64, 1e-10, 1e-8)


@pytest.mark.gpu
@needs_cuda
@pytest.mark.parametrize("name", ["pendulum.xml", "chain5.xml"])
def test_cuda_fp32_contact_free_rollout(name):
    """Spec target: fp32 kernel within 1e-4 rad of fp64 over 100 contact-free steps."""
    assert fp32_rollout_error(name, "cuda") < 1e-4


@pytest.mark.gpu
@needs_cuda
def test_cuda_matches_cpu_build_on_big_batch():
    """Same code, different compiler: CUDA and CPU fp64 builds should agree closely
    across a large batch (catches indexing bugs that only show up past one block)."""
    model = load_model(G1_SCENE)
    P = SimParams()
    n = 4096
    rng = np.random.default_rng(2)
    q0 = np.tile(model.keyframes["home"], (n, 1))
    q0[:, 2] += rng.uniform(0, 0.05, n)
    qd0 = rng.normal(scale=0.3, size=(n, model.nv))
    ctrl = np.tile(model.keyframes["home"][7:], (n, 1)) + rng.normal(scale=0.1, size=(n, model.nu))
    out = {}
    for dev in ("cpu", "cuda"):
        sim = kernel(model, P, dev)
        q = torch.tensor(q0, dtype=torch.float64, device=dev)
        qd = torch.tensor(qd0, dtype=torch.float64, device=dev)
        sim.step(q, qd, torch.tensor(ctrl, dtype=torch.float64, device=dev))
        out[dev] = q.cpu().numpy()
    np.testing.assert_allclose(out["cuda"], out["cpu"], atol=1e-9)


@pytest.mark.parametrize("path", [ASSETS / "floating.xml", G1_SCENE], ids=lambda p: p.name)
def test_body_state_matches_reference(path):
    from sim.reference.dynamics import body_velocities, forward_kinematics
    model = load_model(path)
    sim = kernel(model, SimParams())
    rng = np.random.default_rng(3)
    q0 = np.stack([random_q(model, rng) for _ in range(B)])
    qd0 = np.stack([random_qd(model, rng) for _ in range(B)])
    xpos, xrot, xvel = sim.body_state(torch.tensor(q0), torch.tensor(qd0))
    for k in range(B):
        R, p = forward_kinematics(model, q0[k])
        v = body_velocities(model, q0[k], qd0[k])
        np.testing.assert_allclose(xpos[k].numpy(), p, atol=1e-12)
        np.testing.assert_allclose(xrot[k].numpy(), R, atol=1e-12)
        np.testing.assert_allclose(xvel[k, :, :3].numpy(), np.einsum("nij,nj->ni", R, v[:, :3]), atol=1e-12)
        np.testing.assert_allclose(xvel[k, :, 3:].numpy(), np.einsum("nij,nj->ni", R, v[:, 3:]), atol=1e-12)


def scaled_reference(model, params, s):
    """Reference model/params equivalent to one row of the kernel's per-env scale."""
    import dataclasses
    m = dataclasses.replace(model, body_spatial_inertia=model.body_spatial_inertia * s[3],
                            act_gain=model.act_gain * s[2], act_bias=model.act_bias * s[2])
    p = dataclasses.replace(params, contact_stiffness=params.contact_stiffness * s[0],
                            friction=params.friction * s[1])
    return m, p


def test_per_env_scale_matches_scaled_reference():
    model = load_model(G1_SCENE)
    P = SimParams()
    sim = kernel(model, P)
    q0, qd0, _ = start_states(model, 4)
    ctrl = np.tile(model.keyframes["home"][7:], (B, 1))
    scale = np.random.default_rng(5).uniform(0.7, 1.3, size=(B, 4))
    scale[0] = 1.0
    q, qd = torch.tensor(q0), torch.tensor(qd0)
    sim.step(q, qd, torch.tensor(ctrl), torch.tensor(scale))
    for k in range(B):
        m, p = scaled_reference(model, P, scale[k])
        qr, qdr = ref.step(m, p, q0[k], qd0[k], ctrl[k])
        np.testing.assert_allclose(q[k].numpy(), qr, atol=1e-10)
        np.testing.assert_allclose(qd[k].numpy(), qdr, atol=1e-8)


def test_build_cache_returns_same_extension():
    from sim.cuda import build
    assert build(cuda=False) is build(cuda=False)


@pytest.mark.gpu
@needs_cuda
def test_cuda_works_after_cpu_build_was_loaded():
    """Regression: the fidelity sweep loads the model on CPU first, which used to cache the
    CPU-only build and make every later CUDA step fail with 'built without CUDA'."""
    from sim.backend import Physics
    model = load_model(G1_SCENE)
    params = SimParams()
    Physics(model, params, device="cpu")
    phys = Physics(model, params, device="cuda")
    q0, qd0, ctrl = start_states(model, 0)
    q = torch.tensor(q0, dtype=torch.float32, device="cuda")
    qd = torch.tensor(qd0, dtype=torch.float32, device="cuda")
    phys.step(q, qd, torch.tensor(ctrl, dtype=torch.float32, device="cuda"))
    assert torch.isfinite(q).all() and torch.isfinite(qd).all()
