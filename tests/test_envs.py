import pytest

torch = pytest.importorskip("torch")

from envs import REGISTRY, make  # noqa: E402

NAMES = sorted(REGISTRY)


@pytest.mark.parametrize("name", NAMES)
def test_shapes_and_random_rollout(name):
    env = make(name, num_envs=16)
    obs = env.reset()
    assert obs.shape == (16, env.obs_dim) and torch.isfinite(obs).all()
    for _ in range(30):
        a = torch.rand(16, env.act_dim) * 2 - 1
        obs, r, term, trunc, info = env.step(a)
        assert obs.shape == (16, env.obs_dim) and r.shape == (16,)
        assert term.dtype == torch.bool and trunc.dtype == torch.bool
        assert torch.isfinite(obs).all() and torch.isfinite(r).all()
        assert info["terminal_obs"].shape == obs.shape


@pytest.mark.parametrize("name", NAMES)
def test_same_seed_same_rollout(name):
    def run():
        env = make(name, num_envs=4, seed=3)
        env.reset()
        g = torch.Generator().manual_seed(0)
        out = []
        for _ in range(10):
            obs, r, *_ = env.step(torch.rand(4, env.act_dim, generator=g) * 2 - 1)
            out.append(r)
        return torch.stack(out)
    torch.testing.assert_close(run(), run())


def test_truncation_resets_episode():
    env = make("pendulum", num_envs=4)
    env.reset()
    for t in range(env.max_episode_steps):
        obs, r, term, trunc, info = env.step(torch.zeros(4, 1))
    assert trunc.all() and not term.any()
    assert (env.episode_step == 0).all()
    assert (info["episode_length"] == env.max_episode_steps).all()


def test_termination_resets_only_failed_envs():
    env = make("cartpole", num_envs=4)
    env.reset()
    env.q[0, 1] = 1.0            # pole way past the 0.4 rad limit in env 0 only
    obs, r, term, trunc, info = env.step(torch.zeros(4, 1))
    assert term.tolist() == [True, False, False, False]
    assert env.episode_step.tolist() == [0, 1, 1, 1]
    assert info["terminal_obs"][0, 2] > 0.8          # sin(theta) before the reset
    assert abs(obs[0, 2]) < 0.1                     # fresh episode after it


def test_nonfinite_state_terminates_instead_of_spreading():
    env = make("ant", num_envs=4)
    env.reset()
    env.qd[2, 0] = float("nan")
    obs, r, term, trunc, info = env.step(torch.zeros(4, env.act_dim))
    assert term[2] and torch.isfinite(obs).all() and torch.isfinite(r).all()


def test_torch_backend_matches_kernel():
    a = make("ant", num_envs=4, seed=1)
    b = make("ant", num_envs=4, seed=1, backend="torch")
    a.reset(), b.reset()
    act = torch.rand(4, 8) * 2 - 1
    oa, ra, *_ = a.step(act)
    ob, rb, *_ = b.step(act)
    torch.testing.assert_close(oa, ob, atol=1e-3, rtol=1e-3)


def test_two_kernel_envs_with_different_models_coexist():
    """The extension keeps one model in constant memory; each env must re-upload its own."""
    ant = make("ant", num_envs=2, seed=0)
    pend = make("pendulum", num_envs=2, seed=0)
    ant.reset(), pend.reset()
    for _ in range(3):
        o1, *_ = ant.step(torch.zeros(2, 8))
        o2, *_ = pend.step(torch.zeros(2, 1))
    ref = make("ant", num_envs=2, seed=0)
    ref.reset()
    for _ in range(3):
        o3, *_ = ref.step(torch.zeros(2, 8))
    torch.testing.assert_close(o1, o3)
