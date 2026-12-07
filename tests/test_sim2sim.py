"""The replay harness itself: same obs code on both sides, runs end to end."""

import json

import mujoco
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from envs import make  # noqa: E402
from envs.g1 import SCENE, observe  # noqa: E402
from rl.ppo import PPO, PPOConfig  # noqa: E402


def test_mujoco_state_gives_the_same_obs():
    """q/qd share MuJoCo's layout, so obs from MjData must equal the env's own obs."""
    env = make("g1", num_envs=1, seed=4)
    env.reset()
    for _ in range(5):
        env.step(torch.rand(1, 12) * 2 - 1)
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(m)
    d.qpos[:], d.qvel[:] = env.q[0].numpy(), env.qd[0].numpy()
    q = torch.as_tensor(d.qpos, dtype=torch.float32)[None]
    qd = torch.as_tensor(d.qvel, dtype=torch.float32)[None]
    ours = env.observe()
    theirs = observe(q, qd, env.last_action, env.command, env.phase, env.default_q)
    torch.testing.assert_close(theirs, ours)


@pytest.mark.slow
def test_replay_runs_end_to_end(tmp_path, monkeypatch):
    import tools.sim2sim as s2s
    monkeypatch.setattr(s2s, "SCHEDULE", [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)])
    monkeypatch.setattr(s2s, "SEGMENT", 1.5)
    env = make("g1", num_envs=2)
    agent = PPO(env, PPOConfig(hidden=(64, 64)))
    torch.save(agent.state_dict(), tmp_path / "checkpoint.pt")
    (tmp_path / "summary.json").write_text(json.dumps({"task": "g1"}))
    s2s.main([str(tmp_path), "--episodes", "2", "--out", str(tmp_path / "s2s.json")])
    out = json.loads((tmp_path / "s2s.json").read_text())
    for side in ("ours", "mujoco"):
        assert np.isfinite(out[side]["tracking_error"]) and out[side]["seconds"] > 0


def test_replay_processes_actions_like_env_step():
    """Regression: the replay used to skip env.step()'s clip to [-1, 1], so a policy whose
    mean went past 1 got bigger PD offsets in MuJoCo than it ever had in training."""
    from tools.sim2sim import policy_step

    class Loud:
        def act(self, obs, deterministic=True):
            return torch.full((obs.shape[0], 12), 3.0)

    env = make("g1", num_envs=1)
    obs = env.reset()
    a, ctrl = policy_step(Loud(), obs, env.default_q[:env.model.nu])
    env.step(Loud().act(obs))
    torch.testing.assert_close(ctrl, env.ctrl)
    torch.testing.assert_close(a, env.last_action)
