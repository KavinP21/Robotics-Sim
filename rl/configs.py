"""Per-task training settings and the fixed success thresholds.

Thresholds are set here before training and not moved afterwards; "time to walk" is the
wall-clock time until `metric` (averaged over `window` iterations) first reaches it.
"""

import dataclasses

from .ppo import PPOConfig


@dataclasses.dataclass
class TaskConfig:
    num_envs: int
    iterations: int
    ppo: PPOConfig
    metric: str            # key in the per-iteration log
    threshold: float
    window: int = 10
    require: dict = dataclasses.field(default_factory=dict)  # other log keys that must also be >= value
    walk_gate: bool = False    # also run tools/gait_check.py during training (time to walk)


CONFIGS = {
    "pendulum": TaskConfig(
        num_envs=1024, iterations=350, metric="upright", threshold=0.6,
        ppo=PPOConfig(steps_per_env=32, hidden=(64, 64), entropy_coef=0.0, gamma=0.98)),
    "cartpole": TaskConfig(
        num_envs=1024, iterations=100, metric="ep_length", threshold=475.0,
        ppo=PPOConfig(steps_per_env=32, hidden=(64, 64), entropy_coef=0.0)),
    "ant": TaskConfig(
        num_envs=4096, iterations=1500, metric="forward_vel", threshold=1.0,
        ppo=PPOConfig(steps_per_env=24, hidden=(256, 128, 64))),
    "g1_stand": TaskConfig(
        num_envs=8192, iterations=300, metric="ep_length", threshold=950.0,
        ppo=PPOConfig(steps_per_env=24, hidden=(512, 256, 128), init_log_std=-0.5)),
    "g1_punch": TaskConfig(
        num_envs=16384, iterations=1500, metric="hit_rate", threshold=0.75, require={"ep_length": 900.0},
        ppo=PPOConfig(steps_per_env=24, hidden=(512, 256, 128), init_log_std=-0.5)),
    "g1": TaskConfig(
        num_envs=16384, iterations=2000, metric="track_lin_vel", threshold=0.7, walk_gate=True,
        ppo=PPOConfig(steps_per_env=24, hidden=(512, 256, 128), init_log_std=-0.5)),
}


# "Does it walk?" (tools/gait_check.py). Holding a forward command of command_vx for 4 s,
# measured after the first second, in at least min_seeds seeds:
#   - forward speed >= min_vx
#   - feet in the air >= min_airborne of the time, each foot touching down between
#     min_steps_per_s and max_steps_per_s times a second (the gait clock asks for 1.25;
#     much faster is feet chattering on the ground), and both feet up at once
#     <= max_double_flight (steps, not hops)
#   - a foot in the air is on average >= min_swing_height_m above the ground
#   - <= max_falls_per_min falls (16 robots, so one fall in the whole check passes)
# Training also runs this check every GATE_EVERY iterations; "time to walk" is the
# training wall time until it first passes.
WALK_GATE = {"command_vx": 0.5, "min_vx": 0.3, "min_airborne": 0.2, "min_steps_per_s": 0.5, "max_steps_per_s": 3.0,
             "max_double_flight": 0.1, "min_swing_height_m": 0.03, "max_falls_per_min": 1.0, "min_seeds": 2}
GATE_EVERY = 100

# Held-out punching evaluation (tools/punch_eval.py): 64 robots, one full 20 s episode each,
# counting every target shown. A fall ends the target it was on (a miss).
PUNCH_SUCCESS = {"min_hit_rate": 0.75, "max_falls_per_min": 1.0}
