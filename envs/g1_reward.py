"""G1 locomotion reward terms (the usual legged-locomotion set), each scaled by dt."""

import dataclasses

import torch

from .ant import quat_rotate_inverse

STANCE = 0.55           # share of the gait cycle each foot spends on the ground
SWING_HEIGHT = 0.08     # m, foot clearance at mid-swing
FOOT_SIGMA = 0.005      # m^2, width of the foot-height reward
MOVING = 0.1            # m/s or rad/s; below this on every axis a command means "stand still"


def leg_phase(phase):
    """[B, 2] phase of each leg: left follows the clock, right is half a cycle behind."""
    return torch.stack([phase, torch.remainder(phase + 0.5, 1.0)], 1)


def stance_mask(phase):
    """[B, 2] bool, which feet the gait clock says should be on the ground."""
    return leg_phase(phase) < STANCE


def foot_height_target(phase):
    """[B, 2] height the gait clock asks of each foot's lowest point: 0 in stance, then a
    smooth rise to SWING_HEIGHT at mid-swing and back down (cubic Bezier, zero slope at
    lift-off, apex and touch-down)."""
    x = ((leg_phase(phase) - STANCE) / (1.0 - STANCE)).clamp(min=0.0)    # 0..1 over the swing
    up = torch.where(x <= 0.5, 2.0 * x, 2.0 - 2.0 * x)                  # 0 -> 1 -> 0
    return SWING_HEIGHT * (up ** 3 + 3.0 * up ** 2 * (1.0 - up))


LOGGED = ("track_lin_vel", "track_ang_vel", "feet_height")


@dataclasses.dataclass
class RewardWeights:
    track_lin_vel: float = 1.0
    track_ang_vel: float = 0.5
    lin_vel_z: float = -2.0
    ang_vel_xy: float = -0.05
    orientation: float = -1.0
    base_height: float = -10.0
    action_rate: float = -0.01
    torques: float = -1e-5
    feet_phase: float = 0.18       # foot contact matches the gait clock
    feet_height: float = 1.0       # feet follow foot_height_target
    feet_slip: float = -0.25
    hip_pose: float = -0.5
    alive: float = 0.15
    termination: float = 1.0      # subtracted once when the robot falls
    tracking_sigma: float = 0.25


def compute_rewards(w: RewardWeights, *, q, qd, command, action, last_action, tau, contact, foot_height,
                    foot_vel, default_q, target_height, phase, dt):
    quat = q[:, 3:7]
    v_body = quat_rotate_inverse(quat, qd[:, :3])
    w_body = qd[:, 3:6]
    gravity = torch.tensor([0.0, 0.0, -1.0], device=q.device).expand(q.shape[0], 3)
    proj_g = quat_rotate_inverse(quat, gravity)
    # the gait clock only applies while moving: for a stand-still command (and always in
    # g1_stand) the targets are both feet down, so stepping in place doesn't pay
    moving = ((command[:, :2].abs() > MOVING).any(1) | (command[:, 2].abs() > MOVING))[:, None]
    stance = stance_mask(phase) | ~moving
    foot_target = foot_height_target(phase) * moving
    hips = torch.tensor([1, 2, 7, 8], device=q.device)        # hip roll / yaw, both legs

    terms = {
        "track_lin_vel": torch.exp(-((command[:, :2] - v_body[:, :2]) ** 2).sum(1) / w.tracking_sigma),
        "track_ang_vel": torch.exp(-(command[:, 2] - w_body[:, 2]) ** 2 / w.tracking_sigma),
        "lin_vel_z": v_body[:, 2] ** 2,
        "ang_vel_xy": (w_body[:, :2] ** 2).sum(1),
        "orientation": (proj_g[:, :2] ** 2).sum(1),
        "base_height": (q[:, 2] - target_height) ** 2,
        "action_rate": ((action - last_action) ** 2).sum(1),
        "torques": (tau ** 2).sum(1),
        "feet_phase": (contact == stance).float().sum(1),
        # graded, so a foot lifted 2 cm already earns part of it; standing flat-footed
        # through the whole cycle averages ~0.72 against 1.0 for stepping on time
        "feet_height": torch.exp(-((foot_height.clamp(min=0.0) - foot_target) ** 2).sum(1) / FOOT_SIGMA),
        "feet_slip": ((foot_vel[..., :2] ** 2).sum(-1) * contact.float()).sum(1),
        "hip_pose": ((q[:, 7 + hips] - default_q[hips]) ** 2).sum(1),
        "alive": torch.ones_like(q[:, 0]),
    }
    reward = sum(getattr(w, k) * v for k, v in terms.items()) * dt
    return reward, {k: v.detach() for k, v in terms.items() if k in LOGGED}
