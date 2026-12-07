"""Simulation parameters shared by every backend (reference, torch, cuda).

Things MuJoCo's file doesn't describe, because our contact and limit models differ from
MuJoCo's constraint solver. Defaults are tuned so the G1 stands still at 1 ms substeps
(tests/test_standing.py).

Stability note: everything velocity-dependent is integrated explicitly, so the total
damping D seen by a joint has to satisfy roughly dt * D / I < 2, where I is the joint's
effective inertia. The G1 ankle pitch is the tight one (I ~ 0.009 kg m^2), and it sees
contact damping and the friction slope (mu * fn / friction_vel) through the foot spheres,
plus kv and the dry-friction slope (frictionloss / frictionloss_vel). Too much of any of
these shows up as a period-2 chatter in the ankle.
"""

import dataclasses


@dataclasses.dataclass(frozen=True)
class SimParams:
    dt: float = 0.001             # physics substep [s]
    substeps: int = 20            # substeps per control step (20 x 1 ms = 50 Hz policy)

    contact_stiffness: float = 6e4   # [N/m] per sphere
    contact_damping: float = 150.0   # [N s/m] per sphere
    friction: float = 1.0
    friction_vel: float = 0.1        # [m/s] slip speed where friction reaches ~70% of mu*fn

    limit_stiffness: float = 500.0   # [N m/rad] (or N/m for slide joints)
    limit_damping: float = 5.0
    frictionloss_vel: float = 0.2    # [rad/s] tanh smoothing for joint dry friction

    @property
    def control_dt(self) -> float:
        return self.dt * self.substeps
