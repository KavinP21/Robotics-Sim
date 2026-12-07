from .ant import Ant
from .base import VecEnv
from .classic import CartPole, Pendulum
from .g1 import G1, G1Stand
from .g1_punch import G1Punch

REGISTRY = {"pendulum": Pendulum, "cartpole": CartPole, "ant": Ant, "g1": G1, "g1_stand": G1Stand, "g1_punch": G1Punch}


def make(name, num_envs, device="cpu", **kwargs) -> VecEnv:
    return REGISTRY[name](num_envs, device=device, **kwargs)


__all__ = ["VecEnv", "make", "REGISTRY", "Pendulum", "CartPole", "Ant", "G1", "G1Stand", "G1Punch"]
