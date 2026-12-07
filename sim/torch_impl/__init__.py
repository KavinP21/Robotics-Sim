"""Batched PyTorch backend: same equations as sim/reference, vectorized over envs.

Still a Python loop over bodies, so it's launch-bound on a GPU. It's the correctness
baseline for the CUDA kernel and runs anywhere torch does (including a laptop CPU).
"""

from .model import TorchModel
from .integrator import step, substep

__all__ = ["TorchModel", "step", "substep"]
