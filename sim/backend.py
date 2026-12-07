"""Pick a physics backend behind one interface:

    phys = Physics(model, params, device="cuda", backend="kernel")
    phys.step(q, qd, ctrl, scale=None)        # in place
    xpos, xrot, xvel = phys.body_state(q, qd)

"kernel" is the compiled core (CUDA on a GPU, the CPU build otherwise); "torch" is the
batched PyTorch backend, which ignores `scale` other than raising if it's given.
"""

import torch

from sim.model import Model
from sim.params import SimParams


class Physics:
    def __init__(self, model: Model, params: SimParams, device="cpu", backend="kernel", dtype=torch.float32):
        self.model, self.params = model, params
        self.device = torch.device(device)
        self.dtype = dtype
        self.backend = backend
        if backend == "kernel":
            from sim.cuda import KernelSim
            self._sim = KernelSim(model, params, cuda=self.device.type == "cuda")
        elif backend == "torch":
            from sim.torch_impl import TorchModel
            self._tm = TorchModel(model, device=self.device, dtype=dtype)
        else:
            raise ValueError(f"unknown backend {backend!r}")

    def step(self, q, qd, ctrl, scale=None):
        if self.backend == "kernel":
            self._sim.step(q, qd, ctrl, scale)
            return
        if scale is not None:
            raise NotImplementedError("per-env scales are only in the kernel backend")
        from sim.torch_impl import step
        qn, qdn = step(self._tm, self.params, q, qd, ctrl)
        q.copy_(qn)
        qd.copy_(qdn)

    def body_state(self, q, qd):
        if self.backend == "kernel":
            return self._sim.body_state(q, qd)
        from sim.torch_impl.dynamics import body_velocities, forward_kinematics
        R, p = forward_kinematics(self._tm, q)
        v = body_velocities(self._tm, q, qd)
        w = (R @ v[..., :3, None])[..., 0]
        lin = (R @ v[..., 3:, None])[..., 0]
        return p, R, torch.cat([w, lin], -1)
