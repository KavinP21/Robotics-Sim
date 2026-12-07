import numpy as np
import torch

from sim.model import JointType, Model


class TorchModel:
    """Model arrays as tensors on one device/dtype. Tree structure (parents, joint types,
    addresses) stays as Python ints since it drives the Python loop over bodies."""

    def __init__(self, model: Model, device="cpu", dtype=torch.float32):
        self.model = model
        self.device = torch.device(device)
        self.dtype = dtype
        self.nbody, self.nq, self.nv, self.nu = model.nbody, model.nq, model.nv, model.nu

        self.parent = model.parent.tolist()
        self.jnt_type = [JointType(t) for t in model.jnt_type]
        self.qadr = model.body_qadr.tolist()
        self.dofadr = model.body_dofadr.tolist()
        self.body_nv = model.body_nv.tolist()

        f = self.tensor
        self.body_pos = f(model.body_pos)
        self.body_rot = f(model.body_rot)
        self.body_com = f(model.body_com)
        self.body_mass = f(model.body_mass)
        self.inertia = f(model.body_spatial_inertia)
        self.jnt_axis = f(model.jnt_axis)
        self.jnt_anchor = f(model.jnt_anchor)
        self.jnt_ref = f(model.jnt_ref)
        self.gravity = f(model.gravity)
        self.dof_damping = f(model.dof_damping)
        self.dof_armature = f(model.dof_armature)
        self.dof_frictionloss = f(model.dof_frictionloss)

        # constant motion subspaces for hinge/slide, [6, 1]
        self.S = []
        for i in range(self.nbody):
            a, c = model.jnt_axis[i], model.jnt_anchor[i]
            if self.jnt_type[i] == JointType.HINGE:
                self.S.append(f(np.concatenate([a, np.cross(c, a)])[:, None]))
            elif self.jnt_type[i] == JointType.SLIDE:
                self.S.append(f(np.concatenate([np.zeros(3), a])[:, None]))
            else:
                self.S.append(None)

        # joint limits on hinge/slide joints
        lim = model.jnt_limited & (model.jnt_type != JointType.FREE)
        self.limit_dof = torch.as_tensor(model.body_dofadr[lim], device=self.device)
        self.limit_qadr = torch.as_tensor(model.body_qadr[lim], device=self.device)
        self.limit_lo = f(model.jnt_range[lim, 0])
        self.limit_hi = f(model.jnt_range[lim, 1])

        # scalar q address for every hinge/slide dof (actuators index through this)
        dof_qadr = np.zeros(model.nv, dtype=np.int64)
        for i in range(model.nbody):
            if model.jnt_type[i] != JointType.FREE:
                dof_qadr[model.body_dofadr[i]] = model.body_qadr[i]
        self.dof_qadr = torch.as_tensor(dof_qadr, device=self.device)

        # actuators
        self.act_dof = torch.as_tensor(model.act_dof, device=self.device)
        self.act_qadr = self.dof_qadr[self.act_dof] if model.nu else self.act_dof
        self.act_gear = f(model.act_gear)
        self.act_gain = f(model.act_gain)
        self.act_bias = f(model.act_bias)
        self.act_ctrllimited = torch.as_tensor(model.act_ctrllimited, device=self.device)
        self.act_ctrlrange = f(model.act_ctrlrange)
        self.act_forcelimited = torch.as_tensor(model.act_forcelimited, device=self.device)
        self.act_forcerange = f(model.act_forcerange)
        afl = model.jnt_actfrclimited
        self.actfrc_dof = torch.as_tensor(model.body_dofadr[afl], device=self.device)
        self.actfrc_range = f(model.jnt_actfrcrange[afl])

        # contact spheres
        self.has_ground = model.ground_z is not None and model.nsphere > 0
        self.ground_z = float(model.ground_z) if model.ground_z is not None else 0.0
        self.sphere_body = torch.as_tensor(model.sphere_body, device=self.device)
        self.sphere_pos = f(model.sphere_pos)
        self.sphere_radius = f(model.sphere_radius)

        # free-joint bookkeeping for the integrator
        self.free_bodies = [i for i in range(self.nbody) if self.jnt_type[i] == JointType.FREE]
        scalar = [i for i in range(self.nbody) if self.jnt_type[i] != JointType.FREE]
        self.scalar_qadr = torch.as_tensor([self.qadr[i] for i in scalar], device=self.device, dtype=torch.long)
        self.scalar_dofadr = torch.as_tensor([self.dofadr[i] for i in scalar], device=self.device, dtype=torch.long)

    def tensor(self, x):
        return torch.as_tensor(np.asarray(x), device=self.device, dtype=self.dtype)

    def with_gravity(self, g):
        self.gravity = self.tensor(g)
        return self
