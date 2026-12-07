"""Batched spatial algebra. Leading dims are batch dims; vectors are [..., 6]."""

import torch


def skew(v):
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack([
        torch.stack([zero, -z, y], -1),
        torch.stack([z, zero, -x], -1),
        torch.stack([-y, x, zero], -1),
    ], -2)


def cross_motion(v, m):
    w, vl = v[..., :3], v[..., 3:]
    return torch.cat([torch.cross(w, m[..., :3], dim=-1),
                      torch.cross(w, m[..., 3:], dim=-1) + torch.cross(vl, m[..., :3], dim=-1)], -1)


def cross_force(v, f):
    w, vl = v[..., :3], v[..., 3:]
    return torch.cat([torch.cross(w, f[..., :3], dim=-1) + torch.cross(vl, f[..., 3:], dim=-1),
                      torch.cross(w, f[..., 3:], dim=-1)], -1)


def from_pose(R, p):
    """Plucker transform parent -> child for a child frame with axes R and origin p."""
    E = R.transpose(-1, -2)
    X = torch.zeros(R.shape[:-2] + (6, 6), dtype=R.dtype, device=R.device)
    X[..., :3, :3] = E
    X[..., 3:, 3:] = E
    X[..., 3:, :3] = -E @ skew(p)
    return X


def rotation(axis, angle):
    """axis [3], angle [B] -> [B, 3, 3]."""
    K = skew(axis)
    s, c = torch.sin(angle)[:, None, None], torch.cos(angle)[:, None, None]
    eye = torch.eye(3, dtype=angle.dtype, device=angle.device)
    return eye + s * K + (1.0 - c) * (K @ K)


def quat_to_mat(q):
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], -1)


def quat_integrate(q, w_body, dt):
    wn = w_body.norm(dim=-1, keepdim=True)
    half = 0.5 * dt * wn
    # sin(half)/|w| without dividing by zero
    scale = torch.where(wn > 1e-12, torch.sin(half) / wn.clamp_min(1e-12), torch.full_like(wn, 0.5 * dt))
    dq = torch.cat([torch.cos(half), scale * w_body], -1)
    out = quat_mul(q, dq)
    return out / out.norm(dim=-1, keepdim=True)
