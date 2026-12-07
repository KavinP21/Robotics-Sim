"""6D spatial vector algebra (Featherstone, RBDA ch. 2), fp64.

Motion and force vectors are [angular; linear]. A Plucker transform X maps motion
vectors from frame A to frame B; forces go with X^-T, so f_A = X.T @ f_B.
"""

import numpy as np


def skew(v):
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def crm(v):
    """Motion cross product matrix: crm(v) @ m == v x m."""
    out = np.zeros((6, 6))
    w, vl = skew(v[:3]), skew(v[3:])
    out[:3, :3] = w
    out[3:, :3] = vl
    out[3:, 3:] = w
    return out


def crf(v):
    """Force cross product matrix: crf(v) @ f == v x* f."""
    return -crm(v).T


def cross_motion(v, m):
    w, vl = v[:3], v[3:]
    return np.concatenate([np.cross(w, m[:3]), np.cross(w, m[3:]) + np.cross(vl, m[:3])])


def cross_force(v, f):
    w, vl = v[:3], v[3:]
    return np.concatenate([np.cross(w, f[:3]) + np.cross(vl, f[3:]), np.cross(w, f[3:])])


def plucker(E, r):
    """Motion transform for a frame with rotation E (A coords -> B coords) and origin r
    (B's origin in A coords). Same as rot(E) @ xlt(r) in RBDA."""
    X = np.zeros((6, 6))
    X[:3, :3] = E
    X[3:, 3:] = E
    X[3:, :3] = -E @ skew(r)
    return X


def plucker_inv(X):
    E = X[:3, :3]
    Erx = -X[3:, :3]                 # E @ skew(r)
    r_skew = E.T @ Erx
    r = np.array([r_skew[2, 1], r_skew[0, 2], r_skew[1, 0]])
    return plucker(E.T, -E @ r)


def from_pose(R, p):
    """Transform from parent coords to a child frame whose axes are the columns of R and
    whose origin is p, both in parent coords."""
    return plucker(R.T, p)


def mcI(mass, com, inertia_com):
    """Spatial inertia about the frame origin from mass, COM and rotational inertia at COM."""
    c = skew(com)
    out = np.zeros((6, 6))
    out[:3, :3] = inertia_com + mass * c @ c.T
    out[:3, 3:] = mass * c
    out[3:, :3] = mass * c.T
    out[3:, 3:] = mass * np.eye(3)
    return out


def rotation(axis, angle):
    """Rodrigues: rotation by `angle` about unit `axis`."""
    K = skew(axis)
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * K @ K


# quaternions are (w, x, y, z)

def quat_to_mat(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def quat_integrate(q, w_body, dt):
    """Rotate q by body-frame angular velocity w_body for time dt, then renormalize."""
    angle = np.linalg.norm(w_body) * dt
    if angle < 1e-15:
        return q / np.linalg.norm(q)
    axis = w_body / np.linalg.norm(w_body)
    dq = np.concatenate([[np.cos(angle / 2)], np.sin(angle / 2) * axis])
    out = quat_mul(q, dq)
    return out / np.linalg.norm(out)
