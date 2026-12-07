// One environment's physics step, written once and compiled for both CUDA (one thread
// per env) and the CPU (at::parallel_for over envs). Same equations as sim/reference;
// see sim/reference/dynamics.py and forces.py for the derivations.
//
// Conventions match sim/model/mjcf.py: bodies sorted so parent[i] < i, spatial vectors
// [angular; linear], q/qd in MuJoCo's qpos/qvel layout, at most one free joint (body 0).
#pragma once

#include <cmath>

#if defined(__CUDACC__)
#define HD __host__ __device__ __forceinline__
#else
#define HD inline
#endif

namespace gs {

constexpr int MAX_BODIES = 32;
constexpr int MAX_DOFS = 40;
constexpr int MAX_Q = 48;
constexpr int MAX_ACT = 32;
constexpr int MAX_SPHERES = 64;

enum JointType : int { FREE = 0, SLIDE = 2, HINGE = 3 };

template <typename T>
struct Model {
  int nbody, nq, nv, nu, nsphere, has_ground, substeps;

  int parent[MAX_BODIES], jtype[MAX_BODIES], qadr[MAX_BODIES], dofadr[MAX_BODIES];
  T body_rot[MAX_BODIES][9], body_pos[MAX_BODIES][3];
  T axis[MAX_BODIES][3], anchor[MAX_BODIES][3], ref[MAX_BODIES];
  T S[MAX_BODIES][6];             // hinge/slide motion subspace
  T inertia[MAX_BODIES][36];      // spatial inertia about body origin, row-major
  int limited[MAX_BODIES];
  T lim_lo[MAX_BODIES], lim_hi[MAX_BODIES];

  T armature[MAX_DOFS], damping[MAX_DOFS], frictionloss[MAX_DOFS];
  int actfrc_limited[MAX_DOFS];
  T actfrc_lo[MAX_DOFS], actfrc_hi[MAX_DOFS];

  int act_dof[MAX_ACT], act_qadr[MAX_ACT], act_ctrllimited[MAX_ACT], act_forcelimited[MAX_ACT];
  T act_gear[MAX_ACT], act_gain[MAX_ACT], act_bias[MAX_ACT][3];
  T act_ctrl_lo[MAX_ACT], act_ctrl_hi[MAX_ACT], act_force_lo[MAX_ACT], act_force_hi[MAX_ACT];

  int sphere_body[MAX_SPHERES];
  T sphere_pos[MAX_SPHERES][3], sphere_r[MAX_SPHERES];

  T gravity[3], ground_z;
  // SimParams
  T dt, k_contact, c_contact, mu, friction_vel, k_limit, c_limit, frictionloss_vel;
};

// ---- small vector / matrix helpers (row-major 3x3 and 6x6) ---------------------------

template <typename T> HD void cross3(const T* a, const T* b, T* out) {
  T x = a[1] * b[2] - a[2] * b[1];
  T y = a[2] * b[0] - a[0] * b[2];
  T z = a[0] * b[1] - a[1] * b[0];
  out[0] = x; out[1] = y; out[2] = z;
}

template <typename T> HD void mat3_vec(const T* A, const T* x, T* y) {
  for (int r = 0; r < 3; ++r) y[r] = A[3 * r] * x[0] + A[3 * r + 1] * x[1] + A[3 * r + 2] * x[2];
}

template <typename T> HD void mat3t_vec(const T* A, const T* x, T* y) {
  for (int r = 0; r < 3; ++r) y[r] = A[r] * x[0] + A[3 + r] * x[1] + A[6 + r] * x[2];
}

template <typename T> HD void mat3_mul(const T* A, const T* B, T* C) {
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      C[3 * r + c] = A[3 * r] * B[c] + A[3 * r + 1] * B[3 + c] + A[3 * r + 2] * B[6 + c];
}

template <typename T> HD void axis_angle(const T* a, T angle, T* R) {
  T s = sin(angle), c = cos(angle), t = T(1) - c;
  T x = a[0], y = a[1], z = a[2];
  R[0] = c + t * x * x;     R[1] = t * x * y - s * z; R[2] = t * x * z + s * y;
  R[3] = t * x * y + s * z; R[4] = c + t * y * y;     R[5] = t * y * z - s * x;
  R[6] = t * x * z - s * y; R[7] = t * y * z + s * x; R[8] = c + t * z * z;
}

template <typename T> HD void quat_to_mat(const T* q, T* R) {
  T n = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  T w = q[0] / n, x = q[1] / n, y = q[2] / n, z = q[3] / n;
  R[0] = 1 - 2 * (y * y + z * z); R[1] = 2 * (x * y - w * z);     R[2] = 2 * (x * z + w * y);
  R[3] = 2 * (x * y + w * z);     R[4] = 1 - 2 * (x * x + z * z); R[5] = 2 * (y * z - w * x);
  R[6] = 2 * (x * z - w * y);     R[7] = 2 * (y * z + w * x);     R[8] = 1 - 2 * (x * x + y * y);
}

// motion and force cross products
template <typename T> HD void crm(const T* v, const T* m, T* out) {
  T a[3], b[3], c[3];
  cross3(v, m, a);
  cross3(v, m + 3, b);
  cross3(v + 3, m, c);
  for (int k = 0; k < 3; ++k) { out[k] = a[k]; out[3 + k] = b[k] + c[k]; }
}

template <typename T> HD void crf(const T* v, const T* f, T* out) {
  T a[3], b[3], c[3];
  cross3(v, f, a);
  cross3(v + 3, f + 3, b);
  cross3(v, f + 3, c);
  for (int k = 0; k < 3; ++k) { out[k] = a[k] + b[k]; out[3 + k] = c[k]; }
}

template <typename T> HD void mat6_vec(const T* A, const T* x, T* y) {
  for (int r = 0; r < 6; ++r) {
    T s = 0;
    for (int c = 0; c < 6; ++c) s += A[6 * r + c] * x[c];
    y[r] = s;
  }
}

// Plucker transform stored as E (3x3) and r: X m = [E w; E (v - r x w)].
template <typename T> struct Xform { T E[9]; T r[3]; };

template <typename T> HD void x_motion(const Xform<T>& X, const T* m, T* out) {
  T rw[3], d[3];
  cross3(X.r, m, rw);
  for (int k = 0; k < 3; ++k) d[k] = m[3 + k] - rw[k];
  mat3_vec(X.E, m, out);
  mat3_vec(X.E, d, out + 3);
}

// X^T f: child force -> parent coordinates
template <typename T> HD void xt_force(const Xform<T>& X, const T* f, T* out) {
  T n[3], fl[3], rf[3];
  mat3t_vec(X.E, f, n);
  mat3t_vec(X.E, f + 3, fl);
  cross3(X.r, fl, rf);
  for (int k = 0; k < 3; ++k) { out[k] = n[k] + rf[k]; out[3 + k] = fl[k]; }
}

template <typename T> HD void x_full(const Xform<T>& X, T* M) {
  T rx[9] = {0, -X.r[2], X.r[1], X.r[2], 0, -X.r[0], -X.r[1], X.r[0], 0};
  T Erx[9];
  mat3_mul(X.E, rx, Erx);
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) {
      M[6 * r + c] = X.E[3 * r + c];
      M[6 * r + c + 3] = 0;
      M[6 * (r + 3) + c] = -Erx[3 * r + c];
      M[6 * (r + 3) + c + 3] = X.E[3 * r + c];
    }
}

// out += X^T I X
template <typename T> HD void add_xt_i_x(const Xform<T>& X, const T* I, T* out) {
  T M[36], IX[36];
  x_full(X, M);
  for (int r = 0; r < 6; ++r)
    for (int c = 0; c < 6; ++c) {
      T s = 0;
      for (int k = 0; k < 6; ++k) s += I[6 * r + k] * M[6 * k + c];
      IX[6 * r + c] = s;
    }
  for (int r = 0; r < 6; ++r)
    for (int c = 0; c < 6; ++c) {
      T s = 0;
      for (int k = 0; k < 6; ++k) s += M[6 * k + r] * IX[6 * k + c];
      out[6 * r + c] += s;
    }
}

// Solve D x = b for SPD 6x6 D (Cholesky, in place on a copy)
template <typename T> HD void solve6(const T* Din, const T* b, T* x) {
  T L[36];
  for (int i = 0; i < 36; ++i) L[i] = Din[i];
  for (int j = 0; j < 6; ++j) {
    T s = L[6 * j + j];
    for (int k = 0; k < j; ++k) s -= L[6 * j + k] * L[6 * j + k];
    T d = sqrt(s);
    L[6 * j + j] = d;
    for (int i = j + 1; i < 6; ++i) {
      T t = L[6 * i + j];
      for (int k = 0; k < j; ++k) t -= L[6 * i + k] * L[6 * j + k];
      L[6 * i + j] = t / d;
    }
  }
  T y[6];
  for (int i = 0; i < 6; ++i) {
    T t = b[i];
    for (int k = 0; k < i; ++k) t -= L[6 * i + k] * y[k];
    y[i] = t / L[6 * i + i];
  }
  for (int i = 5; i >= 0; --i) {
    T t = y[i];
    for (int k = i + 1; k < 6; ++k) t -= L[6 * k + i] * x[k];
    x[i] = t / L[6 * i + i];
  }
}

// Per-env multipliers for domain randomization (all 1 = the nominal model).
template <typename T>
struct EnvScale {
  T contact_stiffness = 1, friction = 1, gain = 1, mass = 1;
  HD static EnvScale from(const T* p) {
    EnvScale e;
    if (p) { e.contact_stiffness = p[0]; e.friction = p[1]; e.gain = p[2]; e.mass = p[3]; }
    return e;
  }
};

// ---- per-env scratch ------------------------------------------------------------------

template <typename T>
struct Scratch {
  Xform<T> X[MAX_BODIES];
  T Rw[MAX_BODIES][9], pw[MAX_BODIES][3];
  T v[MAX_BODIES][6], c[MAX_BODIES][6];
  T IA[MAX_BODIES][36], pA[MAX_BODIES][6];
  T U[MAX_BODIES][6], Dinv[MAX_BODIES], u[MAX_BODIES];
  T a[MAX_BODIES][6];
  T fext[MAX_BODIES][6];
  T S0[36], U0[36], D0[36], u0[6];   // free root
  T tau[MAX_DOFS], qdd[MAX_DOFS];
};

// ---- pass 1: joint transforms, world poses, velocities --------------------------------

template <typename T>
HD void kinematics(const Model<T>& m, const T* q, const T* qd, Scratch<T>& s) {
  for (int i = 0; i < m.nbody; ++i) {
    const int a = m.qadr[i], d = m.dofadr[i], par = m.parent[i];
    T R[9], p[3], vJ[6], cJ[6] = {0, 0, 0, 0, 0, 0};
    if (m.jtype[i] == FREE) {
      quat_to_mat(q + a + 3, R);
      for (int k = 0; k < 3; ++k) p[k] = q[a + k];
      // vJ = [w_body; R^T v_world]
      T vb[3];
      mat3t_vec(R, qd + d, vb);
      for (int k = 0; k < 3; ++k) { vJ[k] = qd[d + 3 + k]; vJ[3 + k] = vb[k]; }
      T wxv[3];
      cross3(vJ, vJ + 3, wxv);
      for (int k = 0; k < 3; ++k) cJ[3 + k] = -wxv[k];
      for (int r = 0; r < 36; ++r) s.S0[r] = 0;
      for (int k = 0; k < 3; ++k) {
        s.S0[6 * k + 3 + k] = 1;                       // angular rows <- w_body dofs
        for (int j = 0; j < 3; ++j) s.S0[6 * (3 + k) + j] = R[3 * j + k];   // R^T
      }
    } else {
      T Rj[9], pj[3];
      T angle = q[a] - m.ref[i];
      if (m.jtype[i] == HINGE) {
        axis_angle(m.axis[i], angle, Rj);
        T Rc[3];
        mat3_vec(Rj, m.anchor[i], Rc);
        for (int k = 0; k < 3; ++k) pj[k] = m.anchor[i][k] - Rc[k];
      } else {
        for (int k = 0; k < 9; ++k) Rj[k] = (k % 4 == 0) ? T(1) : T(0);
        for (int k = 0; k < 3; ++k) pj[k] = m.axis[i][k] * angle;
      }
      mat3_mul(m.body_rot[i], Rj, R);
      mat3_vec(m.body_rot[i], pj, p);
      for (int k = 0; k < 3; ++k) p[k] += m.body_pos[i][k];
      for (int k = 0; k < 6; ++k) vJ[k] = m.S[i][k] * qd[d];
    }
    // X = rot(R^T) xlt(p)
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) s.X[i].E[3 * r + c] = R[3 * c + r];
    for (int k = 0; k < 3; ++k) s.X[i].r[k] = p[k];

    if (par < 0) {
      for (int k = 0; k < 9; ++k) s.Rw[i][k] = R[k];
      for (int k = 0; k < 3; ++k) s.pw[i][k] = p[k];
      for (int k = 0; k < 6; ++k) s.v[i][k] = vJ[k];
    } else {
      mat3_mul(s.Rw[par], R, s.Rw[i]);
      mat3_vec(s.Rw[par], p, s.pw[i]);
      for (int k = 0; k < 3; ++k) s.pw[i][k] += s.pw[par][k];
      x_motion(s.X[i], s.v[par], s.v[i]);
      for (int k = 0; k < 6; ++k) s.v[i][k] += vJ[k];
    }
    T vxvj[6];
    crm(s.v[i], vJ, vxvj);
    for (int k = 0; k < 6; ++k) s.c[i][k] = cJ[k] + vxvj[k];
  }
}

// ---- forces ---------------------------------------------------------------------------

template <typename T>
HD void contact(const Model<T>& m, const EnvScale<T>& e, Scratch<T>& s) {
  for (int i = 0; i < m.nbody; ++i)
    for (int k = 0; k < 6; ++k) s.fext[i][k] = 0;
  if (!m.has_ground) return;
  for (int j = 0; j < m.nsphere; ++j) {
    const int b = m.sphere_body[j];
    const T* R = s.Rw[b];
    T off[3], center[3], arm[3], w[3], vo[3], wxa[3], vpt[3];
    mat3_vec(R, m.sphere_pos[j], off);
    for (int k = 0; k < 3; ++k) center[k] = s.pw[b][k] + off[k];
    for (int k = 0; k < 3; ++k) arm[k] = off[k];
    arm[2] -= m.sphere_r[j];
    mat3_vec(R, s.v[b], w);
    mat3_vec(R, s.v[b] + 3, vo);
    cross3(w, arm, wxa);
    for (int k = 0; k < 3; ++k) vpt[k] = vo[k] + wxa[k];

    T depth = m.sphere_r[j] - (center[2] - m.ground_z);
    T fn = m.k_contact * e.contact_stiffness * depth - m.c_contact * vpt[2];
    fn = (depth > 0 && fn > 0) ? fn : T(0);
    T slip = sqrt(vpt[0] * vpt[0] + vpt[1] * vpt[1] + m.friction_vel * m.friction_vel);
    const T mu = m.mu * e.friction;
    T F[3] = {-mu * fn * vpt[0] / slip, -mu * fn * vpt[1] / slip, fn};
    T tq[3], tb[3], Fb[3];
    cross3(arm, F, tq);
    mat3t_vec(R, tq, tb);
    mat3t_vec(R, F, Fb);
    for (int k = 0; k < 3; ++k) { s.fext[b][k] += tb[k]; s.fext[b][3 + k] += Fb[k]; }
  }
}

template <typename T> HD T clampv(T x, T lo, T hi) { return x < lo ? lo : (x > hi ? hi : x); }

template <typename T>
HD void joint_forces(const Model<T>& m, const EnvScale<T>& e, const T* q, const T* qd, const T* ctrl,
                     Scratch<T>& s) {
  for (int d = 0; d < m.nv; ++d)
    s.tau[d] = -m.damping[d] * qd[d] - m.frictionloss[d] * tanh(qd[d] / m.frictionloss_vel);
  for (int i = 0; i < m.nbody; ++i) {
    if (!m.limited[i]) continue;
    const int d = m.dofadr[i];
    T qj = q[m.qadr[i]];
    T over = qj > m.lim_hi[i] ? qj - m.lim_hi[i] : T(0);
    T under = qj < m.lim_lo[i] ? m.lim_lo[i] - qj : T(0);
    T viol = (over > 0 || under > 0) ? T(1) : T(0);
    s.tau[d] += m.k_limit * (under - over) - m.c_limit * qd[d] * viol;
  }
  T act[MAX_DOFS];
  for (int d = 0; d < m.nv; ++d) act[d] = 0;
  for (int k = 0; k < m.nu; ++k) {
    T u = ctrl[k];
    if (m.act_ctrllimited[k]) u = clampv(u, m.act_ctrl_lo[k], m.act_ctrl_hi[k]);
    const int d = m.act_dof[k];
    T g = m.act_gear[k];
    T f = e.gain * (m.act_gain[k] * u + m.act_bias[k][0] + m.act_bias[k][1] * g * q[m.act_qadr[k]] +
                    m.act_bias[k][2] * g * qd[d]);
    if (m.act_forcelimited[k]) f = clampv(f, m.act_force_lo[k], m.act_force_hi[k]);
    act[d] += g * f;
  }
  for (int d = 0; d < m.nv; ++d) {
    T a = act[d];
    if (m.actfrc_limited[d]) a = clampv(a, m.actfrc_lo[d], m.actfrc_hi[d]);
    s.tau[d] += a;
  }
}

// ---- passes 2 and 3 of ABA ------------------------------------------------------------

template <typename T>
HD void aba(const Model<T>& m, const EnvScale<T>& e, const T* qd, Scratch<T>& s) {
  for (int i = 0; i < m.nbody; ++i) {
    T Iv[6];
    for (int k = 0; k < 36; ++k) s.IA[i][k] = e.mass * m.inertia[i][k];
    mat6_vec(s.IA[i], s.v[i], Iv);
    crf(s.v[i], Iv, s.pA[i]);
    for (int k = 0; k < 6; ++k) s.pA[i][k] -= s.fext[i][k];
  }

  for (int i = m.nbody - 1; i >= 0; --i) {
    const int d = m.dofadr[i], par = m.parent[i];
    if (m.jtype[i] == FREE) {
      // U = IA S, D = S^T U + diag(armature), u = tau - S^T pA
      for (int r = 0; r < 6; ++r)
        for (int c = 0; c < 6; ++c) {
          T acc = 0;
          for (int k = 0; k < 6; ++k) acc += s.IA[i][6 * r + k] * s.S0[6 * k + c];
          s.U0[6 * r + c] = acc;
        }
      for (int r = 0; r < 6; ++r) {
        for (int c = 0; c < 6; ++c) {
          T acc = 0;
          for (int k = 0; k < 6; ++k) acc += s.S0[6 * k + r] * s.U0[6 * k + c];
          s.D0[6 * r + c] = acc;
        }
        s.D0[6 * r + r] += m.armature[d + r];
        T acc = 0;
        for (int k = 0; k < 6; ++k) acc += s.S0[6 * k + r] * s.pA[i][k];
        s.u0[r] = s.tau[d + r] - acc;
      }
      continue;   // free joint is always the root, nothing to propagate
    }
    const T* S = m.S[i];
    mat6_vec(s.IA[i], S, s.U[i]);
    T D = m.armature[d], sp = 0;
    for (int k = 0; k < 6; ++k) { D += S[k] * s.U[i][k]; sp += S[k] * s.pA[i][k]; }
    s.Dinv[i] = T(1) / D;
    s.u[i] = s.tau[d] - sp;
    if (par < 0) continue;
    T Ia[36], Iac[6], pa[6], pp[6];
    for (int r = 0; r < 6; ++r)
      for (int c = 0; c < 6; ++c) Ia[6 * r + c] = s.IA[i][6 * r + c] - s.U[i][r] * s.U[i][c] * s.Dinv[i];
    mat6_vec(Ia, s.c[i], Iac);
    for (int k = 0; k < 6; ++k) pa[k] = s.pA[i][k] + Iac[k] + s.U[i][k] * s.Dinv[i] * s.u[i];
    add_xt_i_x(s.X[i], Ia, s.IA[par]);
    xt_force(s.X[i], pa, pp);
    for (int k = 0; k < 6; ++k) s.pA[par][k] += pp[k];
  }

  const T a0[6] = {0, 0, 0, -m.gravity[0], -m.gravity[1], -m.gravity[2]};
  for (int i = 0; i < m.nbody; ++i) {
    const int d = m.dofadr[i], par = m.parent[i];
    T a[6];
    x_motion(s.X[i], par < 0 ? a0 : s.a[par], a);
    for (int k = 0; k < 6; ++k) a[k] += s.c[i][k];
    if (m.jtype[i] == FREE) {
      T rhs[6], x[6];
      for (int r = 0; r < 6; ++r) {
        T acc = 0;
        for (int k = 0; k < 6; ++k) acc += s.U0[6 * k + r] * a[k];
        rhs[r] = s.u0[r] - acc;
      }
      solve6(s.D0, rhs, x);
      for (int r = 0; r < 6; ++r) {
        s.qdd[d + r] = x[r];
        for (int k = 0; k < 6; ++k) a[k] += s.S0[6 * k + r] * x[r];
      }
    } else {
      T ua = 0;
      for (int k = 0; k < 6; ++k) ua += s.U[i][k] * a[k];
      T x = s.Dinv[i] * (s.u[i] - ua);
      s.qdd[d] = x;
      for (int k = 0; k < 6; ++k) a[k] += m.S[i][k] * x;
    }
    for (int k = 0; k < 6; ++k) s.a[i][k] = a[k];
  }
}

// ---- integration ----------------------------------------------------------------------

template <typename T>
HD void integrate(const Model<T>& m, T* q, T* qd, Scratch<T>& s) {
  const T dt = m.dt;
  for (int d = 0; d < m.nv; ++d) qd[d] += dt * s.qdd[d];
  for (int i = 0; i < m.nbody; ++i) {
    const int a = m.qadr[i], d = m.dofadr[i];
    if (m.jtype[i] != FREE) {
      q[a] += dt * qd[d];
      continue;
    }
    for (int k = 0; k < 3; ++k) q[a + k] += dt * qd[d + k];
    const T* w = qd + d + 3;
    T wn = sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    T half = T(0.5) * dt * wn;
    T sc = wn > T(1e-12) ? sin(half) / wn : T(0.5) * dt;
    T dq[4] = {cos(half), sc * w[0], sc * w[1], sc * w[2]};
    T* qq = q + a + 3;
    T r0 = qq[0] * dq[0] - qq[1] * dq[1] - qq[2] * dq[2] - qq[3] * dq[3];
    T r1 = qq[0] * dq[1] + qq[1] * dq[0] + qq[2] * dq[3] - qq[3] * dq[2];
    T r2 = qq[0] * dq[2] - qq[1] * dq[3] + qq[2] * dq[0] + qq[3] * dq[1];
    T r3 = qq[0] * dq[3] + qq[1] * dq[2] - qq[2] * dq[1] + qq[3] * dq[0];
    T n = sqrt(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3);
    qq[0] = r0 / n; qq[1] = r1 / n; qq[2] = r2 / n; qq[3] = r3 / n;
  }
}

// World pose and velocity of every body for the current state (for observations and
// rewards): xpos [nbody*3], xrot [nbody*9] row-major, xvel [nbody*6] = angular velocity
// and linear velocity of the body origin, both in world coordinates.
template <typename T>
HD void body_state(const Model<T>& m, const T* q, const T* qd, Scratch<T>& s,
                   T* xpos, T* xrot, T* xvel) {
  kinematics(m, q, qd, s);
  for (int i = 0; i < m.nbody; ++i) {
    for (int k = 0; k < 3; ++k) xpos[3 * i + k] = s.pw[i][k];
    for (int k = 0; k < 9; ++k) xrot[9 * i + k] = s.Rw[i][k];
    mat3_vec(s.Rw[i], s.v[i], xvel + 6 * i);
    mat3_vec(s.Rw[i], s.v[i] + 3, xvel + 6 * i + 3);
  }
}

// One control step for one env, state updated in place. `scale` may be null.
template <typename T>
HD void step_env(const Model<T>& m, T* q, T* qd, const T* ctrl, const T* scale, Scratch<T>& s) {
  const EnvScale<T> e = EnvScale<T>::from(scale);
  for (int sub = 0; sub < m.substeps; ++sub) {
    kinematics(m, q, qd, s);
    contact(m, e, s);
    joint_forces(m, e, q, qd, ctrl, s);
    aba(m, e, qd, s);
    integrate(m, q, qd, s);
  }
}

}  // namespace gs
