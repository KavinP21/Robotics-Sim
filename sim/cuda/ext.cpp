// PyTorch extension: holds the model (host copy + CUDA constant memory) and steps a batch
// of environments in place. CPU path runs the same physics.h code with at::parallel_for.
#include <ATen/Parallel.h>
#include <torch/extension.h>

#include "physics.h"

namespace py = pybind11;
using gs::Model;

#ifdef WITH_CUDA
void upload_cuda(const Model<float>& m);
void upload_cuda(const Model<double>& m);
void step_cuda(float* q, float* qd, const float* ctrl, const float* scale, int B, int nq, int nv, int nu, int block);
void step_cuda(double* q, double* qd, const double* ctrl, const double* scale, int B, int nq, int nv, int nu,
               int block);
void body_state_cuda(const float* q, const float* qd, int B, int nq, int nv, int nbody,
                     float* xpos, float* xrot, float* xvel, int block);
void body_state_cuda(const double* q, const double* qd, int B, int nq, int nv, int nbody,
                     double* xpos, double* xrot, double* xvel, int block);
#endif

namespace {

Model<float> g_model_f;
Model<double> g_model_d;
bool g_loaded = false;
int g_block = 128;

torch::Tensor get(const py::dict& d, const char* key) {
  TORCH_CHECK(d.contains(key), "model dict is missing '", key, "'");
  return d[key].cast<torch::Tensor>().contiguous().cpu();
}

template <typename Dst>
void copy_f(const py::dict& d, const char* key, Dst* dst, int64_t n) {
  auto t = get(d, key).to(torch::kFloat64);
  TORCH_CHECK(t.numel() == n, key, ": expected ", n, " values, got ", t.numel());
  const double* p = t.data_ptr<double>();
  for (int64_t i = 0; i < n; ++i) dst[i] = static_cast<Dst>(p[i]);
}

void copy_i(const py::dict& d, const char* key, int* dst, int64_t n) {
  auto t = get(d, key).to(torch::kInt64);
  TORCH_CHECK(t.numel() == n, key, ": expected ", n, " values, got ", t.numel());
  const int64_t* p = t.data_ptr<int64_t>();
  for (int64_t i = 0; i < n; ++i) dst[i] = static_cast<int>(p[i]);
}

template <typename T>
void fill(Model<T>& m, const py::dict& d) {
  int sizes[7];
  copy_i(d, "sizes", sizes, 7);
  m.nbody = sizes[0]; m.nq = sizes[1]; m.nv = sizes[2]; m.nu = sizes[3];
  m.nsphere = sizes[4]; m.has_ground = sizes[5]; m.substeps = sizes[6];
  TORCH_CHECK(m.nbody <= gs::MAX_BODIES && m.nv <= gs::MAX_DOFS && m.nq <= gs::MAX_Q &&
              m.nu <= gs::MAX_ACT && m.nsphere <= gs::MAX_SPHERES,
              "model too big for the kernel's fixed-size arrays (see physics.h)");
  const int nb = m.nbody, nv = m.nv, nu = m.nu, ns = m.nsphere;

  copy_i(d, "parent", m.parent, nb);
  copy_i(d, "jtype", m.jtype, nb);
  copy_i(d, "qadr", m.qadr, nb);
  copy_i(d, "dofadr", m.dofadr, nb);
  copy_f(d, "body_rot", &m.body_rot[0][0], nb * 9);
  copy_f(d, "body_pos", &m.body_pos[0][0], nb * 3);
  copy_f(d, "axis", &m.axis[0][0], nb * 3);
  copy_f(d, "anchor", &m.anchor[0][0], nb * 3);
  copy_f(d, "ref", m.ref, nb);
  copy_f(d, "S", &m.S[0][0], nb * 6);
  copy_f(d, "inertia", &m.inertia[0][0], nb * 36);
  copy_i(d, "limited", m.limited, nb);
  copy_f(d, "lim_lo", m.lim_lo, nb);
  copy_f(d, "lim_hi", m.lim_hi, nb);

  copy_f(d, "armature", m.armature, nv);
  copy_f(d, "damping", m.damping, nv);
  copy_f(d, "frictionloss", m.frictionloss, nv);
  copy_i(d, "actfrc_limited", m.actfrc_limited, nv);
  copy_f(d, "actfrc_lo", m.actfrc_lo, nv);
  copy_f(d, "actfrc_hi", m.actfrc_hi, nv);

  copy_i(d, "act_dof", m.act_dof, nu);
  copy_i(d, "act_qadr", m.act_qadr, nu);
  copy_i(d, "act_ctrllimited", m.act_ctrllimited, nu);
  copy_i(d, "act_forcelimited", m.act_forcelimited, nu);
  copy_f(d, "act_gear", m.act_gear, nu);
  copy_f(d, "act_gain", m.act_gain, nu);
  copy_f(d, "act_bias", &m.act_bias[0][0], nu * 3);
  copy_f(d, "act_ctrl_lo", m.act_ctrl_lo, nu);
  copy_f(d, "act_ctrl_hi", m.act_ctrl_hi, nu);
  copy_f(d, "act_force_lo", m.act_force_lo, nu);
  copy_f(d, "act_force_hi", m.act_force_hi, nu);

  copy_i(d, "sphere_body", m.sphere_body, ns);
  copy_f(d, "sphere_pos", &m.sphere_pos[0][0], ns * 3);
  copy_f(d, "sphere_r", m.sphere_r, ns);

  copy_f(d, "gravity", m.gravity, 3);
  T p[9];
  copy_f(d, "params", p, 9);
  m.ground_z = p[0]; m.dt = p[1]; m.k_contact = p[2]; m.c_contact = p[3]; m.mu = p[4];
  m.friction_vel = p[5]; m.k_limit = p[6]; m.c_limit = p[7]; m.frictionloss_vel = p[8];
}

void set_model(const py::dict& d) {
  fill(g_model_f, d);
  fill(g_model_d, d);
#ifdef WITH_CUDA
  if (d.contains("upload_cuda") && d["upload_cuda"].cast<bool>()) {
    upload_cuda(g_model_f);
    upload_cuda(g_model_d);
  }
#endif
  g_loaded = true;
}

template <typename T>
void step_cpu(const Model<T>& m, torch::Tensor q, torch::Tensor qd, torch::Tensor ctrl, const T* scale) {
  const int64_t B = q.size(0);
  T* qp = q.data_ptr<T>();
  T* qdp = qd.data_ptr<T>();
  const T* cp = ctrl.data_ptr<T>();
  at::parallel_for(0, B, 16, [&](int64_t b0, int64_t b1) {
    auto* s = new gs::Scratch<T>();
    for (int64_t b = b0; b < b1; ++b)
      gs::step_env(m, qp + b * m.nq, qdp + b * m.nv, cp + b * m.nu, scale ? scale + 4 * b : nullptr, *s);
    delete s;
  });
}

template <typename T>
const T* scale_ptr(const c10::optional<torch::Tensor>& scale, const torch::Tensor& q) {
  if (!scale.has_value()) return nullptr;
  const auto& s = *scale;
  TORCH_CHECK(s.is_contiguous() && s.dim() == 2 && s.size(0) == q.size(0) && s.size(1) == 4,
              "scale must be a contiguous [B, 4] tensor (contact_stiffness, friction, gain, mass)");
  TORCH_CHECK(s.scalar_type() == q.scalar_type() && s.device() == q.device(), "scale dtype/device mismatch");
  return s.data_ptr<T>();
}

void step(torch::Tensor q, torch::Tensor qd, torch::Tensor ctrl, c10::optional<torch::Tensor> scale) {
  TORCH_CHECK(g_loaded, "call set_model first");
  TORCH_CHECK(q.is_contiguous() && qd.is_contiguous() && ctrl.is_contiguous(), "tensors must be contiguous");
  TORCH_CHECK(q.dim() == 2 && qd.dim() == 2 && ctrl.dim() == 2, "expected [B, n] tensors");
  TORCH_CHECK(q.scalar_type() == qd.scalar_type() && q.scalar_type() == ctrl.scalar_type(), "dtype mismatch");
  TORCH_CHECK(q.device() == qd.device() && q.device() == ctrl.device(), "device mismatch");
  const int B = static_cast<int>(q.size(0));
  TORCH_CHECK(q.size(1) == g_model_f.nq && qd.size(1) == g_model_f.nv && ctrl.size(1) == g_model_f.nu &&
              qd.size(0) == B && ctrl.size(0) == B, "shape doesn't match the loaded model");

  if (q.is_cuda()) {
#ifdef WITH_CUDA
    if (q.scalar_type() == torch::kFloat32)
      step_cuda(q.data_ptr<float>(), qd.data_ptr<float>(), ctrl.data_ptr<float>(), scale_ptr<float>(scale, q), B,
                g_model_f.nq, g_model_f.nv, g_model_f.nu, g_block);
    else
      step_cuda(q.data_ptr<double>(), qd.data_ptr<double>(), ctrl.data_ptr<double>(), scale_ptr<double>(scale, q),
                B, g_model_d.nq, g_model_d.nv, g_model_d.nu, g_block);
    return;
#else
    TORCH_CHECK(false, "built without CUDA");
#endif
  }
  if (q.scalar_type() == torch::kFloat32) step_cpu(g_model_f, q, qd, ctrl, scale_ptr<float>(scale, q));
  else step_cpu(g_model_d, q, qd, ctrl, scale_ptr<double>(scale, q));
}

template <typename T>
void body_state_cpu(const Model<T>& m, const torch::Tensor& q, const torch::Tensor& qd,
                    torch::Tensor& xpos, torch::Tensor& xrot, torch::Tensor& xvel) {
  const T* qp = q.data_ptr<T>();
  const T* qdp = qd.data_ptr<T>();
  T *xp = xpos.data_ptr<T>(), *xr = xrot.data_ptr<T>(), *xv = xvel.data_ptr<T>();
  const int nb = m.nbody;
  at::parallel_for(0, q.size(0), 64, [&](int64_t b0, int64_t b1) {
    auto* s = new gs::Scratch<T>();
    for (int64_t b = b0; b < b1; ++b)
      gs::body_state(m, qp + b * m.nq, qdp + b * m.nv, *s, xp + b * nb * 3, xr + b * nb * 9, xv + b * nb * 6);
    delete s;
  });
}

std::vector<torch::Tensor> body_state(torch::Tensor q, torch::Tensor qd) {
  TORCH_CHECK(g_loaded, "call set_model first");
  TORCH_CHECK(q.is_contiguous() && qd.is_contiguous() && q.scalar_type() == qd.scalar_type(), "bad q/qd");
  const int B = static_cast<int>(q.size(0)), nb = g_model_f.nbody;
  auto opts = q.options();
  auto xpos = torch::empty({B, nb, 3}, opts);
  auto xrot = torch::empty({B, nb, 3, 3}, opts);
  auto xvel = torch::empty({B, nb, 6}, opts);
  const bool f32 = q.scalar_type() == torch::kFloat32;
  if (q.is_cuda()) {
#ifdef WITH_CUDA
    if (f32)
      body_state_cuda(q.data_ptr<float>(), qd.data_ptr<float>(), B, g_model_f.nq, g_model_f.nv, nb,
                      xpos.data_ptr<float>(), xrot.data_ptr<float>(), xvel.data_ptr<float>(), g_block);
    else
      body_state_cuda(q.data_ptr<double>(), qd.data_ptr<double>(), B, g_model_d.nq, g_model_d.nv, nb,
                      xpos.data_ptr<double>(), xrot.data_ptr<double>(), xvel.data_ptr<double>(), g_block);
#else
    TORCH_CHECK(false, "built without CUDA");
#endif
  } else if (f32) {
    body_state_cpu(g_model_f, q, qd, xpos, xrot, xvel);
  } else {
    body_state_cpu(g_model_d, q, qd, xpos, xrot, xvel);
  }
  return {xpos, xrot, xvel};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
  mod.def("set_model", &set_model);
  mod.def("step", &step, "advance every env one control step, in place",
          py::arg("q"), py::arg("qd"), py::arg("ctrl"), py::arg("scale") = py::none());
  mod.def("body_state", &body_state, "world xpos [B,nb,3], xrot [B,nb,3,3], xvel [B,nb,6] (ang, lin)");
  mod.def("set_block_size", [](int b) { g_block = b; });
  mod.def("scratch_bytes", [](bool dbl) {
    return dbl ? sizeof(gs::Scratch<double>) : sizeof(gs::Scratch<float>);
  });
#ifdef WITH_CUDA
  mod.attr("with_cuda") = true;
#else
  mod.attr("with_cuda") = false;
#endif
}
