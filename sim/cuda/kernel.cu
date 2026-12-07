// v1 kernel: one thread per environment, every substep fused into one launch per control
// step. Model in constant memory (every thread reads the same address -> broadcast),
// per-env scratch in local memory.
#include <cuda_runtime.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#include "physics.h"

using gs::Model;

__constant__ Model<float> c_model_f;
__constant__ Model<double> c_model_d;

template <typename T> __device__ __forceinline__ const Model<T>& cmodel();
template <> __device__ __forceinline__ const Model<float>& cmodel<float>() { return c_model_f; }
template <> __device__ __forceinline__ const Model<double>& cmodel<double>() { return c_model_d; }

template <typename T>
__global__ void step_kernel(T* __restrict__ q, T* __restrict__ qd, const T* __restrict__ ctrl,
                            const T* __restrict__ scale, int B, int nq, int nv, int nu) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= B) return;
  const Model<T>& m = cmodel<T>();

  T ql[gs::MAX_Q], qdl[gs::MAX_DOFS], cl[gs::MAX_ACT];
  for (int k = 0; k < nq; ++k) ql[k] = q[(size_t)b * nq + k];
  for (int k = 0; k < nv; ++k) qdl[k] = qd[(size_t)b * nv + k];
  for (int k = 0; k < nu; ++k) cl[k] = ctrl[(size_t)b * nu + k];

  T sl[4];
  const T* sp = nullptr;
  if (scale) {
    for (int k = 0; k < 4; ++k) sl[k] = scale[(size_t)b * 4 + k];
    sp = sl;
  }
  gs::Scratch<T> s;
  gs::step_env(m, ql, qdl, cl, sp, s);

  for (int k = 0; k < nq; ++k) q[(size_t)b * nq + k] = ql[k];
  for (int k = 0; k < nv; ++k) qd[(size_t)b * nv + k] = qdl[k];
}

template <typename T>
__global__ void body_state_kernel(const T* __restrict__ q, const T* __restrict__ qd, int B, int nq, int nv,
                                  int nbody, T* __restrict__ xpos, T* __restrict__ xrot, T* __restrict__ xvel) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= B) return;
  gs::Scratch<T> s;
  gs::body_state(cmodel<T>(), q + (size_t)b * nq, qd + (size_t)b * nv, s,
                 xpos + (size_t)b * nbody * 3, xrot + (size_t)b * nbody * 9, xvel + (size_t)b * nbody * 6);
}

template <typename T>
static void launch_body_state(const T* q, const T* qd, int B, int nq, int nv, int nbody,
                              T* xpos, T* xrot, T* xvel, int block) {
  const int grid = (B + block - 1) / block;
  body_state_kernel<T><<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(q, qd, B, nq, nv, nbody, xpos, xrot, xvel);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void body_state_cuda(const float* q, const float* qd, int B, int nq, int nv, int nbody,
                     float* xpos, float* xrot, float* xvel, int block) {
  launch_body_state(q, qd, B, nq, nv, nbody, xpos, xrot, xvel, block);
}

void body_state_cuda(const double* q, const double* qd, int B, int nq, int nv, int nbody,
                     double* xpos, double* xrot, double* xvel, int block) {
  launch_body_state(q, qd, B, nq, nv, nbody, xpos, xrot, xvel, block);
}

void upload_cuda(const Model<float>& m) {
  C10_CUDA_CHECK(cudaMemcpyToSymbol(c_model_f, &m, sizeof(m)));
}

void upload_cuda(const Model<double>& m) {
  C10_CUDA_CHECK(cudaMemcpyToSymbol(c_model_d, &m, sizeof(m)));
}

template <typename T>
static void launch(T* q, T* qd, const T* ctrl, const T* scale, int B, int nq, int nv, int nu, int block) {
  const int grid = (B + block - 1) / block;
  auto stream = at::cuda::getCurrentCUDAStream();
  step_kernel<T><<<grid, block, 0, stream>>>(q, qd, ctrl, scale, B, nq, nv, nu);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void step_cuda(float* q, float* qd, const float* ctrl, const float* scale, int B, int nq, int nv, int nu,
               int block) {
  launch(q, qd, ctrl, scale, B, nq, nv, nu, block);
}

void step_cuda(double* q, double* qd, const double* ctrl, const double* scale, int B, int nq, int nv, int nu,
               int block) {
  launch(q, qd, ctrl, scale, B, nq, nv, nu, block);
}
