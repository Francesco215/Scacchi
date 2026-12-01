// What the repo's existing INT8 tensor-core GEMM achieves at the Go9 gate/up shape (K=192 -> N=1024),
// as a function of what it writes (BF16 vs fused SwiGLU+int8) and where the tensors live (L2 vs GDDR7).
#include "inkling_mma.cuh"
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace scacchi_inkling;

static double run(const char* name, int boards, bool swiglu, int reps, int sms) {
  const int cells = 81, K = 192, NW = 1024;
  const size_t M = (size_t)boards * cells;
  const int n_out = swiglu ? 512 : 1024;
  int8_t *X, *W; float *xs, *ws, *ysg; void* Y;
  cudaMalloc(&X, M * K); cudaMalloc(&W, (size_t)NW * K); cudaMalloc(&xs, M * 4); cudaMalloc(&ws, NW * 4);
  const size_t ybytes = swiglu ? M * 512 : M * 1024 * 2;
  cudaMalloc(&Y, ybytes); cudaMalloc(&ysg, M * 8 * 4);
  std::vector<int8_t> hx(M * K), hw((size_t)NW * K); std::vector<float> hxs(M, 0.02f), hws(NW, 0.01f);
  for (auto& v : hx) v = (int8_t)(rand() % 255 - 127);
  for (auto& v : hw) v = (int8_t)(rand() % 255 - 127);
  cudaMemcpy(X, hx.data(), hx.size(), cudaMemcpyHostToDevice); cudaMemcpy(W, hw.data(), hw.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(xs, hxs.data(), M * 4, cudaMemcpyHostToDevice); cudaMemcpy(ws, hws.data(), NW * 4, cudaMemcpyHostToDevice);
  const int grid = sms * 2;
  auto launch = [&]() {
    if (swiglu) {
      const int smem = gemm_smem_bytes<true, 64>();
      cudaFuncSetAttribute(inkling_gemm_kernel<true, true, 64, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
      inkling_gemm_kernel<true, true, 64, false><<<grid, GEMM_THREADS, smem>>>(X, xs, W, ws, Y, ysg, boards, cells, K, n_out, n_out, 0, nullptr);
    } else {
      const int smem = gemm_smem_bytes<false, 64>();
      cudaFuncSetAttribute(inkling_gemm_kernel<true, false, 64, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
      inkling_gemm_kernel<true, false, 64, false><<<grid, GEMM_THREADS, smem>>>(X, xs, W, ws, Y, nullptr, boards, cells, K, n_out, n_out, 0, nullptr);
    }
  };
  for (int i = 0; i < 3; ++i) launch();
  cudaDeviceSynchronize();
  cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
  cudaEventRecord(s); for (int r = 0; r < reps; ++r) launch(); cudaEventRecord(e); cudaEventSynchronize(e);
  float ms = 0; cudaEventElapsedTime(&ms, s, e);
  const double t = ms * 1e-3 / reps, ops = 2.0 * M * K * NW;
  printf("%-44s boards=%4d  out=%6.1f MB  %7.1f us  %6.1f TOPS\n", name, boards, ybytes / 1048576.0, t * 1e6, ops / t / 1e12);
  cudaError_t err = cudaGetLastError(); if (err != cudaSuccess) printf("   CUDA error: %s\n", cudaGetErrorString(err));
  cudaFree(X); cudaFree(W); cudaFree(xs); cudaFree(ws); cudaFree(Y); cudaFree(ysg);
  return t;
}

int main() {
  int sms = 0; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
  for (int boards : {128, 256, 512, 1024, 2048}) {
    run("INT8 gate/up -> BF16 [M,1024]", boards, false, 60, sms);
    run("INT8 gate/up + fused SwiGLU -> int8 [M,512]", boards, true, 60, sms);
  }
  return 0;
}
