// Test-only entry point for comparing the intermediate Q/K/V bytes with NumPy.
#include <cstdint>
#include "kata_tf_sm120.cuh"

using namespace scacchi_kata_tf_sm120;

extern "C" int run_qkv(int boards, int side, int fp4, int mixed, const uintptr_t* inputs, uint8_t* output) {
  KataTfSm120Params p{};
  p.max_boards = boards;
  p.cells = side * side;
  p.s_pad32 = (p.cells + 31) & ~31;
  p.act_stride = fp4 && !mixed ? 96 : 192;
  p.sf_stride = fp4 || mixed ? 12 : 6;
  p.d_boards = reinterpret_cast<const int*>(inputs[0]);
  p.sc_act_data = reinterpret_cast<uint8_t*>(inputs[1]);
  p.sc_act_sf = reinterpret_cast<uint8_t*>(inputs[2]);
  const auto* weights = reinterpret_cast<const uint8_t*>(inputs[3]);
  const auto* scales = reinterpret_cast<const uint8_t*>(inputs[4]);
  p.w_qkv_outer = reinterpret_cast<const float*>(inputs[5]);
  p.qk_norm_sb = reinterpret_cast<const float*>(inputs[6]);
  p.rope_cs = reinterpret_cast<const float*>(inputs[7]);
  p.qkv_fp8_scales = reinterpret_cast<const float*>(inputs[8]);
  const size_t bytes = 3ull * boards * K_H * p.s_pad32 * K_D;
  cudaError_t error = cudaMalloc(&p.sc_qkv, bytes);
  if (error != cudaSuccess) return error;
  error = cudaMemset(p.sc_qkv, 0xa5, bytes);
  if (error == cudaSuccess) {
    const int blocks = (boards * p.cells + K_BM128 - 1) / K_BM128;
    if (fp4 && p.cells <= K_QKV_ROPE_MAX_CELLS) {
      const int shared = K_QKV_FP4_SMEM + 2 * p.cells * K_D * sizeof(float);
      sm120_qkv_qknorm_rope_kernel<true, true><<<blocks, 256, shared>>>(p, 0, 0, boards, weights, scales);
    } else if (fp4) {
      sm120_qkv_qknorm_rope_kernel<true><<<blocks, 256, K_QKV_FP4_SMEM>>>(p, 0, 0, boards, weights, scales);
    } else {
      sm120_qkv_qknorm_rope_kernel<false><<<blocks, 256, 32512>>>(p, 0, 0, boards, weights, scales);
    }
    error = cudaGetLastError();
    if (error == cudaSuccess) error = cudaMemcpy(output, p.sc_qkv, bytes, cudaMemcpyDeviceToHost);
  }
  cudaFree(p.sc_qkv);
  return error;
}
