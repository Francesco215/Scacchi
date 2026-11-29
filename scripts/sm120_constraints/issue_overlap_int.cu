// Can ordinary instructions hide behind tensor-core work when they run in OTHER warps of the same SM?
// Half the warps of each SM run pure INT8 MMA loops, the other half pure float/integer/exp loops.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cmath>

__device__ __forceinline__ void mma_s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// KIND: 0 = fmaf chains, 1 = integer xorshift, 2 = expf
template <int KIND>
__global__ void mixed(float* out, int mma_iters, int alu_iters, int mma_warps_mask, uint32_t seed) {
  const int warp = threadIdx.x >> 5;
  const bool is_mma = (mma_warps_mask >> ((warp >> 2) & 1)) & 1;  // warps 0-3,8-11,.. do MMA; 4-7,12-15,.. do the other work (same partitions)
  const bool is_alu = !is_mma;
  float s = 0.f;
  if (is_mma && mma_iters > 0) {
    int d[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) d[j][0] = d[j][1] = d[j][2] = d[j][3] = 0;
    uint32_t a[4], b[2];
    a[0] = seed * 2654435761u + threadIdx.x; a[1] = a[0] * 1664525u + 1013904223u;
    a[2] = a[1] * 1664525u + 1013904223u; a[3] = a[2] * 1664525u + 1013904223u;
    b[0] = a[3] * 1664525u + 1013904223u; b[1] = b[0] * 1664525u + 1013904223u;
    for (int i = 0; i < mma_iters; ++i) {
#pragma unroll
      for (int j = 0; j < 8; ++j) mma_s8(d[j], a, b[0], b[1]);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) s += (float)(d[j][0] + d[j][1] + d[j][2] + d[j][3]);
  } else if (is_alu && alu_iters > 0) {
    if (KIND == 0) {
      float f[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) f[j] = 1.0f + 1e-3f * (float)(threadIdx.x + j);
      for (int i = 0; i < alu_iters; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) f[j] = fmaf(f[j], 0.999f, 1e-4f);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) s += f[j];
    } else if (KIND == 1) {
      uint32_t x[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) x[j] = seed + threadIdx.x * 977u + j;
      for (int i = 0; i < alu_iters; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) { x[j] ^= x[j] << 13; x[j] ^= x[j] >> 17; x[j] ^= x[j] << 5; }   // xorshift: 6 integer instr
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) s += (float)(x[j] >> 8);
    } else {
      float f[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) f[j] = 1e-3f * (float)(threadIdx.x + j);
      for (int i = 0; i < alu_iters; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) f[j] = __expf(-f[j]);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) s += f[j];
    }
  }
  if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = s;
}

int main() {
  int sms = 0; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
  void* d_out; cudaMalloc(&d_out, 64);
  cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
  auto timed = [&](auto fn) {
    fn(); cudaDeviceSynchronize(); cudaEventRecord(s); fn(); cudaEventRecord(e); cudaEventSynchronize(e);
    float ms = 0; cudaEventElapsedTime(&ms, s, e); return (double)ms * 1e-3; };
  const int blocks = sms, threads = 1024;  // 32 warps per SM: per partition 4 MMA warps + 4 other warps
  const char* names[3] = {"fmaf", "xorshift(6 int)", "expf"};
  for (int kind = 1; kind < 2; ++kind) {
    auto launch = [&](int mi, int ai, int mask) {
      if (kind == 0) mixed<0><<<blocks, threads>>>((float*)d_out, mi, ai, mask, 3u);
      else if (kind == 1) mixed<1><<<blocks, threads>>>((float*)d_out, mi, ai, mask, 3u);
      else mixed<2><<<blocks, threads>>>((float*)d_out, mi, ai, mask, 3u);
    };
    // calibrate: MMA alone on the 8 even warps, ALU alone on the 8 odd warps, each ~0.6 s
    double t = timed([&] { launch(4000, 0, 1); }); const int mi = (int)(4000 * 0.6 / t);
    t = timed([&] { launch(0, 4000, 1); }); const int ai = (int)(4000 * 0.6 / t);
    const double t_mma = timed([&] { launch(mi, 0, 1); });
    const double t_alu = timed([&] { launch(0, ai, 1); });
    const double t_both = timed([&] { launch(mi, ai, 1); });
    const double tops = blocks * 16.0 * mi * 8 * 8192.0 / t_mma / 1e12;
    const double ginstr = blocks * 16.0 * (double)ai * 8 / t_alu / sms / 1e9;
    printf("%-12s  MMA alone (16 warps/SM): %.3fs = %6.1f TOPS | other alone (16 warps/SM): %.3fs = %5.2f G warp-instr/s/SM | both together: %.3fs"
           "  -> overlap %.0f%% (100%% = free, 0%% = fully additive)\n",
           names[kind], t_mma, tops, t_alu, ginstr, t_both, 100.0 * (t_mma + t_alu - t_both) / (t_mma < t_alu ? t_mma : t_alu));
  }
  return 0;
}
