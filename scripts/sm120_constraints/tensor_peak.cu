// Sustained INT8 / BF16 tensor-core peak on this GPU, with a sweep over warps per SM.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

template <int NACC>
__global__ void bench_int8(int* out, int iters, uint32_t seed) {
  int d[NACC][4];
#pragma unroll
  for (int j = 0; j < NACC; ++j) { d[j][0] = d[j][1] = d[j][2] = d[j][3] = 0; }
  uint32_t a[4], b[2];
  // data-dependent (non-constant) operands so nothing can be folded
  a[0] = seed * 2654435761u + threadIdx.x; a[1] = a[0] * 1664525u + 1013904223u;
  a[2] = a[1] * 1664525u + 1013904223u; a[3] = a[2] * 1664525u + 1013904223u;
  b[0] = a[3] * 1664525u + 1013904223u; b[1] = b[0] * 1664525u + 1013904223u;
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int j = 0; j < NACC; ++j)
      asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                   : "+r"(d[j][0]),"+r"(d[j][1]),"+r"(d[j][2]),"+r"(d[j][3])
                   : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
  }
  int s = 0;
#pragma unroll
  for (int j = 0; j < NACC; ++j) s += d[j][0] + d[j][1] + d[j][2] + d[j][3];
  if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = s;
}

template <int NACC>
__global__ void bench_bf16(float* out, int iters, uint32_t seed) {
  float d[NACC][4];
#pragma unroll
  for (int j = 0; j < NACC; ++j) { d[j][0] = d[j][1] = d[j][2] = d[j][3] = 0.f; }
  uint32_t a[4] = {0x3f803f80u, 0x3f803f80u, 0x3f803f80u, 0x3f803f80u};
  uint32_t b[2] = {0x3f803f80u + (seed & 0), 0x3f803f80u};
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int j = 0; j < NACC; ++j)
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                   : "+f"(d[j][0]),"+f"(d[j][1]),"+f"(d[j][2]),"+f"(d[j][3])
                   : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
  }
  float s = 0;
#pragma unroll
  for (int j = 0; j < NACC; ++j) s += d[j][0] + d[j][1] + d[j][2] + d[j][3];
  if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = s;
}

int main(int argc, char** argv) {
  int sms = 0; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
  int l2 = 0; cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0);
  int smem_sm = 0; cudaDeviceGetAttribute(&smem_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, 0);
  int smem_blk = 0; cudaDeviceGetAttribute(&smem_blk, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
  int regs = 0; cudaDeviceGetAttribute(&regs, cudaDevAttrMaxRegistersPerMultiprocessor, 0);
  int clk = 0; cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0);
  int thr_sm = 0; cudaDeviceGetAttribute(&thr_sm, cudaDevAttrMaxThreadsPerMultiProcessor, 0);
  printf("SMs=%d L2=%.1fMB smem/SM=%d smem/block=%d regs/SM=%d threads/SM=%d clockRate=%d kHz\n",
         sms, l2 / 1048576.0, smem_sm, smem_blk, regs, thr_sm, clk);
  double secs = argc > 1 ? atof(argv[1]) : 0.3;
  void* d_out; cudaMalloc(&d_out, 64);
  auto time_it = [&](auto fn) {
    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
    cudaEventRecord(s); fn(); cudaEventRecord(e); cudaEventSynchronize(e);
    float ms = 0; cudaEventElapsedTime(&ms, s, e); return (double)ms * 1e-3;
  };
  printf("%-8s %-10s %-6s %-12s\n", "kind", "warps/SM", "nacc", "TOPS");
  for (int warps_per_sm : {1, 2, 3, 4, 8, 16, 32, 48}) {
    const int threads = 32 * (warps_per_sm >= 16 ? 16 : warps_per_sm);
    const int blocks = sms * (warps_per_sm >= 16 ? warps_per_sm / 16 : 1);
    const double warps = (double)blocks * threads / 32;
    for (int nacc : {4, 8}) {
      auto launch = [&](int iters) {
        if (nacc == 4) bench_int8<4><<<blocks, threads>>>((int*)d_out, iters, 12345u);
        else bench_int8<8><<<blocks, threads>>>((int*)d_out, iters, 12345u);
      };
      launch(1000); cudaDeviceSynchronize();
      double t0 = time_it([&] { launch(20000); });
      int iters = (int)(20000 * secs / t0);
      double t = time_it([&] { launch(iters); });
      printf("%-8s %-10d %-6d %-12.1f (%.2fs)\n", "int8", warps_per_sm, nacc,
             warps * iters * nacc * 2.0 * 16 * 8 * 32 / t / 1e12, t);
    }
  }
  {
    const int threads = 256, blocks = sms * 4; const double warps = blocks * 8.0;
    bench_bf16<4><<<blocks, threads>>>((float*)d_out, 1000, 1u); cudaDeviceSynchronize();
    double t0 = time_it([&] { bench_bf16<4><<<blocks, threads>>>((float*)d_out, 20000, 1u); });
    int iters = (int)(20000 * secs / t0);
    double t = time_it([&] { bench_bf16<4><<<blocks, threads>>>((float*)d_out, iters, 1u); });
    printf("%-8s %-10d %-6d %-12.1f (%.2fs)\n", "bf16", 32, 4, warps * iters * 4 * 2.0 * 16 * 8 * 16 / t / 1e12, t);
  }
  return 0;
}
