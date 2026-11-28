// nvcc -O3 -gencode=arch=compute_120a,code=sm_120a scripts/bench_sm120_peak.cu -o /tmp/sm120-peak
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

static void check_cuda(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
    std::exit(EXIT_FAILURE);
  }
}

__global__ void bench_bf16(float* out, int iters) {
  float d[4][4] = {};
  uint32_t a[4] = {0x3f803f80u, 0x3f803f80u, 0x3f803f80u, 0x3f803f80u};
  uint32_t b[2] = {0x3f803f80u, 0x3f803f80u};
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                   : "+f"(d[j][0]),"+f"(d[j][1]),"+f"(d[j][2]),"+f"(d[j][3])
                   : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
  }
  if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = d[0][0] + d[1][0] + d[2][0] + d[3][0];
}

__global__ void bench_int8(int* out, int iters) {
  int d[4][4] = {};
  uint32_t a[4] = {0x01010101u, 0x01010101u, 0x01010101u, 0x01010101u};
  uint32_t b[2] = {0x01010101u, 0x01010101u};
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                   : "+r"(d[j][0]),"+r"(d[j][1]),"+r"(d[j][2]),"+r"(d[j][3])
                   : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
  }
  if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = d[0][0] + d[1][0] + d[2][0] + d[3][0];
}

__global__ void bench_fp8_f32(float* out, int iters) {
  float d[4][4] = {};
  uint32_t a[4] = {0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u};
  uint32_t b[2] = {0x38383838u, 0x38383838u};
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                   : "+f"(d[j][0]),"+f"(d[j][1]),"+f"(d[j][2]),"+f"(d[j][3])
                   : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
  }
  if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = d[0][0] + d[1][0] + d[2][0] + d[3][0];
}

__global__ void bench_fp8_f16(uint32_t* out, int iters) {
  uint32_t d[4][2] = {};
  uint32_t a[4] = {0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u};
  uint32_t b[2] = {0x38383838u, 0x38383838u};
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};\n"
                   : "+r"(d[j][0]),"+r"(d[j][1])
                   : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
  }
  if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = d[0][0] + d[1][0] + d[2][0] + d[3][0];
}

__global__ void bench_mxfp8(float* out, int iters) {
  float d[4][4] = {};
  uint32_t a[4] = {0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u};
  uint32_t b[2] = {0x38383838u, 0x38383838u};
  uint32_t sf = 0x7f7f7f7fu;
  uint16_t z = 0;
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                   "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{%11,%12},%10,{%11,%12};\n"
                   : "+f"(d[j][0]),"+f"(d[j][1]),"+f"(d[j][2]),"+f"(d[j][3])
                   : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]),"r"(sf),"h"(z),"h"(z));
  }
  if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = d[0][0] + d[1][0] + d[2][0] + d[3][0];
}

__global__ void bench_nvfp4(float* out, int iters) {
  float d[4][4] = {};
  uint32_t a[4] = {0x22222222u, 0x22222222u, 0x22222222u, 0x22222222u};
  uint32_t b[2] = {0x22222222u, 0x22222222u};
  uint32_t sf = 0x38383838u;
  uint16_t z = 0;
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                   "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{%11,%12},%10,{%11,%12};\n"
                   : "+f"(d[j][0]),"+f"(d[j][1]),"+f"(d[j][2]),"+f"(d[j][3])
                   : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]),"r"(sf),"h"(z),"h"(z));
  }
  if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = d[0][0] + d[1][0] + d[2][0] + d[3][0];
}

__global__ void bench_mxfp4(float* out, int iters) {
  float d[4][4] = {};
  uint32_t a[4] = {0x22222222u, 0x22222222u, 0x22222222u, 0x22222222u};
  uint32_t b[2] = {0x22222222u, 0x22222222u};
  uint32_t sf = 0x7f7f7f7fu;
  uint16_t z = 0;
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
                   "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{%11,%12},%10,{%11,%12};\n"
                   : "+f"(d[j][0]),"+f"(d[j][1]),"+f"(d[j][2]),"+f"(d[j][3])
                   : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]),"r"(sf),"h"(z),"h"(z));
  }
  if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = d[0][0] + d[1][0] + d[2][0] + d[3][0];
}

__global__ void bench_copy(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (; i < n; i += stride) dst[i] = src[i];
}

int main() {
  cudaDeviceProp device{};
  check_cuda(cudaGetDeviceProperties(&device, 0));
  int sms = 0, l2 = 0, mem_bw_bus = 0, smem_optin = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
  cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0);
  cudaDeviceGetAttribute(&mem_bw_bus, cudaDevAttrGlobalMemoryBusWidth, 0);
  cudaDeviceGetAttribute(&smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
  int smem_per_sm = 0;
  cudaDeviceGetAttribute(&smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, 0);
  printf("%s: SMs=%d, L2=%.1f MiB, Bus=%d-bit, SMEM/block_optin=%d B, SMEM/SM=%d B\n",
         device.name, sms, l2 / 1048576.0, mem_bw_bus, smem_optin, smem_per_sm);

  void *d_out; check_cuda(cudaMalloc(&d_out, 64));
  int blocks = sms * 4, threads = 256, iters = 20000;
  int warps = blocks * (threads / 32);

  auto run = [&](const char* name, auto fn, double flops_per_mma) {
    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
    fn(); check_cuda(cudaDeviceSynchronize());
    cudaEventRecord(s);
    fn();
    cudaEventRecord(e); check_cuda(cudaEventSynchronize(e));
    float ms = 0; cudaEventElapsedTime(&ms, s, e);
    double total_flops = (double)warps * iters * 4.0 * flops_per_mma;
    printf("%-16s: %6.2f ms -> %7.1f TFLOPS/TOPS\n", name, ms, total_flops / (ms * 1e-3) / 1e12);
    cudaEventDestroy(s); cudaEventDestroy(e);
  };

  run("BF16 (f32 acc)", [&]{ bench_bf16<<<blocks, threads>>>((float*)d_out, iters); }, 2.0 * 16 * 8 * 16);
  run("INT8 (s32 acc)", [&]{ bench_int8<<<blocks, threads>>>((int*)d_out, iters); }, 2.0 * 16 * 8 * 32);
  run("FP8  (f32 acc)", [&]{ bench_fp8_f32<<<blocks, threads>>>((float*)d_out, iters); }, 2.0 * 16 * 8 * 32);
  run("FP8  (f16 acc)", [&]{ bench_fp8_f16<<<blocks, threads>>>((uint32_t*)d_out, iters); }, 2.0 * 16 * 8 * 32);
  run("MXFP8(f32 acc)", [&]{ bench_mxfp8<<<blocks, threads>>>((float*)d_out, iters); }, 2.0 * 16 * 8 * 32);
  run("NVFP4(f32 acc)", [&]{ bench_nvfp4<<<blocks, threads>>>((float*)d_out, iters); }, 2.0 * 16 * 8 * 64);
  run("MXFP4(f32 acc)", [&]{ bench_mxfp4<<<blocks, threads>>>((float*)d_out, iters); }, 2.0 * 16 * 8 * 64);

  // Measure GDDR7 copy bandwidth (512 MB buffer) and L2 copy bandwidth (32 MB buffer)
  auto run_bw = [&](const char* name, size_t bytes, int reps) {
    void *a, *b; check_cuda(cudaMalloc(&a, bytes)); check_cuda(cudaMalloc(&b, bytes));
    cudaMemset(a, 1, bytes); cudaMemset(b, 0, bytes);
    size_t n = bytes / 16;
    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
    bench_copy<<<sms * 8, 256>>>((uint4*)a, (uint4*)b, n); check_cuda(cudaDeviceSynchronize());
    cudaEventRecord(s);
    for (int r = 0; r < reps; ++r) bench_copy<<<sms * 8, 256>>>((uint4*)a, (uint4*)b, n);
    cudaEventRecord(e); check_cuda(cudaEventSynchronize(e));
    float ms = 0; cudaEventElapsedTime(&ms, s, e);
    double gb = (double)reps * 2.0 * bytes / 1e9;
    printf("%-16s: %7.1f GB/s\n", name, gb / (ms * 1e-3));
    cudaFree(a); cudaFree(b);
    cudaEventDestroy(s); cudaEventDestroy(e);
  };
  run_bw("GDDR7 (512 MB)", 512ULL << 20, 20);
  run_bw("L2    ( 32 MB)", 32ULL << 20, 200);
  cudaFree(d_out);
  return 0;
}
