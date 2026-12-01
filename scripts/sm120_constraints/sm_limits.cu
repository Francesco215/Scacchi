// Per-SM constraints around the INT8 tensor core on this GPU:
//  (1) how many ordinary instructions can be issued per MMA before the tensor rate drops,
//  (2) the inner-loop ceiling when operands come from shared memory through ldmatrix,
//  (3) kernel launch overhead, (4) memory bandwidths (L2 and GDDR7).
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

__device__ __forceinline__ void mma_s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void ldm(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

// (1) NALU float multiply-adds per MMA, executed by the same warp between MMAs.
template <int NALU>
__global__ void mma_plus_alu(float* out, int iters, uint32_t seed) {
  int d[8][4];
#pragma unroll
  for (int j = 0; j < 8; ++j) d[j][0] = d[j][1] = d[j][2] = d[j][3] = 0;
  uint32_t a[4], b[2];
  a[0] = seed * 2654435761u + threadIdx.x; a[1] = a[0] * 1664525u + 1013904223u;
  a[2] = a[1] * 1664525u + 1013904223u; a[3] = a[2] * 1664525u + 1013904223u;
  b[0] = a[3] * 1664525u + 1013904223u; b[1] = b[0] * 1664525u + 1013904223u;
  float f[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) f[j] = 1.0f + 1e-3f * (float)(threadIdx.x + j);
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      mma_s8(d[j], a, b[0], b[1]);
#pragma unroll
      for (int e = 0; e < NALU; ++e) f[(j + e) & 7] = fmaf(f[(j + e) & 7], 0.999f, 1e-4f);  // 8 independent chains
    }
  }
  float s = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) s += f[j] + (float)(d[j][0] + d[j][1] + d[j][2] + d[j][3]);
  if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = s;
}

// (2) GEMM inner loop with operands resident in shared memory (no global traffic at all).
// Tile 128 tokens x 64 outputs, K = 192: 8 warps, each 32 x 32 (2 m16 x 4 n8), 6 k32 steps.
__device__ __forceinline__ int swz64(int row, int chunk) { return row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4); }
template <bool SWIZZLE>
__global__ void __launch_bounds__(256, 2) smem_gemm(int* out, int reps) {
  extern __shared__ __align__(16) char smem[];
  // A: 3 panels of [128][64 B]; W: 3 panels of [64][64 B]
  const uint32_t s0 = smem_u32(smem);
  for (int i = threadIdx.x; i < (3 * 128 * 64 + 3 * 64 * 64) / 4; i += 256)
    reinterpret_cast<uint32_t*>(smem)[i] = (i * 2654435761u) & 0x3f3f3f3fu;
  __syncthreads();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wm = warp >> 1, wn = warp & 1;
  int acc[2][4][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0;
  for (int r = 0; r < reps; ++r) {
#pragma unroll
    for (int ks = 0; ks < 6; ++ks) {
      const uint32_t a_tile = s0 + (ks >> 1) * (128 * 64);
      const uint32_t b_tile = s0 + 3 * 128 * 64 + (ks >> 1) * (64 * 64);
      uint32_t a[2][4], b[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int row = wm * 32 + mi * 16 + (lane & 15), chunk = (ks & 1) * 2 + (lane >> 4);
        ldm(a[mi], a_tile + (SWIZZLE ? swz64(row, chunk) : row * 64 + chunk * 16));
      }
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        const int brow = wn * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3), chunk = (ks & 1) * 2 + ((lane >> 3) & 1);
        ldm(b[np], b_tile + (SWIZZLE ? swz64(brow, chunk) : brow * 64 + chunk * 16));
      }
#pragma unroll
      for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) mma_s8(acc[mi][nj], a[mi], b[nj >> 1][(nj & 1) * 2], b[nj >> 1][(nj & 1) * 2 + 1]);
    }
  }
  int s = 0;
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) s += acc[i][j][0] + acc[i][j][1] + acc[i][j][2] + acc[i][j][3];
  if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = s;
}

__global__ void tiny_kernel(int* out) { if (threadIdx.x == 0) out[blockIdx.x & 63] += 1; }

__global__ void copy_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (; i < n; i += stride) dst[i] = src[i];
}
__global__ void read_kernel(const uint4* __restrict__ src, uint32_t* out, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; const size_t stride = (size_t)gridDim.x * blockDim.x;
  uint32_t acc = 0; for (; i < n; i += stride) { uint4 v = src[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
  if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = acc;
}
__global__ void write_kernel(uint4* __restrict__ dst, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (; i < n; i += stride) dst[i] = make_uint4((uint32_t)i, 1u, 2u, 3u);
}

static double secs(cudaEvent_t s, cudaEvent_t e) { float ms = 0; cudaEventElapsedTime(&ms, s, e); return ms * 1e-3; }

int main() {
  int sms = 0; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
  void* d_out; cudaMalloc(&d_out, 4096); cudaMemset(d_out, 0, 4096);
  cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
  auto timed = [&](auto fn) { fn(); cudaDeviceSynchronize(); cudaEventRecord(s); fn(); cudaEventRecord(e); cudaEventSynchronize(e); return secs(s, e); };

  printf("== (1) ordinary float instructions issued per INT8 MMA (16 warps/SM), sustained ~1 s each\n");
  {
    const int blocks = sms, threads = 512; const double warps = blocks * 16.0;
    auto run = [&](int nalu, auto launch) {
      double t0 = timed([&] { launch(4000); }); int iters = (int)(4000 * 1.0 / t0);
      double t = timed([&] { launch(iters); });
      printf("   %2d extra instr/MMA : %7.1f TOPS   (%5.1f M instr/s per SM alongside)\n", nalu,
             warps * iters * 8 * 8192.0 / t / 1e12, warps * iters * 8.0 * nalu / t / sms / 1e6);
    };
    run(0,  [&](int it) { mma_plus_alu<0><<<blocks, threads>>>((float*)d_out, it, 1u); });
    run(2,  [&](int it) { mma_plus_alu<2><<<blocks, threads>>>((float*)d_out, it, 1u); });
    run(4,  [&](int it) { mma_plus_alu<4><<<blocks, threads>>>((float*)d_out, it, 1u); });
    run(8,  [&](int it) { mma_plus_alu<8><<<blocks, threads>>>((float*)d_out, it, 1u); });
    run(16, [&](int it) { mma_plus_alu<16><<<blocks, threads>>>((float*)d_out, it, 1u); });
    run(32, [&](int it) { mma_plus_alu<32><<<blocks, threads>>>((float*)d_out, it, 1u); });
    run(64, [&](int it) { mma_plus_alu<64><<<blocks, threads>>>((float*)d_out, it, 1u); });
  }

  printf("== (2) GEMM inner loop, operands in shared memory via ldmatrix (128x64 tile, K=192, 2 CTAs/SM x 8 warps)\n");
  {
    const int bytes = 3 * 128 * 64 + 3 * 64 * 64;
    cudaFuncSetAttribute(smem_gemm<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    cudaFuncSetAttribute(smem_gemm<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    const int blocks = sms * 2; const double warps = blocks * 8.0;
    for (int sw = 1; sw >= 0; --sw) {
      auto launch = [&](int reps) { if (sw) smem_gemm<true><<<blocks, 256, bytes>>>((int*)d_out, reps); else smem_gemm<false><<<blocks, 256, bytes>>>((int*)d_out, reps); };
      double t0 = timed([&] { launch(400); }); int reps = (int)(400 * 1.0 / t0);
      double t = timed([&] { launch(reps); });
      printf("   %-22s: %7.1f TOPS\n", sw ? "bank-conflict-free" : "unswizzled (conflicts)", warps * reps * 48 * 8192.0 / t / 1e12);
    }
  }

  printf("== (3) kernel launch overhead (back-to-back, same stream)\n");
  for (int grid : {1, 170, 340}) {
    const int n = 2000;
    for (int i = 0; i < 100; ++i) tiny_kernel<<<grid, 32>>>((int*)d_out);
    cudaDeviceSynchronize();
    cudaEventRecord(s);
    for (int i = 0; i < n; ++i) tiny_kernel<<<grid, 32>>>((int*)d_out);
    cudaEventRecord(e); cudaEventSynchronize(e);
    printf("   grid %3d x 32 threads: %.2f us per launch\n", grid, secs(s, e) / n * 1e6);
  }

  printf("== (4) memory bandwidth\n");
  auto bw = [&](const char* name, size_t bytes, int reps) {
    void *a, *b; cudaMalloc(&a, bytes); cudaMalloc(&b, bytes); cudaMemset(a, 1, bytes); cudaMemset(b, 0, bytes);
    const size_t n = bytes / 16; const int g = sms * 8;
    read_kernel<<<g, 256>>>((uint4*)a, (uint32_t*)d_out, n); write_kernel<<<g, 256>>>((uint4*)b, n); copy_kernel<<<g, 256>>>((uint4*)a, (uint4*)b, n);
    cudaDeviceSynchronize();
    cudaEventRecord(s); for (int r = 0; r < reps; ++r) read_kernel<<<g, 256>>>((uint4*)a, (uint32_t*)d_out, n); cudaEventRecord(e); cudaEventSynchronize(e);
    const double rd = (double)reps * bytes / secs(s, e) / 1e9;
    cudaEventRecord(s); for (int r = 0; r < reps; ++r) write_kernel<<<g, 256>>>((uint4*)b, n); cudaEventRecord(e); cudaEventSynchronize(e);
    const double wr = (double)reps * bytes / secs(s, e) / 1e9;
    cudaEventRecord(s); for (int r = 0; r < reps; ++r) copy_kernel<<<g, 256>>>((uint4*)a, (uint4*)b, n); cudaEventRecord(e); cudaEventSynchronize(e);
    const double cp = (double)reps * 2.0 * bytes / secs(s, e) / 1e9;
    printf("   %-18s read %7.0f GB/s   write %7.0f GB/s   copy (r+w) %7.0f GB/s\n", name, rd, wr, cp);
    cudaFree(a); cudaFree(b);
  };
  bw("8 MB (in L2)", 8ull << 20, 400);
  bw("32 MB (in L2)", 32ull << 20, 100);
  bw("64 MB (r+w > L2)", 64ull << 20, 50);
  bw("256 MB (GDDR7)", 256ull << 20, 20);
  bw("1 GB (GDDR7)", 1024ull << 20, 6);
  return 0;
}
