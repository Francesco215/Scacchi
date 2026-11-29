// Fused signed-INT8 training kernels for the flat KataTransformer trunk (192 channels).
//
// Design rules, from measurements on the RTX 5090 (scripts/sm120_constraints):
//   * An ordinary instruction costs about 1/16 of an INT8 tensor multiply and does not hide behind
//     one, so every tensor is quantized once, inside the kernel that produces it.
//   * Global memory reaches an SM at about 36 GB/s, and only when every 8 lanes of a warp move one
//     128-byte-aligned line to (or from) one 128-byte-aligned line of shared memory. Misaligned
//     lines halve that; scattered 16-byte pieces cut it 3.5x. Weights and intermediate operands are
//     therefore stored in global memory in exactly the layout the consuming kernel keeps in shared
//     memory, and every transfer is a straight 16-byte-vector copy.
//   * ldmatrix is nearly free only if the 8 rows of each matrix sit in different banks. Operand
//     tiles are K/32 panels of [rows][32 bytes] with the two 16-byte halves swapped on rows 4..7 of
//     every 8, so one ldmatrix reads 512 contiguous bytes without a conflict.
//   * Scalar shared-memory accesses are laid out so the 32 lanes of a warp hit 32 different banks:
//     row-major tiles rotate their 16-byte chunks by the row index inside each 128-byte line.
//   * Wide activations never leave a kernel as BF16: the SwiGLU hidden state lives in shared memory
//     one 64-channel group at a time.
//
// One CTA per SM, 16 warps, 128 tokens per tile. Token rows are [board * cells + cell].

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace scacchi_kata_fused {

constexpr int C = 192;        // trunk channels
constexpr int T = 128;        // tokens per tile
constexpr int THREADS = 512;  // 16 warps
constexpr int GRP = 64;       // hidden channels per SwiGLU group

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(const void* dst_smem, const void* src, bool valid = true) {
  const int bytes = valid ? 16 : 0;  // zero fill when invalid
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst_smem)), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void ldm(uint32_t (&r)[4], const void* smem_ptr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(smem_ptr)));
}
__device__ __forceinline__ void ldm_t(uint32_t (&r)[4], const void* smem_ptr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(smem_ptr)));
}
__device__ __forceinline__ void mma_s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Two floats -> two E4M3 bytes (lo in the low byte), saturating. Used only for tensors that are
// saved for the backward pass and never enter a tensor multiply.
__device__ __forceinline__ uint16_t pack_e4m3x2(float lo, float hi) {
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(out) : "f"(hi), "f"(lo));
  return out;
}
__device__ __forceinline__ float2 unpack_e4m3x2(uint16_t v) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(v));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

// Address of byte `kbyte` of row `row` in a tile stored as swizzled panels of [ROWS][32 bytes].
template <int ROWS>
__device__ __forceinline__ int8_t* at(int8_t* tile, int row, int kbyte) {
  return tile + (kbyte >> 5) * (ROWS * 32) + row * 32 + ((((kbyte >> 4) ^ (row >> 2)) & 1) << 4) + (kbyte & 15);
}

// Row-major scalar tiles: row `row` holds `lines` 128-byte lines; chunk `chunk` (16 bytes) of a line is
// stored at position (chunk + row) mod 8 of that line. Returns the byte offset of the chunk.
__device__ __forceinline__ int rot_chunk(int row, int chunk, int row_bytes) {
  return row * row_bytes + (((chunk & ~7) | ((chunk + row) & 7)) << 4);
}

// Weight-gradient operands are stored (in global memory and in the consuming kernel's shared memory)
// as tiles of [width / 16 panels][128 token slots][16 bytes]. Slot order puts tokens
// {0,1,4,5,8,9,12,13} + 2j of each 16 into 8 consecutive slots, which is the order ldmatrix.trans
// needs to build the transposed fragments.
__device__ __forceinline__ int token_slot(int t) { return (t & ~0xF) | ((t & 2) << 2) | ((t >> 1) & 6) | (t & 1); }
__device__ __forceinline__ int slot_token(int s) { return (s & ~0xF) | ((s & 4) << 1) | ((s & 2) << 1) | ((s & 8) >> 2) | (s & 1); }
constexpr int PANEL16 = T * 16;  // bytes of one 16-channel panel of a weight-gradient operand tile

__device__ __forceinline__ uint32_t pack_s8x4(int a, int b, int c, int d) {
  return (uint32_t)(a & 0xff) | ((uint32_t)(b & 0xff) << 8) | ((uint32_t)(c & 0xff) << 16) | ((uint32_t)d << 24);
}
__device__ __forceinline__ uint16_t pack_s8x2(int a, int b) {
  return static_cast<uint16_t>((a & 0xff) | ((b & 0xff) << 8));
}

// Logistic function from the hardware tanh: 3 instructions, absolute error below 4e-6.
__device__ __forceinline__ float sigmoid_f32(float g) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * g));
  return fmaf(0.5f, t, 0.5f);
}

// Per-token scale from the largest magnitude. A zero row quantizes to zeros with scale 1.
__device__ __forceinline__ float scale_from_peak(float peak) { return peak > 0.f ? peak * (1.0f / 127.0f) : 1.0f; }
__device__ __forceinline__ float inverse_from_peak(float peak) { return peak > 0.f ? 127.0f / peak : 0.f; }

// Stochastic rounding. One LCG stream per thread and tile, seeded by a hash of (seed, tile, thread),
// so results do not depend on scheduling and a rerun with the same seed is bit-identical.
__device__ __forceinline__ uint32_t rng_seed(uint32_t seed, uint32_t tile, uint32_t thread) {
  uint32_t h = seed ^ (tile * 0x9E3779B9u) ^ (thread * 0x85EBCA6Bu);
  h ^= h >> 16; h *= 0x7FEB352Du; h ^= h >> 15; h *= 0x846CA68Bu; h ^= h >> 16;
  return h;
}
// v is already divided by the scale, |v| <= 127. Returns floor(v + u) with u uniform in [0, 1), or
// round-half-up when `stochastic` is false. E[result] = v in the stochastic case.
__device__ __forceinline__ int quant_dither(float v, uint32_t& r, bool stochastic) {
  r = r * 1664525u + 1013904223u;
  const float u = stochastic ? (float)(r >> 8) * 0x1p-24f : 0.5f;
  return __float2int_rd(v + u);
}

// Two-digit operands. The activation operand of a weight gradient also carries the per-token scale of
// the cotangent it is contracted with, and on real batches those scales span four orders of magnitude
// inside a tile. Seven bits under one scale per tile leave most tokens below one step, and that
// rounding noise is white: it is small in the gradient but Muon's orthogonalization raises it to the
// same step size as the signal. Such operands are rounded to 15 bits and stored as two signed INT8
// digits, q = 128 * hi + lo, which the weight-gradient kernel contracts as two channel groups with
// scales 128 * s and s.
constexpr float LEVELS2 = 16319.0f;  // 127 * 128 + 63
__device__ __forceinline__ float scale2_from_peak(float peak) { return peak > 0.f ? peak * (1.0f / LEVELS2) : 1.0f; }
__device__ __forceinline__ float inverse2_from_peak(float peak) { return peak > 0.f ? LEVELS2 / peak : 0.f; }
__device__ __forceinline__ void split_digits(int q, int& hi, int& lo) {
  hi = (q + 64) >> 7;
  lo = q - (hi << 7);
}

// RMSNorm with affine and per-token INT8 quantization, for one of the 4 threads that share a token.
// `v` holds this thread's 48 channels of the token (zeros for a padding row) and is overwritten by the
// normalized values; `q` receives their INT8 codes as three 16-byte vectors. Returns the token's
// largest magnitude and, in `rstd`, its inverse RMS. The 4 threads must be consecutive lanes.
// With SILU the normalized values pass through SiLU before they are quantized (the trunk's final norm).
template <bool SILU = false>
__device__ __forceinline__ float norm_quantize_values(float (&v)[48], bool ok, int c0, float eps, const float* GAM,
                                                      const float* BET, uint4 (&q)[3], float& rstd) {
  float sumsq = 0.f;
#pragma unroll
  for (int i = 0; i < 48; ++i) sumsq = fmaf(v[i], v[i], sumsq);
  sumsq += __shfl_xor_sync(0xffffffffu, sumsq, 1);
  sumsq += __shfl_xor_sync(0xffffffffu, sumsq, 2);
  const float r = rsqrtf(sumsq * (1.0f / C) + eps);
  float peak = 0.f;
#pragma unroll
  for (int i = 0; i < 12; ++i) {
    const float4 ga = *reinterpret_cast<const float4*>(GAM + c0 + i * 4);
    const float4 be = *reinterpret_cast<const float4*>(BET + c0 + i * 4);
    v[i * 4 + 0] = fmaf(v[i * 4 + 0] * r, ga.x, be.x);
    v[i * 4 + 1] = fmaf(v[i * 4 + 1] * r, ga.y, be.y);
    v[i * 4 + 2] = fmaf(v[i * 4 + 2] * r, ga.z, be.z);
    v[i * 4 + 3] = fmaf(v[i * 4 + 3] * r, ga.w, be.w);
    if constexpr (SILU) {
#pragma unroll
      for (int j = 0; j < 4; ++j) v[i * 4 + j] = v[i * 4 + j] * sigmoid_f32(v[i * 4 + j]);
    }
    peak = fmaxf(fmaxf(peak, fmaxf(fabsf(v[i * 4 + 0]), fabsf(v[i * 4 + 1]))),
                 fmaxf(fabsf(v[i * 4 + 2]), fabsf(v[i * 4 + 3])));
  }
  if (!ok) peak = 0.f;
  peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 1));
  peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 2));
  const float inv = inverse_from_peak(peak);
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int b = i * 16 + j * 4;
      w[j] = pack_s8x4(__float2int_rn(v[b] * inv), __float2int_rn(v[b + 1] * inv),
                       __float2int_rn(v[b + 2] * inv), __float2int_rn(v[b + 3] * inv));
    }
    q[i] = make_uint4(w[0], w[1], w[2], w[3]);
  }
  rstd = r;
  return peak;
}

__device__ __forceinline__ void unpack_bf16x8_masked(const uint4& u, bool ok, float* v) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[j]));
    v[j * 2] = ok ? f.x : 0.f;
    v[j * 2 + 1] = ok ? f.y : 0.f;
  }
}

// One 128-token tile read from global memory: 4 threads per token, 48 channels each. Writes the tile to
// shared memory (operand panels), to global memory in the weight-gradient layout, and the token scales.
__device__ __forceinline__ void norm_quantize_tile(const __nv_bfloat16* x, int M, int m0, float eps, const float* GAM,
                                                   const float* BET, int8_t* XN, float* SXV, int8_t* xq_tile,
                                                   float* sx, float* rstd) {
  const int tid = threadIdx.x;
  const int row = tid >> 2, part = tid & 3;
  const int m = m0 + row;
  const bool ok = m < M;
  const int c0 = part * 48;
  float v[48];
  const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)(ok ? m : 0) * C + c0);
#pragma unroll
  for (int i = 0; i < 6; ++i) unpack_bf16x8_masked(src[i], ok, v + i * 8);
  uint4 q[3];
  float r;
  const float peak = norm_quantize_values(v, ok, c0, eps, GAM, BET, q, r);
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    *reinterpret_cast<uint4*>(at<T>(XN, row, c0 + i * 16)) = q[i];
    *reinterpret_cast<uint4*>(xq_tile + (part * 3 + i) * PANEL16 + token_slot(row) * 16) = q[i];
  }
  if (part == 0) {
    const float s = scale_from_peak(peak);
    SXV[row] = s;
    if (ok) {
      sx[m] = s;
      rstd[m] = r;
    }
  }
}

// Per-token INT8 quantization of one 128-token tile of a BF16 tensor, 4 threads per token. DITHER
// selects the rounding of cotangents (stochastic, or round-half-up when `stochastic` is false) over
// round-to-nearest. Writes the tile to shared memory, to global memory in the weight-gradient layout
// when `q_tile` is given, and the token scales; returns the scale of the calling thread's token.
template <bool DITHER>
__device__ __forceinline__ float quantize_tile(const __nv_bfloat16* rows, int M, int m0, int8_t* TILE, float* SCALE,
                                               int8_t* q_tile, uint32_t& rng, bool stochastic) {
  const int tid = threadIdx.x;
  const int row = tid >> 2, part = tid & 3;
  const int m = m0 + row;
  const bool ok = m < M;
  const int c0 = part * 48;
  float v[48];
  float peak = 0.f;
  const uint4* src = reinterpret_cast<const uint4*>(rows + (size_t)(ok ? m : 0) * C + c0);
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    const uint4 u = src[i];
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[j]));
      v[i * 8 + j * 2] = f.x;
      v[i * 8 + j * 2 + 1] = f.y;
      peak = fmaxf(peak, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
  if (!ok) peak = 0.f;
  peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 1));
  peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 2));
  const float inv = inverse_from_peak(peak);
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int b = i * 16 + j * 4;
      if constexpr (DITHER) {
        const int q0 = quant_dither(v[b] * inv, rng, stochastic), q1 = quant_dither(v[b + 1] * inv, rng, stochastic);
        const int q2 = quant_dither(v[b + 2] * inv, rng, stochastic), q3 = quant_dither(v[b + 3] * inv, rng, stochastic);
        w[j] = pack_s8x4(q0, q1, q2, q3);
      } else {
        w[j] = pack_s8x4(__float2int_rn(v[b] * inv), __float2int_rn(v[b + 1] * inv),
                         __float2int_rn(v[b + 2] * inv), __float2int_rn(v[b + 3] * inv));
      }
    }
    const uint4 q = make_uint4(w[0], w[1], w[2], w[3]);
    *reinterpret_cast<uint4*>(at<T>(TILE, row, c0 + i * 16)) = q;
    if (q_tile != nullptr) *reinterpret_cast<uint4*>(q_tile + (part * 3 + i) * PANEL16 + token_slot(row) * 16) = q;
  }
  const float s = scale_from_peak(peak);
  if (part == 0) SCALE[row] = s;
  return s;
}

// ------------------------------------------------------------------------------------------------
// FFN forward:  y = x + down(silu(gate(xn)) * up(xn)),  xn = RMSNorm(x) * gamma + beta
//
//   xn      per-token signed INT8 (saved: it is the B operand of the gate/up weight gradient)
//   gate/up INT8 x INT8 -> INT32, 64 hidden channels at a time
//   hidden  per-(token, 64-group) signed INT8, shared memory only
//   down    INT8 x INT8 -> INT32, flushed to float once per group with the group's scale
//   g, u    saved as E4M3 for the backward pass
// ------------------------------------------------------------------------------------------------
struct FfnFwd {
  const __nv_bfloat16* x;  // [M][192]
  const float* gamma;      // [192]
  const float* beta;       // [192]
  const int8_t* wgu;       // [groups][6 panels][128 rows][32]: rows are [64 gate | 64 up] of the group
  const float* sgu;        // [2F] row scales, same pairing
  const int8_t* wd;        // [groups][2 panels][192 rows][32]: the group's 64 columns of the down weights
  const float* sd;         // [192] row scales
  __nv_bfloat16* y;        // [M][192]
  int8_t* xnq;             // [tiles][12 panels][128 slots][16]
  float* sx;               // [M]
  float* rstd;             // [M]
  uint8_t* gu;             // [M][2F] E4M3; per group, 4 bytes per channel pair: g, g, u, u
  int M;
  int F;
  float eps;
};

// Shared-memory map (bytes). XN and WGU are adjacent: together they hold the BF16 residual tile at the end.
constexpr int FF_XN = 0;                      // [128][192] int8 panels
constexpr int FF_WGU = FF_XN + T * C;         // [128][192] int8 panels
constexpr int FF_WD = FF_WGU + 128 * C;       // [192][64]  int8 panels
constexpr int FF_SG = FF_WD + C * GRP;        // [128][64]  int8 panels
constexpr int FF_GUS = FF_SG + T * GRP;       // [128][128] E4M3 staging of g and u (rotated chunks)
constexpr int FF_SXV = FF_GUS + T * 128;      // [128] f32 token scales of xn
constexpr int FF_SSG = FF_SXV + T * 4;        // [128] f32 token scales of the current group
constexpr int FF_MX = FF_SSG + T * 4;         // [2][128] f32 partial maxima
constexpr int FF_SGU = FF_MX + 2 * T * 4;     // [128] f32 row scales of the current gate/up block
constexpr int FF_SD = FF_SGU + 128 * 4;       // [192] f32
constexpr int FF_GAM = FF_SD + C * 4;         // [192] f32
constexpr int FF_BET = FF_GAM + C * 4;        // [192] f32
constexpr int FFN_FWD_SMEM = FF_BET + C * 4;

__global__ void __launch_bounds__(THREADS, 1) ffn_fwd_kernel(FfnFwd p) {
  extern __shared__ __align__(128) char smem[];
  int8_t* XN = reinterpret_cast<int8_t*>(smem + FF_XN);
  int8_t* WGU = reinterpret_cast<int8_t*>(smem + FF_WGU);
  int8_t* WD = reinterpret_cast<int8_t*>(smem + FF_WD);
  int8_t* SG = reinterpret_cast<int8_t*>(smem + FF_SG);
  char* GUS = smem + FF_GUS;
  float* SXV = reinterpret_cast<float*>(smem + FF_SXV);
  float* SSG = reinterpret_cast<float*>(smem + FF_SSG);
  float* MX = reinterpret_cast<float*>(smem + FF_MX);
  float* SGU = reinterpret_cast<float*>(smem + FF_SGU);
  float* SD = reinterpret_cast<float*>(smem + FF_SD);
  float* GAM = reinterpret_cast<float*>(smem + FF_GAM);
  float* BET = reinterpret_cast<float*>(smem + FF_BET);
  char* XRES = smem + FF_XN;  // [128][384 B] bf16 residual (rotated chunks), overlays XN | WGU

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp >> 1, wn = warp & 1;  // 8 row warps (16 tokens) x 2 column warps
  const int gq = lane >> 2, tq = lane & 3;
  const int r0 = wm * 16 + gq, r1 = r0 + 8;  // the two token rows whose outputs this thread holds
  const int n_tiles = (p.M + T - 1) / T;
  const int groups = p.F / GRP;
  const int F2 = 2 * p.F;

  if (tid < C) {
    SD[tid] = p.sd[tid];
    GAM[tid] = p.gamma[tid];
    BET[tid] = p.beta[tid];
  }

  // Weight blocks are stored in global memory exactly as they sit in shared memory.
  auto load_wgu = [&](int g) {
#pragma unroll
    for (int i = tid; i < 128 * C / 16; i += THREADS) cp_async16(WGU + i * 16, p.wgu + (size_t)g * (128 * C) + i * 16);
    if (tid < 32) cp_async16(SGU + tid * 4, p.sgu + g * 128 + tid * 4);
  };
  auto load_wd = [&](int g) {
#pragma unroll
    for (int i = tid; i < C * GRP / 16; i += THREADS) cp_async16(WD + i * 16, p.wd + (size_t)g * (C * GRP) + i * 16);
  };

  for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
    const int m0 = tile * T;
    __syncthreads();  // tables written; the previous tile has finished copying its outputs out of XN | WGU
    load_wgu(0);
    cp_async_commit();

    norm_quantize_tile(p.x, p.M, m0, p.eps, GAM, BET, XN, SXV, p.xnq + (size_t)tile * (T * C), p.sx, p.rstd);

    float fa[12][4];  // down-projection sums of this thread: 12 tiles of 8 output channels
#pragma unroll
    for (int j = 0; j < 12; ++j) fa[j][0] = fa[j][1] = fa[j][2] = fa[j][3] = 0.f;

    for (int g = 0; g < groups; ++g) {
      cp_async_wait<0>();  // gate/up block g
      __syncthreads();     // ... and every warp is done with the previous group's WD and SG
      load_wd(g);
      cp_async_commit();

      // ---- gate/up: 16 tokens x (32 gate + 32 up) rows per warp, K = 192 in 6 steps.
      int ga[4][4], ua[4][4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        ga[j][0] = ga[j][1] = ga[j][2] = ga[j][3] = 0;
        ua[j][0] = ua[j][1] = ua[j][2] = ua[j][3] = 0;
      }
#pragma unroll
      for (int ks = 0; ks < 6; ++ks) {
        uint32_t a[4];
        ldm(a, at<T>(XN, wm * 16 + (lane & 15), ks * 32 + (lane >> 4) * 16));
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int wrow = wn * 32 + half * 16 + (lane & 7) + ((lane >> 4) << 3);
          const int kb = ks * 32 + ((lane >> 3) & 1) * 16;
          uint32_t b[4];
          ldm(b, at<128>(WGU, wrow, kb));
          mma_s8(ga[half * 2], a, b[0], b[1]);
          mma_s8(ga[half * 2 + 1], a, b[2], b[3]);
          ldm(b, at<128>(WGU, 64 + wrow, kb));
          mma_s8(ua[half * 2], a, b[0], b[1]);
          mma_s8(ua[half * 2 + 1], a, b[2], b[3]);
        }
      }

      // ---- SwiGLU, stage g and u, per-(token, group) quantization of the hidden state.
      const float sx0 = SXV[r0], sx1 = SXV[r1];
      float hs[4][4];
      float mx0 = 0.f, mx1 = 0.f;
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        const int col = wn * 32 + nj * 8 + 2 * tq;  // hidden channel within the group
        const float2 sg = *reinterpret_cast<const float2*>(SGU + col);
        const float2 su = *reinterpret_cast<const float2*>(SGU + 64 + col);
        const float g00 = (float)ga[nj][0] * (sx0 * sg.x), g01 = (float)ga[nj][1] * (sx0 * sg.y);
        const float g10 = (float)ga[nj][2] * (sx1 * sg.x), g11 = (float)ga[nj][3] * (sx1 * sg.y);
        const float u00 = (float)ua[nj][0] * (sx0 * su.x), u01 = (float)ua[nj][1] * (sx0 * su.y);
        const float u10 = (float)ua[nj][2] * (sx1 * su.x), u11 = (float)ua[nj][3] * (sx1 * su.y);
        // One 4-byte word per lane: [g, g, u, u] for this thread's channel pair.
        *reinterpret_cast<uint32_t*>(GUS + rot_chunk(r0, wn * 4 + nj, 128) + 4 * tq) =
            (uint32_t)pack_e4m3x2(g00, g01) | ((uint32_t)pack_e4m3x2(u00, u01) << 16);
        *reinterpret_cast<uint32_t*>(GUS + rot_chunk(r1, wn * 4 + nj, 128) + 4 * tq) =
            (uint32_t)pack_e4m3x2(g10, g11) | ((uint32_t)pack_e4m3x2(u10, u11) << 16);
        hs[nj][0] = g00 * sigmoid_f32(g00) * u00;
        hs[nj][1] = g01 * sigmoid_f32(g01) * u01;
        hs[nj][2] = g10 * sigmoid_f32(g10) * u10;
        hs[nj][3] = g11 * sigmoid_f32(g11) * u11;
        mx0 = fmaxf(mx0, fmaxf(fabsf(hs[nj][0]), fabsf(hs[nj][1])));
        mx1 = fmaxf(mx1, fmaxf(fabsf(hs[nj][2]), fabsf(hs[nj][3])));
      }
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
      if (tq == 0) {
        MX[wn * T + r0] = mx0;
        MX[wn * T + r1] = mx1;
      }
      __syncthreads();  // partial maxima and staged g, u visible; every warp has finished reading XN and WGU
      if (g + 1 < groups) {
        load_wgu(g + 1);
      } else {
        // Last group: XN | WGU are free, bring in the BF16 residual for the output.
#pragma unroll
        for (int i = tid; i < T * 24; i += THREADS) {
          const int row = i / 24, chunk = i % 24;
          const int m = m0 + row;
          cp_async16(XRES + rot_chunk(row, chunk, 2 * C),
                     reinterpret_cast<const char*>(p.x) + (size_t)(m < p.M ? m : 0) * (C * 2) + chunk * 16, m < p.M);
        }
      }
      cp_async_commit();
      // Coalesced copy of the staged g | u rows to global memory: 2 vectors per thread.
#pragma unroll
      for (int i = tid; i < T * 8; i += THREADS) {
        const int row = i >> 3, chunk = i & 7;
        if (m0 + row < p.M)
          *reinterpret_cast<uint4*>(p.gu + (size_t)(m0 + row) * F2 + g * 128 + chunk * 16) =
              *reinterpret_cast<const uint4*>(GUS + rot_chunk(row, chunk, 128));
      }
      const float pk0 = fmaxf(mx0, MX[(1 - wn) * T + r0]);
      const float pk1 = fmaxf(mx1, MX[(1 - wn) * T + r1]);
      const float inv0 = inverse_from_peak(pk0), inv1 = inverse_from_peak(pk1);
      if (wn == 0 && tq == 0) {
        SSG[r0] = scale_from_peak(pk0);
        SSG[r1] = scale_from_peak(pk1);
      }
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        const int col = wn * 32 + nj * 8 + 2 * tq;
        *reinterpret_cast<uint16_t*>(at<T>(SG, r0, col)) =
            pack_s8x2(__float2int_rn(hs[nj][0] * inv0), __float2int_rn(hs[nj][1] * inv0));
        *reinterpret_cast<uint16_t*>(at<T>(SG, r1, col)) =
            pack_s8x2(__float2int_rn(hs[nj][2] * inv1), __float2int_rn(hs[nj][3] * inv1));
      }
      cp_async_wait<1>();  // down slice g (the next gate/up block or the residual may still be in flight)
      __syncthreads();

      // ---- down partial: 16 tokens x 96 output channels per warp, K = 64 in 2 steps.
      int ka[12][4];
#pragma unroll
      for (int j = 0; j < 12; ++j) ka[j][0] = ka[j][1] = ka[j][2] = ka[j][3] = 0;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t a[4];
        ldm(a, at<T>(SG, wm * 16 + (lane & 15), ks * 32 + (lane >> 4) * 16));
#pragma unroll
        for (int pr = 0; pr < 6; ++pr) {
          uint32_t b[4];
          ldm(b, at<C>(WD, wn * 96 + pr * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 32 + ((lane >> 3) & 1) * 16));
          mma_s8(ka[pr * 2], a, b[0], b[1]);
          mma_s8(ka[pr * 2 + 1], a, b[2], b[3]);
        }
      }
      const float s0 = SSG[r0], s1 = SSG[r1];
#pragma unroll
      for (int j = 0; j < 12; ++j) {
        fa[j][0] = fmaf((float)ka[j][0], s0, fa[j][0]);
        fa[j][1] = fmaf((float)ka[j][1], s0, fa[j][1]);
        fa[j][2] = fmaf((float)ka[j][2], s1, fa[j][2]);
        fa[j][3] = fmaf((float)ka[j][3], s1, fa[j][3]);
      }
    }

    // ---- residual add in shared memory, then a coalesced BF16 copy to global memory.
    cp_async_wait<0>();
    __syncthreads();
#pragma unroll
    for (int nj = 0; nj < 12; ++nj) {
      const int c = wn * 96 + nj * 8 + 2 * tq;
      const float2 sd = *reinterpret_cast<const float2*>(SD + c);
      __nv_bfloat162* x0 = reinterpret_cast<__nv_bfloat162*>(XRES + rot_chunk(r0, wn * 12 + nj, 2 * C) + 4 * tq);
      __nv_bfloat162* x1 = reinterpret_cast<__nv_bfloat162*>(XRES + rot_chunk(r1, wn * 12 + nj, 2 * C) + 4 * tq);
      const float2 xin0 = __bfloat1622float2(*x0), xin1 = __bfloat1622float2(*x1);
      *x0 = __floats2bfloat162_rn(fmaf(fa[nj][0], sd.x, xin0.x), fmaf(fa[nj][1], sd.y, xin0.y));
      *x1 = __floats2bfloat162_rn(fmaf(fa[nj][2], sd.x, xin1.x), fmaf(fa[nj][3], sd.y, xin1.y));
    }
    __syncthreads();
#pragma unroll
    for (int i = tid; i < T * 24; i += THREADS) {
      const int row = i / 24, chunk = i % 24;
      if (m0 + row < p.M)
        *reinterpret_cast<uint4*>(reinterpret_cast<char*>(p.y) + (size_t)(m0 + row) * (C * 2) + chunk * 16) =
            *reinterpret_cast<const uint4*>(XRES + rot_chunk(row, chunk, 2 * C));
    }
  }
}

// ------------------------------------------------------------------------------------------------
// FFN backward, token-local part. Given dy (cotangent of the FFN branch output) it produces
//   dxn   = d loss / d xn                         (BF16; the RMSNorm backward is applied by the caller)
//   dyq   per-token INT8 of dy                    (B operand of the down weight gradient)
//   spq   two INT8 digits of S * scale(dy), tile scale  (A operand of the down weight gradient)
//   dgq   INT8 of [dG | dU] * scale(xn), tile scale  (A operand of the gate/up weight gradient)
// The per-token scale of each B operand is folded into its A operand before quantization, so the
// weight-gradient kernel contracts over tokens in pure INT32 with one scale per tile and group.
// ------------------------------------------------------------------------------------------------
struct FfnBwd {
  const __nv_bfloat16* dy;  // [M][192]
  const float* sx;          // [M] token scales of the saved xn
  const uint8_t* gu;        // [M][2F] saved g, u (E4M3, layout of FfnFwd::gu)
  const int8_t* wdt;        // [groups][6 panels][64 rows][32]: down weights, one row per hidden channel
  const float* swdt;        // [F]
  const int8_t* wgt;        // [groups][4 panels][192 rows][32]: gate/up weights, one row per input channel,
                            //   128 columns per group ordered [64 gate | 64 up]
  const float* swgt;        // [192]
  __nv_bfloat16* dxn;       // [M][192]
  int8_t* dyq;              // [chunk tiles][12 panels][128 slots][16]
  int8_t* spq;              // [chunk tiles][2 digits][F / 16 panels][128 slots][16]
  float* ts;                // [chunk tiles][2 digits][groups]
  int8_t* dgq;              // [chunk tiles][2F / 16 panels][128 slots][16]
  float* tg;                // [chunk tiles][groups]
  int M;
  int F;
  int tile0;                // first tile of the chunk
  int n_tiles;              // tiles in the chunk
  const uint32_t* seed;     // one word on the device
  int stochastic;
};

// DYQ | WDT | GUB are adjacent: together they hold the BF16 dxn tile at the end.
constexpr int FB_DYQ = 0;                         // [128][192] int8 panels
constexpr int FB_WDT = FB_DYQ + T * C;            // [64][192]  int8 panels
constexpr int FB_GUB = FB_WDT + GRP * C;          // [128][128] saved g/u of the group, then the two digits of S' (rotated chunks)
constexpr int FB_DGS = FB_GUB + T * 128;          // [128][128] int8 panels: [dG | dU] of the group
constexpr int FB_WGT = FB_DGS + T * 128;          // [192][128] int8 panels
constexpr int FB_SDY = FB_WGT + C * 128;          // [128] f32
constexpr int FB_SXV = FB_SDY + T * 4;            // [128] f32
constexpr int FB_SWD = FB_SXV + T * 4;            // [64] f32 row scales of the current WDT block
constexpr int FB_WMX = FB_SWD + GRP * 4;          // [16][2] f32 per-warp maxima
constexpr int FB_SWT = FB_WMX + 32 * 4;           // [192] f32
constexpr int FFN_BWD_SMEM = FB_SWT + C * 4;
static_assert(FB_DGS >= T * 2 * C, "the dxn staging tile must fit in DYQ | WDT | GUB");
static_assert(FFN_BWD_SMEM <= 101376, "shared memory of one CTA");

__global__ void __launch_bounds__(THREADS, 1) ffn_bwd_kernel(FfnBwd p) {
  extern __shared__ __align__(128) char smem[];
  int8_t* DYQ = reinterpret_cast<int8_t*>(smem + FB_DYQ);
  int8_t* WDT = reinterpret_cast<int8_t*>(smem + FB_WDT);
  char* GUB = smem + FB_GUB;
  int8_t* DGS = reinterpret_cast<int8_t*>(smem + FB_DGS);
  int8_t* WGT = reinterpret_cast<int8_t*>(smem + FB_WGT);
  float* SDY = reinterpret_cast<float*>(smem + FB_SDY);
  float* SXV = reinterpret_cast<float*>(smem + FB_SXV);
  float* SWD = reinterpret_cast<float*>(smem + FB_SWD);
  float* WMX = reinterpret_cast<float*>(smem + FB_WMX);
  float* SWT = reinterpret_cast<float*>(smem + FB_SWT);
  char* DXS = smem + FB_DYQ;  // [128][384 B] bf16 dxn (rotated chunks), overlays DYQ | WDT | GUB

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp >> 1, wn = warp & 1;
  const int gq = lane >> 2, tq = lane & 3;
  const int r0 = wm * 16 + gq, r1 = r0 + 8;
  const int groups = p.F / GRP;
  const int F2 = 2 * p.F;
  const bool stochastic = p.stochastic != 0;

  if (tid < C) SWT[tid] = p.swgt[tid];

  auto load_wdt = [&](int g) {
#pragma unroll
    for (int i = tid; i < GRP * C / 16; i += THREADS) cp_async16(WDT + i * 16, p.wdt + (size_t)g * (GRP * C) + i * 16);
    if (tid < 16) cp_async16(SWD + tid * 4, p.swdt + g * GRP + tid * 4);
  };
  auto load_wgt = [&](int g) {
#pragma unroll
    for (int i = tid; i < C * 128 / 16; i += THREADS) cp_async16(WGT + i * 16, p.wgt + (size_t)g * (C * 128) + i * 16);
  };

  for (int tl = blockIdx.x; tl < p.n_tiles; tl += gridDim.x) {
    const int tile = p.tile0 + tl;
    const int m0 = tile * T;   // first token of the tile
    uint32_t rng = rng_seed(*p.seed, (uint32_t)tile, (uint32_t)tid);

    auto load_gub = [&](int g) {
#pragma unroll
      for (int i = tid; i < T * 8; i += THREADS) {
        const int row = i >> 3, chunk = i & 7;
        const int m = m0 + row;
        cp_async16(GUB + rot_chunk(row, chunk, 128), p.gu + (size_t)(m < p.M ? m : 0) * F2 + g * 128 + chunk * 16, m < p.M);
      }
    };

    __syncthreads();  // SWT written; the previous tile has copied its dxn out of DYQ | WDT | GUB
    load_wdt(0);
    load_gub(0);
    cp_async_commit();

    quantize_tile<true>(p.dy, p.M, m0, DYQ, SDY, p.dyq + (size_t)tl * (T * C), rng, stochastic);
    if ((tid & 3) == 0) SXV[tid >> 2] = m0 + (tid >> 2) < p.M ? p.sx[m0 + (tid >> 2)] : 1.0f;

    float fa[12][4];  // dxn sums of this thread: 12 tiles of 8 input channels
#pragma unroll
    for (int j = 0; j < 12; ++j) fa[j][0] = fa[j][1] = fa[j][2] = fa[j][3] = 0.f;

    for (int g = 0; g < groups; ++g) {
      cp_async_wait<0>();  // WDT block g (and, for g = 0, the g/u rows)
      __syncthreads();     // every warp is done with the previous group's DGS, WGT and S' staging
      load_wgt(g);
      if (g > 0) load_gub(g);
      cp_async_commit();

      // ---- dS = dy @ Wd for 64 hidden channels: 16 tokens x 32 channels per warp, K = 192.
      int da[4][4];
#pragma unroll
      for (int j = 0; j < 4; ++j) da[j][0] = da[j][1] = da[j][2] = da[j][3] = 0;
#pragma unroll
      for (int ks = 0; ks < 6; ++ks) {
        uint32_t a[4];
        ldm(a, at<T>(DYQ, wm * 16 + (lane & 15), ks * 32 + (lane >> 4) * 16));
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          uint32_t b[4];
          ldm(b, at<GRP>(WDT, wn * 32 + half * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 32 + ((lane >> 3) & 1) * 16));
          mma_s8(da[half * 2], a, b[0], b[1]);
          mma_s8(da[half * 2 + 1], a, b[2], b[3]);
        }
      }
      cp_async_wait<0>();  // g/u rows of this group (and the WGT slice)
      __syncthreads();     // ... loaded by every thread, not only this one

      // ---- SwiGLU backward. vg = dG * sx, vu = dU * sx, vs = S * sdy for this thread's 16 channels x rows.
      const float sdy0 = SDY[r0], sdy1 = SDY[r1];
      const float sx0 = SXV[r0], sx1 = SXV[r1];
      float vg[4][4], vu[4][4], vs[4][4];
      float mg = 0.f, ms = 0.f;
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        const int col = wn * 32 + nj * 8 + 2 * tq;
        const float2 sw = *reinterpret_cast<const float2*>(SWD + col);
        const uint32_t w0 = *reinterpret_cast<const uint32_t*>(GUB + rot_chunk(r0, wn * 4 + nj, 128) + 4 * tq);
        const uint32_t w1 = *reinterpret_cast<const uint32_t*>(GUB + rot_chunk(r1, wn * 4 + nj, 128) + 4 * tq);
        const float2 g0 = unpack_e4m3x2((uint16_t)(w0 & 0xffffu)), u0 = unpack_e4m3x2((uint16_t)(w0 >> 16));
        const float2 g1 = unpack_e4m3x2((uint16_t)(w1 & 0xffffu)), u1 = unpack_e4m3x2((uint16_t)(w1 >> 16));
        const float gg[4] = {g0.x, g0.y, g1.x, g1.y};
        const float uu[4] = {u0.x, u0.y, u1.x, u1.y};
        const float sc[4] = {sdy0 * sw.x, sdy0 * sw.y, sdy1 * sw.x, sdy1 * sw.y};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float sxr = e < 2 ? sx0 : sx1, sdr = e < 2 ? sdy0 : sdy1;
          const float ds = (float)da[nj][e] * sc[e];
          const float sig = sigmoid_f32(gg[e]);
          const float silu = gg[e] * sig;
          const float dsilu = fmaf(silu, 1.0f - sig, sig);
          const float dsx = ds * sxr;
          vg[nj][e] = dsx * dsilu * uu[e];
          vu[nj][e] = dsx * silu;
          vs[nj][e] = silu * uu[e] * sdr;
          mg = fmaxf(mg, fmaxf(fabsf(vg[nj][e]), fabsf(vu[nj][e])));
          ms = fmaxf(ms, fabsf(vs[nj][e]));
        }
      }
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        mg = fmaxf(mg, __shfl_xor_sync(0xffffffffu, mg, o));
        ms = fmaxf(ms, __shfl_xor_sync(0xffffffffu, ms, o));
      }
      if (lane == 0) {
        WMX[warp * 2] = mg;
        WMX[warp * 2 + 1] = ms;
      }
      __syncthreads();  // warp maxima visible; every warp is done with WDT and the g/u rows
      if (g + 1 < groups) load_wdt(g + 1);
      cp_async_commit();
      float pkg = 0.f, pks = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float4 w = *reinterpret_cast<const float4*>(WMX + i * 4);
        pkg = fmaxf(pkg, fmaxf(w.x, w.z));
        pks = fmaxf(pks, fmaxf(w.y, w.w));
      }
      const float tg = scale_from_peak(pkg), invg = inverse_from_peak(pkg);
      const float invs = inverse2_from_peak(pks);
      if (tid == 0) {
        p.tg[tl * groups + g] = tg;
        p.ts[(tl * 2) * groups + g] = 128.0f * scale2_from_peak(pks);
        p.ts[(tl * 2 + 1) * groups + g] = scale2_from_peak(pks);
      }
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        const int col = wn * 32 + nj * 8 + 2 * tq;
        const int a0 = quant_dither(vg[nj][0] * invg, rng, stochastic), a1 = quant_dither(vg[nj][1] * invg, rng, stochastic);
        const int a2 = quant_dither(vg[nj][2] * invg, rng, stochastic), a3 = quant_dither(vg[nj][3] * invg, rng, stochastic);
        const int b0 = quant_dither(vu[nj][0] * invg, rng, stochastic), b1 = quant_dither(vu[nj][1] * invg, rng, stochastic);
        const int b2 = quant_dither(vu[nj][2] * invg, rng, stochastic), b3 = quant_dither(vu[nj][3] * invg, rng, stochastic);
        const int c0 = quant_dither(vs[nj][0] * invs, rng, stochastic), c1 = quant_dither(vs[nj][1] * invs, rng, stochastic);
        const int c2 = quant_dither(vs[nj][2] * invs, rng, stochastic), c3 = quant_dither(vs[nj][3] * invs, rng, stochastic);
        *reinterpret_cast<uint16_t*>(at<T>(DGS, r0, col)) = pack_s8x2(a0, a1);
        *reinterpret_cast<uint16_t*>(at<T>(DGS, r1, col)) = pack_s8x2(a2, a3);
        *reinterpret_cast<uint16_t*>(at<T>(DGS, r0, 64 + col)) = pack_s8x2(b0, b1);
        *reinterpret_cast<uint16_t*>(at<T>(DGS, r1, 64 + col)) = pack_s8x2(b2, b3);
        int h0, h1, h2, h3, l0, l1, l2, l3;
        split_digits(c0, h0, l0);
        split_digits(c1, h1, l1);
        split_digits(c2, h2, l2);
        split_digits(c3, h3, l3);
        const int chunk = wn * 2 + (nj >> 1), sub = (nj & 1) * 8 + 2 * tq;  // 16-byte chunk and the byte inside it
        *reinterpret_cast<uint16_t*>(GUB + rot_chunk(r0, chunk, 128) + sub) = pack_s8x2(h0, h1);
        *reinterpret_cast<uint16_t*>(GUB + rot_chunk(r1, chunk, 128) + sub) = pack_s8x2(h2, h3);
        *reinterpret_cast<uint16_t*>(GUB + rot_chunk(r0, 4 + chunk, 128) + sub) = pack_s8x2(l0, l1);
        *reinterpret_cast<uint16_t*>(GUB + rot_chunk(r1, 4 + chunk, 128) + sub) = pack_s8x2(l2, l3);
      }
      __syncthreads();  // DGS and the S' staging are complete

      // Copies to global memory in the weight-gradient tile layout: one 16-byte vector per (panel, token slot).
#pragma unroll
      for (int i = tid; i < 8 * T; i += THREADS) {
        const int chunk = i >> 7, slot = i & 127;      // 4 panels of the high digit of S', then 4 of the low digit
        *reinterpret_cast<uint4*>(p.spq + ((size_t)(tl * 2 + (chunk >> 2)) * (p.F / 16) + g * 4 + (chunk & 3)) * PANEL16 + slot * 16) =
            *reinterpret_cast<const uint4*>(GUB + rot_chunk(slot_token(slot), chunk, 128));
      }
#pragma unroll
      for (int i = tid; i < 8 * T; i += THREADS) {
        const int panel = i >> 7, slot = i & 127;      // 8 panels of [dG | dU] per group
        *reinterpret_cast<uint4*>(p.dgq + ((size_t)tl * (F2 / 16) + g * 8 + panel) * PANEL16 + slot * 16) =
            *reinterpret_cast<const uint4*>(at<T>(DGS, slot_token(slot), panel * 16));
      }

      // ---- dxn partial = [dG | dU] @ Wgu: 16 tokens x 96 input channels per warp, K = 128 in 4 steps.
      int ka[12][4];
#pragma unroll
      for (int j = 0; j < 12; ++j) ka[j][0] = ka[j][1] = ka[j][2] = ka[j][3] = 0;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t a[4];
        ldm(a, at<T>(DGS, wm * 16 + (lane & 15), ks * 32 + (lane >> 4) * 16));
#pragma unroll
        for (int pr = 0; pr < 6; ++pr) {
          uint32_t b[4];
          ldm(b, at<C>(WGT, wn * 96 + pr * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 32 + ((lane >> 3) & 1) * 16));
          mma_s8(ka[pr * 2], a, b[0], b[1]);
          mma_s8(ka[pr * 2 + 1], a, b[2], b[3]);
        }
      }
#pragma unroll
      for (int j = 0; j < 12; ++j) {
        fa[j][0] = fmaf((float)ka[j][0], tg, fa[j][0]);
        fa[j][1] = fmaf((float)ka[j][1], tg, fa[j][1]);
        fa[j][2] = fmaf((float)ka[j][2], tg, fa[j][2]);
        fa[j][3] = fmaf((float)ka[j][3], tg, fa[j][3]);
      }
    }

    // ---- dxn = sums * weight row scale / token scale of xn, staged as BF16 and copied out coalesced.
    cp_async_wait<0>();
    __syncthreads();
    const float is0 = 1.0f / SXV[r0], is1 = 1.0f / SXV[r1];
#pragma unroll
    for (int nj = 0; nj < 12; ++nj) {
      const int c = wn * 96 + nj * 8 + 2 * tq;
      const float2 sw = *reinterpret_cast<const float2*>(SWT + c);
      *reinterpret_cast<__nv_bfloat162*>(DXS + rot_chunk(r0, wn * 12 + nj, 2 * C) + 4 * tq) =
          __floats2bfloat162_rn(fa[nj][0] * sw.x * is0, fa[nj][1] * sw.y * is0);
      *reinterpret_cast<__nv_bfloat162*>(DXS + rot_chunk(r1, wn * 12 + nj, 2 * C) + 4 * tq) =
          __floats2bfloat162_rn(fa[nj][2] * sw.x * is1, fa[nj][3] * sw.y * is1);
    }
    __syncthreads();
#pragma unroll
    for (int i = tid; i < T * 24; i += THREADS) {
      const int row = i / 24, chunk = i % 24;
      if (m0 + row < p.M)
        *reinterpret_cast<uint4*>(reinterpret_cast<char*>(p.dxn) + (size_t)(m0 + row) * (C * 2) + chunk * 16) =
            *reinterpret_cast<const uint4*>(DXS + rot_chunk(row, chunk, 2 * C));
    }
  }
}

// ------------------------------------------------------------------------------------------------
// Weight gradient:  out[a][b] += scale(tile, group(a)) * sum over tokens of P[m][a] * Q[m][b]
//
// The token axis is the contraction axis, so both operands are needed transposed. ldmatrix.trans plus
// one byte permute per register builds those fragments from tiles of [16-channel panel][token slot]
// (verified exact in scripts/sm120_constraints/transposed_operand_test.cu). The producing kernels
// write that layout to global memory, so a tile is loaded with one straight copy.
//
// One CTA owns a block of AB = 32 * WA channels of P and all 192 channels of Q, for a range of
// tiles; it writes float partial sums that a second kernel adds in a fixed order (deterministic).
// ------------------------------------------------------------------------------------------------
struct DwGemm {
  const int8_t* P;       // [chunk tiles][NP / 16 panels][128 slots][16]
  const int8_t* Q;       // [chunk tiles][12 panels][128 slots][16]
  const float* tscale;   // [chunk tiles][NP / GP]
  float* partial;        // [splits][NP][192]
  int NP;
  int GP;                // channels of P per scale group (multiple of 32)
  int n_tiles;
  int splits;
};

template <int WA>
__host__ __device__ constexpr int dw_stage_bytes() { return T * (32 * WA + C); }
template <int WA>
__host__ __device__ constexpr int dw_smem_bytes() { return 2 * dw_stage_bytes<WA>(); }

template <int WA>
__global__ void __launch_bounds__(WA * 128, 1) dw_kernel(DwGemm p) {
  constexpr int AB = 32 * WA;        // channels of P per CTA
  constexpr int NT = WA * 128;       // threads
  constexpr int PCH = AB / 16;       // 16-channel panels of P per CTA
  extern __shared__ __align__(128) char smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wa = warp >> 2, wb = warp & 3;  // WA warps along P, 4 along Q (48 channels each)
  const int gq = lane >> 2, tq = lane & 3;
  const int nblocks = p.NP / AB;
  const int block = blockIdx.x % nblocks, split = blockIdx.x / nblocks;
  const int a0 = block * AB;
  const int t_begin = (int)((long long)p.n_tiles * split / p.splits);
  const int t_end = (int)((long long)p.n_tiles * (split + 1) / p.splits);

  auto load_tile = [&](int stage, int tl) {
    char* st = smem + stage * dw_stage_bytes<WA>();
    const int8_t* ps = p.P + ((size_t)tl * (p.NP / 16) + a0 / 16) * PANEL16;
    const int8_t* qs = p.Q + (size_t)tl * (T * C);
#pragma unroll
    for (int i = tid; i < T * PCH; i += NT) cp_async16(st + i * 16, ps + i * 16);
#pragma unroll
    for (int i = tid; i < T * 12; i += NT) cp_async16(st + T * AB + i * 16, qs + i * 16);
  };

  float fa[2][6][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 6; ++j) fa[i][j][0] = fa[i][j][1] = fa[i][j][2] = fa[i][j][3] = 0.f;

  if (t_begin < t_end) {
    load_tile(0, t_begin);
    cp_async_commit();
  }
  const int scale_group = (a0 + wa * 32) / p.GP;
  const int ngroups = p.NP / p.GP;
  for (int tl = t_begin; tl < t_end; ++tl) {
    const int stage = (tl - t_begin) & 1;
    if (tl + 1 < t_end) load_tile(stage ^ 1, tl + 1);
    cp_async_commit();
    cp_async_wait<1>();
    __syncthreads();
    const char* st = smem + stage * dw_stage_bytes<WA>();
    int ka[2][6][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 6; ++j) ka[i][j][0] = ka[i][j][1] = ka[i][j][2] = ka[i][j][3] = 0;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int slot = (ks * 32 + lane) * 16;
      uint32_t a[2][4];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        uint32_t r[4];
        ldm_t(r, st + (wa * 2 + i) * PANEL16 + slot);
        a[i][0] = __byte_perm(r[0], r[1], 0x6420);
        a[i][1] = __byte_perm(r[0], r[1], 0x7531);
        a[i][2] = __byte_perm(r[2], r[3], 0x6420);
        a[i][3] = __byte_perm(r[2], r[3], 0x7531);
      }
#pragma unroll
      for (int cb = 0; cb < 3; ++cb) {
        uint32_t r[4];
        ldm_t(r, st + (PCH + wb * 3 + cb) * PANEL16 + slot);
        const uint32_t e0 = __byte_perm(r[0], r[1], 0x6420), e1 = __byte_perm(r[2], r[3], 0x6420);
        const uint32_t o0 = __byte_perm(r[0], r[1], 0x7531), o1 = __byte_perm(r[2], r[3], 0x7531);
        mma_s8(ka[0][cb * 2], a[0], e0, e1);
        mma_s8(ka[0][cb * 2 + 1], a[0], o0, o1);
        mma_s8(ka[1][cb * 2], a[1], e0, e1);
        mma_s8(ka[1][cb * 2 + 1], a[1], o0, o1);
      }
    }
    const float sc = p.tscale[tl * ngroups + scale_group];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 6; ++j) {
        fa[i][j][0] = fmaf((float)ka[i][j][0], sc, fa[i][j][0]);
        fa[i][j][1] = fmaf((float)ka[i][j][1], sc, fa[i][j][1]);
        fa[i][j][2] = fmaf((float)ka[i][j][2], sc, fa[i][j][2]);
        fa[i][j][3] = fmaf((float)ka[i][j][3], sc, fa[i][j][3]);
      }
    __syncthreads();  // everyone has read this stage before the load after next overwrites it
  }

  // MMA row gq is P channel 2*gq of its panel, row gq + 8 is channel 2*gq + 1. An even/odd tile column
  // c is Q channel 2*c (+1). Each thread therefore owns 4 consecutive Q channels for 2 P channels.
  float* out = p.partial + ((size_t)split * p.NP + a0) * C;
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int cb = 0; cb < 3; ++cb) {
      const int a_ch = wa * 32 + i * 16 + 2 * gq;
      const int b_ch = wb * 48 + cb * 16 + 4 * tq;
      *reinterpret_cast<float4*>(out + (size_t)a_ch * C + b_ch) =
          make_float4(fa[i][cb * 2][0], fa[i][cb * 2 + 1][0], fa[i][cb * 2][1], fa[i][cb * 2 + 1][1]);
      *reinterpret_cast<float4*>(out + (size_t)(a_ch + 1) * C + b_ch) =
          make_float4(fa[i][cb * 2][2], fa[i][cb * 2 + 1][2], fa[i][cb * 2][3], fa[i][cb * 2 + 1][3]);
    }
}

// out[i] (+)= sum over splits of partial[s][i], in split order.
__global__ void dw_reduce_kernel(const float* partial, float* out, int count, int splits, int accumulate) {
  const int i4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (i4 >= count) return;
  float4 acc = accumulate ? *reinterpret_cast<const float4*>(out + i4) : make_float4(0.f, 0.f, 0.f, 0.f);
  for (int s = 0; s < splits; ++s) {
    const float4 v = *reinterpret_cast<const float4*>(partial + (size_t)s * count + i4);
    acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
  }
  *reinterpret_cast<float4*>(out + i4) = acc;
}

// ------------------------------------------------------------------------------------------------
// Attention projections. The sublayer is  y = x + attention(xn Wqkv) Wout,  xn = RMSNorm(x) * gamma + beta.
//
//   qkv_fwd   xn per-token INT8 (saved: B operand of the Wqkv gradient);  qkv = xn Wqkv, 64 projected
//             channels at a time, written as BF16 token rows (one 128-byte line per token and block)
//   out_fwd   attended per-token INT8;  y = x + attended Wout
//   out_bwd   dy per-token INT8;  d attended = dy Wout^T;  attended * scale(dy) as two INT8 digits
//             with one scale per tile is the A operand of the Wout gradient
//   qkv_bwd   dqkv * scale(xn) INT8 with one scale per (tile, block): A operand of the Wqkv gradient
//             and of  dxn = dqkv Wqkv^T
// Cotangents are rounded stochastically, forward operands to nearest.
// ------------------------------------------------------------------------------------------------
constexpr int QKV = 3 * C;            // projected channels: Q, K, V
constexpr int QBLK = 64;              // projected channels per weight block
constexpr int QBLOCKS = QKV / QBLK;

struct QkvFwd {
  const __nv_bfloat16* x;  // [M][192]
  const float* gamma;      // [192]
  const float* beta;       // [192]
  const int8_t* w;         // [9 blocks][6 panels][64 rows][32]: one row per projected channel
  const float* sw;         // [576] row scales
  __nv_bfloat16* qkv;      // [M][576]
  int8_t* xnq;             // [tiles][12 panels][128 slots][16]
  float* sx;               // [M]
  float* rstd;             // [M]
  int M;
  float eps;
};

constexpr int QF_XN = 0;                        // [128][192] int8 panels
constexpr int QF_W = QF_XN + T * C;             // 2 stages of [64][192] int8 panels
constexpr int QF_STG = QF_W + 2 * QBLK * C;     // [128][128 B] BF16 staging of one block (rotated chunks)
constexpr int QF_SXV = QF_STG + T * 128;        // [128] f32
constexpr int QF_SW = QF_SXV + T * 4;           // [576] f32
constexpr int QF_GAM = QF_SW + QKV * 4;         // [192] f32
constexpr int QF_BET = QF_GAM + C * 4;          // [192] f32
constexpr int QKV_FWD_SMEM = QF_BET + C * 4;

__global__ void __launch_bounds__(THREADS, 1) qkv_fwd_kernel(QkvFwd p) {
  extern __shared__ __align__(128) char smem[];
  int8_t* XN = reinterpret_cast<int8_t*>(smem + QF_XN);
  int8_t* W = reinterpret_cast<int8_t*>(smem + QF_W);
  char* STG = smem + QF_STG;
  float* SXV = reinterpret_cast<float*>(smem + QF_SXV);
  float* SW = reinterpret_cast<float*>(smem + QF_SW);
  float* GAM = reinterpret_cast<float*>(smem + QF_GAM);
  float* BET = reinterpret_cast<float*>(smem + QF_BET);

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp >> 1, wn = warp & 1;  // 8 row warps (16 tokens) x 2 column warps (32 channels)
  const int gq = lane >> 2, tq = lane & 3;
  const int r0 = wm * 16 + gq, r1 = r0 + 8;
  const int n_tiles = (p.M + T - 1) / T;

  if (tid < C) {
    GAM[tid] = p.gamma[tid];
    BET[tid] = p.beta[tid];
  }
  for (int i = tid; i < QKV; i += THREADS) SW[i] = p.sw[i];

  auto load_w = [&](int stage, int b) {
#pragma unroll
    for (int i = tid; i < QBLK * C / 16; i += THREADS)
      cp_async16(W + stage * (QBLK * C) + i * 16, p.w + (size_t)b * (QBLK * C) + i * 16);
  };

  for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
    const int m0 = tile * T;
    __syncthreads();  // tables written; the previous tile has copied its last block out
    load_w(0, 0);
    cp_async_commit();
    norm_quantize_tile(p.x, p.M, m0, p.eps, GAM, BET, XN, SXV, p.xnq + (size_t)tile * (T * C), p.sx, p.rstd);

    for (int b = 0; b < QBLOCKS; ++b) {
      const int stage = b & 1;
      if (b + 1 < QBLOCKS) load_w(stage ^ 1, b + 1);  // the other stage was read by block b - 1, which is finished
      cp_async_commit();
      cp_async_wait<1>();  // block b
      __syncthreads();     // ... from every thread; xn is complete; the previous block has left the staging tile
      int8_t* Wb = W + stage * (QBLK * C);
      int qa[4][4];
#pragma unroll
      for (int j = 0; j < 4; ++j) qa[j][0] = qa[j][1] = qa[j][2] = qa[j][3] = 0;
#pragma unroll
      for (int ks = 0; ks < 6; ++ks) {
        uint32_t a[4];
        ldm(a, at<T>(XN, wm * 16 + (lane & 15), ks * 32 + (lane >> 4) * 16));
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          uint32_t bb[4];
          ldm(bb, at<QBLK>(Wb, wn * 32 + half * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 32 + ((lane >> 3) & 1) * 16));
          mma_s8(qa[half * 2], a, bb[0], bb[1]);
          mma_s8(qa[half * 2 + 1], a, bb[2], bb[3]);
        }
      }
      const float sx0 = SXV[r0], sx1 = SXV[r1];
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        const int col = wn * 32 + nj * 8 + 2 * tq;
        const float2 sw = *reinterpret_cast<const float2*>(SW + b * QBLK + col);
        *reinterpret_cast<__nv_bfloat162*>(STG + rot_chunk(r0, wn * 4 + nj, 128) + 4 * tq) =
            __floats2bfloat162_rn((float)qa[nj][0] * (sx0 * sw.x), (float)qa[nj][1] * (sx0 * sw.y));
        *reinterpret_cast<__nv_bfloat162*>(STG + rot_chunk(r1, wn * 4 + nj, 128) + 4 * tq) =
            __floats2bfloat162_rn((float)qa[nj][2] * (sx1 * sw.x), (float)qa[nj][3] * (sx1 * sw.y));
      }
      __syncthreads();  // the block is staged; every warp is done with this stage of the weights
#pragma unroll
      for (int i = tid; i < T * 8; i += THREADS) {
        const int row = i >> 3, chunk = i & 7;
        if (m0 + row < p.M)
          *reinterpret_cast<uint4*>(reinterpret_cast<char*>(p.qkv) + (size_t)(m0 + row) * (QKV * 2) + b * 128 + chunk * 16) =
              *reinterpret_cast<const uint4*>(STG + rot_chunk(row, chunk, 128));
      }
    }
  }
}

struct OutFwd {
  const __nv_bfloat16* att;  // [M][192] attended values
  const __nv_bfloat16* x;    // [M][192] residual stream
  const int8_t* w;           // [6 panels][192 rows][32]: one row per output channel
  const float* sw;           // [192] row scales
  __nv_bfloat16* y;          // [M][192]
  int M;
};

// ATQ | W are adjacent: together they hold the BF16 residual tile at the end.
constexpr int OF_ATQ = 0;                 // [128][192] int8 panels
constexpr int OF_W = OF_ATQ + T * C;      // [192][192] int8 panels
constexpr int OF_SA = OF_W + C * C;       // [128] f32
constexpr int OF_SW = OF_SA + T * 4;      // [192] f32
constexpr int OUT_FWD_SMEM = OF_SW + C * 4;
static_assert(OF_SA >= T * 2 * C, "the residual tile must fit in ATQ | W");

__global__ void __launch_bounds__(THREADS, 1) out_fwd_kernel(OutFwd p) {
  extern __shared__ __align__(128) char smem[];
  int8_t* ATQ = reinterpret_cast<int8_t*>(smem + OF_ATQ);
  int8_t* W = reinterpret_cast<int8_t*>(smem + OF_W);
  float* SA = reinterpret_cast<float*>(smem + OF_SA);
  float* SW = reinterpret_cast<float*>(smem + OF_SW);
  char* XRES = smem + OF_ATQ;  // [128][384 B] bf16 residual (rotated chunks), overlays ATQ | W

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp >> 1, wn = warp & 1;  // 8 row warps (16 tokens) x 2 column warps (96 channels)
  const int gq = lane >> 2, tq = lane & 3;
  const int r0 = wm * 16 + gq, r1 = r0 + 8;
  const int n_tiles = (p.M + T - 1) / T;
  uint32_t unused = 0;

  if (tid < C) SW[tid] = p.sw[tid];

  for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
    const int m0 = tile * T;
    __syncthreads();  // SW written; the previous tile has copied its output out of ATQ | W
#pragma unroll
    for (int i = tid; i < C * C / 16; i += THREADS) cp_async16(W + i * 16, p.w + i * 16);
    cp_async_commit();
    quantize_tile<false>(p.att, p.M, m0, ATQ, SA, nullptr, unused, false);
    cp_async_wait<0>();
    __syncthreads();

    int ka[12][4];
#pragma unroll
    for (int j = 0; j < 12; ++j) ka[j][0] = ka[j][1] = ka[j][2] = ka[j][3] = 0;
#pragma unroll
    for (int ks = 0; ks < 6; ++ks) {
      uint32_t a[4];
      ldm(a, at<T>(ATQ, wm * 16 + (lane & 15), ks * 32 + (lane >> 4) * 16));
#pragma unroll
      for (int pr = 0; pr < 6; ++pr) {
        uint32_t bb[4];
        ldm(bb, at<C>(W, wn * 96 + pr * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 32 + ((lane >> 3) & 1) * 16));
        mma_s8(ka[pr * 2], a, bb[0], bb[1]);
        mma_s8(ka[pr * 2 + 1], a, bb[2], bb[3]);
      }
    }
    const float s0 = SA[r0], s1 = SA[r1];
    __syncthreads();  // every warp is done with ATQ and W: bring in the BF16 residual
#pragma unroll
    for (int i = tid; i < T * 24; i += THREADS) {
      const int row = i / 24, chunk = i % 24;
      const int m = m0 + row;
      cp_async16(XRES + rot_chunk(row, chunk, 2 * C),
                 reinterpret_cast<const char*>(p.x) + (size_t)(m < p.M ? m : 0) * (C * 2) + chunk * 16, m < p.M);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();
#pragma unroll
    for (int nj = 0; nj < 12; ++nj) {
      const int c = wn * 96 + nj * 8 + 2 * tq;
      const float2 sw = *reinterpret_cast<const float2*>(SW + c);
      __nv_bfloat162* x0 = reinterpret_cast<__nv_bfloat162*>(XRES + rot_chunk(r0, wn * 12 + nj, 2 * C) + 4 * tq);
      __nv_bfloat162* x1 = reinterpret_cast<__nv_bfloat162*>(XRES + rot_chunk(r1, wn * 12 + nj, 2 * C) + 4 * tq);
      const float2 xin0 = __bfloat1622float2(*x0), xin1 = __bfloat1622float2(*x1);
      *x0 = __floats2bfloat162_rn(fmaf((float)ka[nj][0], s0 * sw.x, xin0.x), fmaf((float)ka[nj][1], s0 * sw.y, xin0.y));
      *x1 = __floats2bfloat162_rn(fmaf((float)ka[nj][2], s1 * sw.x, xin1.x), fmaf((float)ka[nj][3], s1 * sw.y, xin1.y));
    }
    __syncthreads();
#pragma unroll
    for (int i = tid; i < T * 24; i += THREADS) {
      const int row = i / 24, chunk = i % 24;
      if (m0 + row < p.M)
        *reinterpret_cast<uint4*>(reinterpret_cast<char*>(p.y) + (size_t)(m0 + row) * (C * 2) + chunk * 16) =
            *reinterpret_cast<const uint4*>(XRES + rot_chunk(row, chunk, 2 * C));
    }
  }
}

struct OutBwd {
  const __nv_bfloat16* dy;   // [M][192] cotangent of the sublayer output
  const __nv_bfloat16* att;  // [M][192] attended values of the forward pass
  const int8_t* wt;          // [6 panels][192 rows][32]: one row per attended channel
  const float* swt;          // [192] row scales
  __nv_bfloat16* datt;       // [M][192]
  int8_t* dyq;               // [chunk tiles][12 panels][128 slots][16]: B operand of the Wout gradient
  int8_t* atq;               // [chunk tiles][2 digits][12 panels][128 slots][16]: attended * scale(dy), A operand
  float* ts;                 // [chunk tiles][2 digits]
  int M;
  int tile0;
  int n_tiles;
  const uint32_t* seed;
  int stochastic;
};

// DYQ | WT are adjacent: together they hold the BF16 output tile at the end.
constexpr int OB_DYQ = 0;                 // [128][192] int8 panels
constexpr int OB_WT = OB_DYQ + T * C;     // [192][192] int8 panels
constexpr int OB_SDY = OB_WT + C * C;     // [128] f32
constexpr int OB_SWT = OB_SDY + T * 4;    // [192] f32
constexpr int OB_WMX = OB_SWT + C * 4;    // [16] f32 per-warp maxima
constexpr int OUT_BWD_SMEM = OB_WMX + 16 * 4;
static_assert(OB_SDY >= T * 2 * C, "the output tile must fit in DYQ | WT");

__global__ void __launch_bounds__(THREADS, 1) out_bwd_kernel(OutBwd p) {
  extern __shared__ __align__(128) char smem[];
  int8_t* DYQ = reinterpret_cast<int8_t*>(smem + OB_DYQ);
  int8_t* WT = reinterpret_cast<int8_t*>(smem + OB_WT);
  float* SDY = reinterpret_cast<float*>(smem + OB_SDY);
  float* SWT = reinterpret_cast<float*>(smem + OB_SWT);
  float* WMX = reinterpret_cast<float*>(smem + OB_WMX);
  char* DAS = smem + OB_DYQ;  // [128][384 B] bf16 d attended (rotated chunks), overlays DYQ | WT

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp >> 1, wn = warp & 1;
  const int gq = lane >> 2, tq = lane & 3;
  const int r0 = wm * 16 + gq, r1 = r0 + 8;
  const bool stochastic = p.stochastic != 0;

  if (tid < C) SWT[tid] = p.swt[tid];

  for (int tl = blockIdx.x; tl < p.n_tiles; tl += gridDim.x) {
    const int tile = p.tile0 + tl;
    const int m0 = tile * T;
    uint32_t rng = rng_seed(*p.seed, (uint32_t)tile, (uint32_t)tid);
    __syncthreads();  // SWT written; the previous tile has copied its output out of DYQ | WT
#pragma unroll
    for (int i = tid; i < C * C / 16; i += THREADS) cp_async16(WT + i * 16, p.wt + i * 16);
    cp_async_commit();
    const float sdy = quantize_tile<true>(p.dy, p.M, m0, DYQ, SDY, p.dyq + (size_t)tl * (T * C), rng, stochastic);

    // ---- attended * scale(dy) with one scale for the tile: 4 threads per token, 48 channels each.
    {
      const int row = tid >> 2, part = tid & 3;
      const int m = m0 + row;
      const bool ok = m < p.M;
      const float sc = ok ? sdy : 0.f;
      float v[48];
      float mx = 0.f;
      const uint4* src = reinterpret_cast<const uint4*>(p.att + (size_t)(ok ? m : 0) * C + part * 48);
#pragma unroll
      for (int i = 0; i < 6; ++i) {
        const uint4 u = src[i];
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[j]));
          v[i * 8 + j * 2] = f.x * sc;
          v[i * 8 + j * 2 + 1] = f.y * sc;
          mx = fmaxf(mx, fmaxf(fabsf(v[i * 8 + j * 2]), fabsf(v[i * 8 + j * 2 + 1])));
        }
      }
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
      if (lane == 0) WMX[warp] = mx;
      __syncthreads();
      float pk = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 w = *reinterpret_cast<const float4*>(WMX + i * 4);
        pk = fmaxf(pk, fmaxf(fmaxf(w.x, w.y), fmaxf(w.z, w.w)));
      }
      const float inv = inverse2_from_peak(pk);
      if (tid == 0) {
        p.ts[tl * 2] = 128.0f * scale2_from_peak(pk);
        p.ts[tl * 2 + 1] = scale2_from_peak(pk);
      }
      int8_t* a_tile = p.atq + (size_t)tl * (2 * T * C);
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        uint32_t wh[4], wl[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int b = i * 16 + j * 4;
          int h[4], l[4];
#pragma unroll
          for (int e = 0; e < 4; ++e) split_digits(quant_dither(v[b + e] * inv, rng, stochastic), h[e], l[e]);
          wh[j] = pack_s8x4(h[0], h[1], h[2], h[3]);
          wl[j] = pack_s8x4(l[0], l[1], l[2], l[3]);
        }
        *reinterpret_cast<uint4*>(a_tile + (part * 3 + i) * PANEL16 + token_slot(row) * 16) = make_uint4(wh[0], wh[1], wh[2], wh[3]);
        *reinterpret_cast<uint4*>(a_tile + (12 + part * 3 + i) * PANEL16 + token_slot(row) * 16) = make_uint4(wl[0], wl[1], wl[2], wl[3]);
      }
    }
    cp_async_wait<0>();
    __syncthreads();  // the weights are here; DYQ is complete

    // ---- d attended = dy @ Wout^T: 16 tokens x 96 attended channels per warp, K = 192.
    int ka[12][4];
#pragma unroll
    for (int j = 0; j < 12; ++j) ka[j][0] = ka[j][1] = ka[j][2] = ka[j][3] = 0;
#pragma unroll
    for (int ks = 0; ks < 6; ++ks) {
      uint32_t a[4];
      ldm(a, at<T>(DYQ, wm * 16 + (lane & 15), ks * 32 + (lane >> 4) * 16));
#pragma unroll
      for (int pr = 0; pr < 6; ++pr) {
        uint32_t bb[4];
        ldm(bb, at<C>(WT, wn * 96 + pr * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 32 + ((lane >> 3) & 1) * 16));
        mma_s8(ka[pr * 2], a, bb[0], bb[1]);
        mma_s8(ka[pr * 2 + 1], a, bb[2], bb[3]);
      }
    }
    const float s0 = SDY[r0], s1 = SDY[r1];
    __syncthreads();  // every warp is done with DYQ and WT
#pragma unroll
    for (int nj = 0; nj < 12; ++nj) {
      const int c = wn * 96 + nj * 8 + 2 * tq;
      const float2 sw = *reinterpret_cast<const float2*>(SWT + c);
      *reinterpret_cast<__nv_bfloat162*>(DAS + rot_chunk(r0, wn * 12 + nj, 2 * C) + 4 * tq) =
          __floats2bfloat162_rn((float)ka[nj][0] * (s0 * sw.x), (float)ka[nj][1] * (s0 * sw.y));
      *reinterpret_cast<__nv_bfloat162*>(DAS + rot_chunk(r1, wn * 12 + nj, 2 * C) + 4 * tq) =
          __floats2bfloat162_rn((float)ka[nj][2] * (s1 * sw.x), (float)ka[nj][3] * (s1 * sw.y));
    }
    __syncthreads();
#pragma unroll
    for (int i = tid; i < T * 24; i += THREADS) {
      const int row = i / 24, chunk = i % 24;
      if (m0 + row < p.M)
        *reinterpret_cast<uint4*>(reinterpret_cast<char*>(p.datt) + (size_t)(m0 + row) * (C * 2) + chunk * 16) =
            *reinterpret_cast<const uint4*>(DAS + rot_chunk(row, chunk, 2 * C));
    }
  }
}

struct QkvBwd {
  const __nv_bfloat16* dqkv;  // [M][576]
  const float* sx;            // [M] token scales of the saved xn
  const int8_t* wt;           // [9 blocks][2 panels][192 rows][32]: one row per input channel, the block's 64 columns
  const float* swt;           // [192] row scales
  __nv_bfloat16* dxn;         // [M][192]
  int8_t* dqq;                // [chunk tiles][36 panels][128 slots][16]: dqkv * scale(xn), A operand of the Wqkv gradient
  float* tq;                  // [chunk tiles][9]
  int M;
  int tile0;
  int n_tiles;
  const uint32_t* seed;
  int stochastic;
};

constexpr int QB_DQB = 0;                       // [128][128 B] BF16 block of dqkv (rotated chunks)
constexpr int QB_DQS = QB_DQB + T * 128;        // [128][64] int8 panels
constexpr int QB_WT = QB_DQS + T * QBLK;        // 2 stages of [192][64] int8 panels
constexpr int QB_DXS = QB_WT + 2 * C * QBLK;    // [128][384 B] BF16 dxn staging (rotated chunks)
constexpr int QB_SXV = QB_DXS + T * 2 * C;      // [128] f32
constexpr int QB_SWT = QB_SXV + T * 4;          // [192] f32
constexpr int QB_WMX = QB_SWT + C * 4;          // [16] f32 per-warp maxima
constexpr int QKV_BWD_SMEM = QB_WMX + 16 * 4;
static_assert(QKV_BWD_SMEM <= 101376, "shared memory of one CTA");

__global__ void __launch_bounds__(THREADS, 1) qkv_bwd_kernel(QkvBwd p) {
  extern __shared__ __align__(128) char smem[];
  char* DQB = smem + QB_DQB;
  int8_t* DQS = reinterpret_cast<int8_t*>(smem + QB_DQS);
  int8_t* WT = reinterpret_cast<int8_t*>(smem + QB_WT);
  char* DXS = smem + QB_DXS;
  float* SXV = reinterpret_cast<float*>(smem + QB_SXV);
  float* SWT = reinterpret_cast<float*>(smem + QB_SWT);
  float* WMX = reinterpret_cast<float*>(smem + QB_WMX);

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp >> 1, wn = warp & 1;
  const int gq = lane >> 2, tq = lane & 3;
  const int r0 = wm * 16 + gq, r1 = r0 + 8;
  const bool stochastic = p.stochastic != 0;

  if (tid < C) SWT[tid] = p.swt[tid];

  auto load_wt = [&](int stage, int b) {
#pragma unroll
    for (int i = tid; i < C * QBLK / 16; i += THREADS)
      cp_async16(WT + stage * (C * QBLK) + i * 16, p.wt + (size_t)b * (C * QBLK) + i * 16);
  };

  for (int tl = blockIdx.x; tl < p.n_tiles; tl += gridDim.x) {
    const int tile = p.tile0 + tl;
    const int m0 = tile * T;
    uint32_t rng = rng_seed(*p.seed, (uint32_t)tile, (uint32_t)tid);

    auto load_dq = [&](int b) {
#pragma unroll
      for (int i = tid; i < T * 8; i += THREADS) {
        const int row = i >> 3, chunk = i & 7;
        const int m = m0 + row;
        cp_async16(DQB + rot_chunk(row, chunk, 128),
                   reinterpret_cast<const char*>(p.dqkv) + (size_t)(m < p.M ? m : 0) * (QKV * 2) + b * 128 + chunk * 16, m < p.M);
      }
    };

    __syncthreads();  // SWT written; the previous tile has copied its dxn out and is done with every buffer
    load_wt(0, 0);
    load_dq(0);
    cp_async_commit();
    if (tid < T) SXV[tid] = m0 + tid < p.M ? p.sx[m0 + tid] : 1.0f;

    float fa[12][4];  // dxn sums of this thread: 12 tiles of 8 input channels
#pragma unroll
    for (int j = 0; j < 12; ++j) fa[j][0] = fa[j][1] = fa[j][2] = fa[j][3] = 0.f;

    for (int b = 0; b < QBLOCKS; ++b) {
      const int stage = b & 1;
      cp_async_wait<0>();  // block b of dqkv and of the weights
      __syncthreads();     // ... from every thread; the previous block's product is finished everywhere
      if (b + 1 < QBLOCKS) load_wt(stage ^ 1, b + 1);
      cp_async_commit();

      // ---- dqkv * scale(xn) for this thread's 2 tokens x 8 channels, and the tile maximum.
      const float sx0 = SXV[r0], sx1 = SXV[r1];
      float v[4][4];
      float mx = 0.f;
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(DQB + rot_chunk(r0, wn * 4 + nj, 128) + 4 * tq));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(DQB + rot_chunk(r1, wn * 4 + nj, 128) + 4 * tq));
        v[nj][0] = f0.x * sx0;
        v[nj][1] = f0.y * sx0;
        v[nj][2] = f1.x * sx1;
        v[nj][3] = f1.y * sx1;
        mx = fmaxf(fmaxf(mx, fmaxf(fabsf(v[nj][0]), fabsf(v[nj][1]))), fmaxf(fabsf(v[nj][2]), fabsf(v[nj][3])));
      }
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
      if (lane == 0) WMX[warp] = mx;
      __syncthreads();  // warp maxima visible; every warp has read its part of the dqkv block
      if (b + 1 < QBLOCKS) load_dq(b + 1);
      cp_async_commit();
      float pk = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 w = *reinterpret_cast<const float4*>(WMX + i * 4);
        pk = fmaxf(pk, fmaxf(fmaxf(w.x, w.y), fmaxf(w.z, w.w)));
      }
      const float ts = scale_from_peak(pk), inv = inverse_from_peak(pk);
      if (tid == 0) p.tq[tl * QBLOCKS + b] = ts;
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        const int col = wn * 32 + nj * 8 + 2 * tq;
        const int a0 = quant_dither(v[nj][0] * inv, rng, stochastic), a1 = quant_dither(v[nj][1] * inv, rng, stochastic);
        const int a2 = quant_dither(v[nj][2] * inv, rng, stochastic), a3 = quant_dither(v[nj][3] * inv, rng, stochastic);
        *reinterpret_cast<uint16_t*>(at<T>(DQS, r0, col)) = pack_s8x2(a0, a1);
        *reinterpret_cast<uint16_t*>(at<T>(DQS, r1, col)) = pack_s8x2(a2, a3);
      }
      __syncthreads();  // the INT8 block is complete
      {  // copy to global memory in the weight-gradient tile layout: 4 panels x 128 slots, one vector per thread
        const int panel = tid >> 7, slot = tid & 127;
        *reinterpret_cast<uint4*>(p.dqq + ((size_t)tl * (QKV / 16) + b * 4 + panel) * PANEL16 + slot * 16) =
            *reinterpret_cast<const uint4*>(at<T>(DQS, slot_token(slot), panel * 16));
      }

      // ---- dxn partial = dqkv block @ Wqkv^T: 16 tokens x 96 input channels per warp, K = 64 in 2 steps.
      int8_t* Wb = WT + stage * (C * QBLK);
      int ka[12][4];
#pragma unroll
      for (int j = 0; j < 12; ++j) ka[j][0] = ka[j][1] = ka[j][2] = ka[j][3] = 0;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t a[4];
        ldm(a, at<T>(DQS, wm * 16 + (lane & 15), ks * 32 + (lane >> 4) * 16));
#pragma unroll
        for (int pr = 0; pr < 6; ++pr) {
          uint32_t bb[4];
          ldm(bb, at<C>(Wb, wn * 96 + pr * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 32 + ((lane >> 3) & 1) * 16));
          mma_s8(ka[pr * 2], a, bb[0], bb[1]);
          mma_s8(ka[pr * 2 + 1], a, bb[2], bb[3]);
        }
      }
#pragma unroll
      for (int j = 0; j < 12; ++j) {
        fa[j][0] = fmaf((float)ka[j][0], ts, fa[j][0]);
        fa[j][1] = fmaf((float)ka[j][1], ts, fa[j][1]);
        fa[j][2] = fmaf((float)ka[j][2], ts, fa[j][2]);
        fa[j][3] = fmaf((float)ka[j][3], ts, fa[j][3]);
      }
    }

    // ---- dxn = sums * weight row scale / token scale of xn, staged as BF16 and copied out coalesced.
    const float is0 = 1.0f / SXV[r0], is1 = 1.0f / SXV[r1];
#pragma unroll
    for (int nj = 0; nj < 12; ++nj) {
      const int c = wn * 96 + nj * 8 + 2 * tq;
      const float2 sw = *reinterpret_cast<const float2*>(SWT + c);
      *reinterpret_cast<__nv_bfloat162*>(DXS + rot_chunk(r0, wn * 12 + nj, 2 * C) + 4 * tq) =
          __floats2bfloat162_rn(fa[nj][0] * sw.x * is0, fa[nj][1] * sw.y * is0);
      *reinterpret_cast<__nv_bfloat162*>(DXS + rot_chunk(r1, wn * 12 + nj, 2 * C) + 4 * tq) =
          __floats2bfloat162_rn(fa[nj][2] * sw.x * is1, fa[nj][3] * sw.y * is1);
    }
    __syncthreads();
#pragma unroll
    for (int i = tid; i < T * 24; i += THREADS) {
      const int row = i / 24, chunk = i % 24;
      if (m0 + row < p.M)
        *reinterpret_cast<uint4*>(reinterpret_cast<char*>(p.dxn) + (size_t)(m0 + row) * (C * 2) + chunk * 16) =
            *reinterpret_cast<const uint4*>(DXS + rot_chunk(row, chunk, 2 * C));
    }
  }
}

// ------------------------------------------------------------------------------------------------
// Attention core: Q/K RMSNorm with affine, learned 2D rotary embedding, softmax attention, for boards
// of S <= 96 positions with 6 heads of 32.
//
//   qkv   BF16 [B][S][3][6][32]  (one token row is 1152 bytes: Q of the 6 heads, then K, then V)
//   trig  FP32 [S][6][16][2]     (cos, sin) of the rotary angle of each (position, head, pair)
//   out   BF16 [B][S][6][32]
//
// One CTA per SM walks over boards and keeps a board's rotated Q, K and its V in shared memory for
// all six heads. Precision follows what each product needs:
//   scores  = Q K^T     signed INT8 with one scale per (token, head) vector. Q and K are bounded
//                       after their RMSNorm, and logit noise is what softmax amplifies: E4M3
//                       queries and keys cost 3-4% of output error on the real checkpoint.
//   P V, and every product with probabilities or cotangents     E4M3 x E4M3 -> FP32. A floating
//                       format keeps small probabilities, and a per-row scale folds into it free.
// Rows S..95 of every tile are zero and padded keys are masked in the softmax.
// ------------------------------------------------------------------------------------------------
constexpr int AT_THREADS = 192;         // 6 warps: one 16-row query tile each
constexpr int AT_ROWS = 96;             // board positions padded to a multiple of 32
constexpr int AT_H = 6, AT_D = 32;
constexpr int AT_TILE = AT_ROWS * AT_D + 32;   // one [96][32] tile; the extra 32 bytes rotate the banks of successive tiles
constexpr int AT_TOKEN = 3 * AT_H * AT_D * 2;  // 1152 bytes of BF16 per token

__device__ __forceinline__ void mma_e4m3(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint64_t pack_e4m3x8(const float* v) {
  const uint32_t lo = (uint32_t)pack_e4m3x2(v[0], v[1]) | ((uint32_t)pack_e4m3x2(v[2], v[3]) << 16);
  const uint32_t hi = (uint32_t)pack_e4m3x2(v[4], v[5]) | ((uint32_t)pack_e4m3x2(v[6], v[7]) << 16);
  return (uint64_t)lo | ((uint64_t)hi << 32);
}
__device__ __forceinline__ void unpack_e4m3x8(uint64_t w, float* v) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 f = unpack_e4m3x2((uint16_t)(w >> (16 * j)));
    v[2 * j] = f.x;
    v[2 * j + 1] = f.y;
  }
}
__device__ __forceinline__ void unpack_bf16x8(const uint4& u, float* v) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[j]));
    v[2 * j] = f.x;
    v[2 * j + 1] = f.y;
  }
}
__device__ __forceinline__ uint32_t bf16x2_bits(float a, float b) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint4 pack_bf16x8(const float* v) {
  return make_uint4(bf16x2_bits(v[0], v[1]), bf16x2_bits(v[2], v[3]), bf16x2_bits(v[4], v[5]), bf16x2_bits(v[6], v[7]));
}

// Shared-memory map of the attention kernels.
constexpr int AT_QT = 0;                              // [6 heads] tiles of rotated Q (INT8)
constexpr int AT_KT = AT_QT + AT_H * AT_TILE;         // [6 heads] tiles of rotated K (INT8)
constexpr int AT_VT = AT_KT + AT_H * AT_TILE;         // [6 heads] tiles of V (E4M3)
constexpr int AT_PT = AT_VT + AT_H * AT_TILE;         // [96][96] probabilities of the current head, 3 panels (E4M3)
constexpr int AT_AFF = AT_PT + AT_ROWS * AT_ROWS;     // [4][32] f32
constexpr int AT_SQ = AT_AFF + 4 * AT_D * 4;          // [6][96] f32 scales of the Q vectors
constexpr int AT_SK = AT_SQ + AT_H * AT_ROWS * 4;     // [6][96] f32 scales of the K vectors
constexpr int AT_COMMON = AT_SK + AT_H * AT_ROWS * 4;
constexpr int AT_FWD_OUT = AT_COMMON;                 // forward: [S][384 B] BF16 output staging (rotated chunks)
constexpr int ATTN_FWD_SMEM = AT_FWD_OUT + 81 * 384;
constexpr int AT_DST = AT_COMMON;                     // backward: [96][96] INT8 score cotangents, 3 panels
constexpr int AT_DOT = AT_DST + AT_ROWS * AT_ROWS;    // backward: [6 heads] tiles of the output cotangent (E4M3)
constexpr int AT_SDO = AT_DOT + AT_H * AT_TILE;       // [6][96] f32 scales of the output cotangent vectors
constexpr int AT_GSC = AT_SDO + AT_H * AT_ROWS * 4;   // [3][6][6] f32 per-warp scales of the staged dQ, dK, dV
constexpr int AT_WMX = AT_GSC + 3 * AT_H * 6 * 4;     // [8] f32 per-warp maxima
constexpr int AT_SMX = AT_WMX + 8 * 4;                // [8] f32 per-head maximum of the output cotangent scales
constexpr int ATTN_BWD_SMEM = AT_SMX + 8 * 4;
static_assert(ATTN_FWD_SMEM <= 101376 && ATTN_BWD_SMEM <= 101376, "shared memory of one CTA");

// Q/K RMSNorm + affine + rotary embedding of one board, 4 lanes per (token, head) vector of 32.
// Thread t handles lane (t % 48) of tokens (t / 48) + 4k: lanes 0..23 are Q, 24..47 K. With STORE the
// rotated vector is quantized to INT8 into the Q/K tiles. `sink` sees, for this lane's 8 dimensions:
// the normalized values, z = normalized * scale + bias, the partner half of z, (cos, sin) pairs, and
// the inverse RMS. Every lane of a warp runs it in lockstep (it may shuffle), `ok` marks real tokens.
template <bool STORE, class Sink>
__device__ __forceinline__ void attn_qk_rows(const __nv_bfloat16* qkv_board, const float* trig, char* smem, int S,
                                             float eps, Sink&& sink) {
  const float* AFF = reinterpret_cast<const float*>(smem + AT_AFF);
  const int tid = threadIdx.x;
  const int lane_id = tid % 48, slot = tid / 48;
  const int proj = lane_id / 24, h = (lane_id % 24) >> 2, c = lane_id & 3;
  const bool first = c < 2;  // this lane holds the first half of the vector; its partner two lanes away the second
  for (int it = 0; it * 4 < S; ++it) {
    const int s_raw = slot + it * 4;
    const bool ok = s_raw < S;
    const int s = ok ? s_raw : 0;
    float v[8], z[8], zp[8], cs[16];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(reinterpret_cast<const char*>(qkv_board) + (size_t)s * AT_TOKEN + lane_id * 16), v);
    float sumsq = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) sumsq = fmaf(v[j], v[j], sumsq);
    sumsq += __shfl_xor_sync(0xffffffffu, sumsq, 1);
    sumsq += __shfl_xor_sync(0xffffffffu, sumsq, 2);
    const float rstd = rsqrtf(sumsq * (1.0f / AT_D) + eps);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float4 ga = *reinterpret_cast<const float4*>(AFF + (2 * proj) * AT_D + c * 8 + j * 4);
      const float4 be = *reinterpret_cast<const float4*>(AFF + (2 * proj + 1) * AT_D + c * 8 + j * 4);
      v[j * 4 + 0] *= rstd; v[j * 4 + 1] *= rstd; v[j * 4 + 2] *= rstd; v[j * 4 + 3] *= rstd;
      z[j * 4 + 0] = fmaf(v[j * 4 + 0], ga.x, be.x);
      z[j * 4 + 1] = fmaf(v[j * 4 + 1], ga.y, be.y);
      z[j * 4 + 2] = fmaf(v[j * 4 + 2], ga.z, be.z);
      z[j * 4 + 3] = fmaf(v[j * 4 + 3], ga.w, be.w);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) zp[j] = __shfl_xor_sync(0xffffffffu, z[j], 2);
    const float* tr = trig + ((size_t)s * AT_H + h) * 32 + (c & 1) * 16;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4 t = *reinterpret_cast<const float4*>(tr + j * 4);
      cs[j * 4] = t.x; cs[j * 4 + 1] = t.y; cs[j * 4 + 2] = t.z; cs[j * 4 + 3] = t.w;
    }
    if constexpr (STORE) {
      float r[8];
      float peak = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float co = cs[2 * j], si = cs[2 * j + 1];
        r[j] = first ? fmaf(z[j], co, -zp[j] * si) : fmaf(zp[j], si, z[j] * co);
        peak = fmaxf(peak, fabsf(r[j]));
      }
      peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 1));
      peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 2));
      const float inv = inverse_from_peak(peak);
      if (ok) {
        const uint32_t lo = pack_s8x4(__float2int_rn(r[0] * inv), __float2int_rn(r[1] * inv), __float2int_rn(r[2] * inv), __float2int_rn(r[3] * inv));
        const uint32_t hi = pack_s8x4(__float2int_rn(r[4] * inv), __float2int_rn(r[5] * inv), __float2int_rn(r[6] * inv), __float2int_rn(r[7] * inv));
        int8_t* tile = reinterpret_cast<int8_t*>(smem + (proj ? AT_KT : AT_QT) + h * AT_TILE);
        *reinterpret_cast<uint64_t*>(at<AT_ROWS>(tile, s, c * 8)) = (uint64_t)lo | ((uint64_t)hi << 32);
        if (c == 0) reinterpret_cast<float*>(smem + (proj ? AT_SK : AT_SQ))[h * AT_ROWS + s] = scale_from_peak(peak);
      }
    }
    sink(ok, s, proj, h, c, v, z, zp, cs, rstd);
  }
}

// V of one board to E4M3: thread t handles lane (t % 24) of tokens (t / 24) + 8k.
__device__ __forceinline__ void attn_v_rows(const __nv_bfloat16* qkv_board, char* smem, int S) {
  const int tid = threadIdx.x;
  const int lane_id = tid % 24, slot = tid / 24;
  const int h = lane_id >> 2, c = lane_id & 3;
  int8_t* tile = reinterpret_cast<int8_t*>(smem + AT_VT + h * AT_TILE);
  for (int s = slot; s < S; s += 8) {
    float v[8];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(reinterpret_cast<const char*>(qkv_board) + (size_t)s * AT_TOKEN + 768 + lane_id * 16), v);
    *reinterpret_cast<uint64_t*>(at<AT_ROWS>(tile, s, c * 8)) = pack_e4m3x8(v);
  }
}

// Softmax over the valid keys of the warp's 16 queries, from the INT32 scores sa[nj][e] of
// (row gq (+8 for e >= 2), key 8 * nj + 2 * tq + (e & 1)). q0, q1 are the two rows' query scales times
// 1 / sqrt(32), SK the key scales. Probabilities are returned in the same layout.
__device__ __forceinline__ void attn_softmax(const int (&sa)[12][4], float q0, float q1, const float* SK, int S,
                                             float (&pr)[12][4]) {
  const int tq = threadIdx.x & 3;
  float m0 = -3.0e38f, m1 = -3.0e38f;
#pragma unroll
  for (int nj = 0; nj < 12; ++nj) {
    const int key = nj * 8 + 2 * tq;
    const float2 sk = *reinterpret_cast<const float2*>(SK + key);
    const bool ok0 = key < S, ok1 = key + 1 < S;
    pr[nj][0] = ok0 ? (float)sa[nj][0] * (q0 * sk.x) : -3.0e38f;
    pr[nj][1] = ok1 ? (float)sa[nj][1] * (q0 * sk.y) : -3.0e38f;
    pr[nj][2] = ok0 ? (float)sa[nj][2] * (q1 * sk.x) : -3.0e38f;
    pr[nj][3] = ok1 ? (float)sa[nj][3] * (q1 * sk.y) : -3.0e38f;
    m0 = fmaxf(m0, fmaxf(pr[nj][0], pr[nj][1]));
    m1 = fmaxf(m1, fmaxf(pr[nj][2], pr[nj][3]));
  }
  m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
  m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
  m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
  m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
  float s0 = 0.f, s1 = 0.f;
#pragma unroll
  for (int nj = 0; nj < 12; ++nj) {
    pr[nj][0] = __expf(pr[nj][0] - m0);
    pr[nj][1] = __expf(pr[nj][1] - m0);
    pr[nj][2] = __expf(pr[nj][2] - m1);
    pr[nj][3] = __expf(pr[nj][3] - m1);
    s0 += pr[nj][0] + pr[nj][1];
    s1 += pr[nj][2] + pr[nj][3];
  }
  s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
  s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
  s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
  s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
  const float i0 = 1.0f / s0, i1 = 1.0f / s1;
#pragma unroll
  for (int nj = 0; nj < 12; ++nj) {
    pr[nj][0] *= i0;
    pr[nj][1] *= i0;
    pr[nj][2] *= i1;
    pr[nj][3] *= i1;
  }
}

// Scores of the warp's 16 queries against all keys of one head (INT8 tiles QT, KT with vector scales
// SQ, SK), then softmax over the valid keys. On return pr[nj][e] is the probability of
// (row gq (+8 for e >= 2), key 8 * nj + 2 * tq + (e & 1)).
__device__ __forceinline__ void attn_scores_softmax(int8_t* QT, int8_t* KT, const float* SQ, const float* SK, int S,
                                                    float (&pr)[12][4]) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gq = lane >> 2;
  int sa[12][4];
#pragma unroll
  for (int j = 0; j < 12; ++j) sa[j][0] = sa[j][1] = sa[j][2] = sa[j][3] = 0;
  uint32_t a[4];
  ldm(a, at<AT_ROWS>(QT, warp * 16 + (lane & 15), (lane >> 4) * 16));
#pragma unroll
  for (int p2 = 0; p2 < 6; ++p2) {
    uint32_t b[4];
    ldm(b, at<AT_ROWS>(KT, p2 * 16 + (lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) * 16));
    mma_s8(sa[p2 * 2], a, b[0], b[1]);
    mma_s8(sa[p2 * 2 + 1], a, b[2], b[3]);
  }
  const float scale = 0.17677669529663687f;  // 1 / sqrt(32)
  attn_softmax(sa, SQ[warp * 16 + gq] * scale, SQ[warp * 16 + gq + 8] * scale, SK, S, pr);
}

// Transposed fragments of a [96][32] tile: the 4 n8 B-fragments (two per 16-byte chunk) for k step `ks`.
// Even/odd tile column c of chunk cb is dimension cb * 16 + 2 * c (+ 1).
__device__ __forceinline__ void attn_bt(const int8_t* Bt, int ks, uint32_t (&b)[4][2]) {
  const int lane = threadIdx.x & 31;
  const int key = slot_token(ks * 32 + lane);
#pragma unroll
  for (int cb = 0; cb < 2; ++cb) {
    uint32_t r[4];
    ldm_t(r, at<AT_ROWS>(const_cast<int8_t*>(Bt), key, cb * 16));
    b[cb * 2][0] = __byte_perm(r[0], r[1], 0x6420);
    b[cb * 2][1] = __byte_perm(r[2], r[3], 0x6420);
    b[cb * 2 + 1][0] = __byte_perm(r[0], r[1], 0x7531);
    b[cb * 2 + 1][1] = __byte_perm(r[2], r[3], 0x7531);
  }
}
// Transposed A fragment of a [96][96] tile for the warp's 16 columns: MMA row i < 8 is column
// 16 * warp + 2 * i, row i + 8 is column 16 * warp + 2 * i + 1; the k axis runs over the tile's rows.
__device__ __forceinline__ void attn_at(const int8_t* A, int ks, uint32_t (&a)[4]) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  uint32_t r[4];
  ldm_t(r, at<AT_ROWS>(const_cast<int8_t*>(A), slot_token(ks * 32 + lane), warp * 16));
  a[0] = __byte_perm(r[0], r[1], 0x6420);
  a[1] = __byte_perm(r[0], r[1], 0x7531);
  a[2] = __byte_perm(r[2], r[3], 0x6420);
  a[3] = __byte_perm(r[2], r[3], 0x7531);
}
__device__ __forceinline__ void attn_a_rows(const int8_t* A, int ks, uint32_t (&a)[4]) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  ldm(a, at<AT_ROWS>(const_cast<int8_t*>(A), warp * 16 + (lane & 15), ks * 32 + (lane >> 4) * 16));
}

// Per thread, a product over a [96][32] operand leaves 4 consecutive dimensions for each of two rows
// and each 16-dimension chunk cb: dims cb * 16 + 4 * tq + {0, 1, 2, 3} are acc[2cb][e], acc[2cb+1][e],
// acc[2cb][e+1], acc[2cb+1][e+1] with e = 0 for the first row and 2 for the second.
__device__ __forceinline__ void attn_quad(const float (&acc)[4][4], int cb, int second, float scale, float* v) {
  v[0] = acc[cb * 2][second * 2] * scale;
  v[1] = acc[cb * 2 + 1][second * 2] * scale;
  v[2] = acc[cb * 2][second * 2 + 1] * scale;
  v[3] = acc[cb * 2 + 1][second * 2 + 1] * scale;
}

struct AttnFwd {
  const __nv_bfloat16* qkv;  // [B][S][3][6][32]
  const float* affine;       // [4][32]: Q scale, Q bias, K scale, K bias
  const float* trig;         // [S][6][16][2]
  __nv_bfloat16* out;        // [B][S][6][32]
  int B;
  int S;
  float eps;
};

__global__ void __launch_bounds__(AT_THREADS, 1) attn_fwd_kernel(AttnFwd p) {
  extern __shared__ __align__(128) char smem[];
  int8_t* PT = reinterpret_cast<int8_t*>(smem + AT_PT);
  float* AFF = reinterpret_cast<float*>(smem + AT_AFF);
  char* OUT = smem + AT_FWD_OUT;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gq = lane >> 2, tq = lane & 3;
  const int r0 = warp * 16 + gq, r1 = r0 + 8;

  for (int i = tid; i < AT_COMMON / 4; i += AT_THREADS) reinterpret_cast<uint32_t*>(smem)[i] = 0u;  // zero padding rows
  __syncthreads();
  if (tid < 4 * AT_D) AFF[tid] = p.affine[tid];

  for (int b = blockIdx.x; b < p.B; b += gridDim.x) {
    const __nv_bfloat16* board = p.qkv + (size_t)b * p.S * (AT_TOKEN / 2);
    __syncthreads();  // AFF written; the previous board's output has been copied out
    attn_qk_rows<true>(board, p.trig, smem, p.S, p.eps,
                       [](bool, int, int, int, int, const float*, const float*, const float*, const float*, float) {});
    attn_v_rows(board, smem, p.S);
    __syncthreads();

    for (int h = 0; h < AT_H; ++h) {
      float pr[12][4];
      attn_scores_softmax(reinterpret_cast<int8_t*>(smem + AT_QT + h * AT_TILE), reinterpret_cast<int8_t*>(smem + AT_KT + h * AT_TILE),
                          reinterpret_cast<const float*>(smem + AT_SQ) + h * AT_ROWS,
                          reinterpret_cast<const float*>(smem + AT_SK) + h * AT_ROWS, p.S, pr);
#pragma unroll
      for (int nj = 0; nj < 12; ++nj) {
        const int key = nj * 8 + 2 * tq;
        // Scaled by 256: E4M3 loses mantissa bits below 2^-6, where the probabilities of a spread-out row lie.
        *reinterpret_cast<uint16_t*>(at<AT_ROWS>(PT, r0, key)) = pack_e4m3x2(pr[nj][0] * 256.0f, pr[nj][1] * 256.0f);
        *reinterpret_cast<uint16_t*>(at<AT_ROWS>(PT, r1, key)) = pack_e4m3x2(pr[nj][2] * 256.0f, pr[nj][3] * 256.0f);
      }
      __syncwarp();  // each warp reads back only its own 16 rows of P
      const int8_t* VT = reinterpret_cast<const int8_t*>(smem + AT_VT + h * AT_TILE);
      float oa[4][4];
#pragma unroll
      for (int j = 0; j < 4; ++j) oa[j][0] = oa[j][1] = oa[j][2] = oa[j][3] = 0.f;
#pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        uint32_t a[4], bt[4][2];
        attn_a_rows(PT, ks, a);
        attn_bt(VT, ks, bt);
#pragma unroll
        for (int j = 0; j < 4; ++j) mma_e4m3(oa[j], a, bt[j][0], bt[j][1]);
      }
#pragma unroll
      for (int cb = 0; cb < 2; ++cb) {
        const int chunk = h * 4 + cb * 2 + (tq >> 1);  // 16-byte chunk of the token's 384-byte output row
        float v[4];
        attn_quad(oa, cb, 0, 1.0f / 256.0f, v);
        if (r0 < p.S)
          *reinterpret_cast<uint64_t*>(OUT + rot_chunk(r0, chunk, 384) + (tq & 1) * 8) =
              (uint64_t)bf16x2_bits(v[0], v[1]) | ((uint64_t)bf16x2_bits(v[2], v[3]) << 32);
        attn_quad(oa, cb, 1, 1.0f / 256.0f, v);
        if (r1 < p.S)
          *reinterpret_cast<uint64_t*>(OUT + rot_chunk(r1, chunk, 384) + (tq & 1) * 8) =
              (uint64_t)bf16x2_bits(v[0], v[1]) | ((uint64_t)bf16x2_bits(v[2], v[3]) << 32);
      }
    }
    __syncthreads();
    char* dst = reinterpret_cast<char*>(p.out) + (size_t)b * p.S * 384;
    for (int i = tid; i < p.S * 24; i += AT_THREADS) {
      const int row = i / 24, chunk = i % 24;
      *reinterpret_cast<uint4*>(dst + (size_t)row * 384 + chunk * 16) = *reinterpret_cast<const uint4*>(OUT + rot_chunk(row, chunk, 384));
    }
  }
}

// ------------------------------------------------------------------------------------------------
// Attention backward. Recomputes the forward tiles of each board, then per head:
//   dP  = dO V^T                         (E4M3; dO has one scale per (token, head) vector)
//   dS  = P * (dP - sum_keys P dP) / sqrt(32)
//   dQ~ = dS K~      INT8, the key scales folded into dS, one scale per query row, stochastic rounding
//   dV  = P^T dO     E4M3, the dO scales folded into P
//   dK~ = dS^T Q~    INT8, the query scales folded into dS, one scale per head, stochastic rounding
// dQ~, dK~, dV are staged as E4M3 over the tiles of that head they no longer need, and a final pass
// over the board's tokens undoes the rotation and the RMSNorm and accumulates the parameter gradients.
// ------------------------------------------------------------------------------------------------
struct AttnBwd {
  const __nv_bfloat16* qkv;   // [B][S][3][6][32]
  const float* affine;        // [4][32]
  const float* trig;          // [S][6][16][2]
  const __nv_bfloat16* dout;  // [B][S][6][32]
  __nv_bfloat16* dqkv;        // [B][S][3][6][32]
  float* dparams;             // [grid][192 threads][4][8]: per thread d scale, d bias, d angle * x, d angle * y
  const uint32_t* seed;
  int B;
  int S;
  int W;                      // board width (positions are row-major)
  float eps;
  int stochastic;
};

__global__ void __launch_bounds__(AT_THREADS, 1) attn_bwd_kernel(AttnBwd p) {
  extern __shared__ __align__(128) char smem[];
  int8_t* PT = reinterpret_cast<int8_t*>(smem + AT_PT);
  int8_t* DST = reinterpret_cast<int8_t*>(smem + AT_DST);
  float* AFF = reinterpret_cast<float*>(smem + AT_AFF);
  float* SDO = reinterpret_cast<float*>(smem + AT_SDO);
  float* GSC = reinterpret_cast<float*>(smem + AT_GSC);
  float* WMX = reinterpret_cast<float*>(smem + AT_WMX);
  float* SMX = reinterpret_cast<float*>(smem + AT_SMX);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gq = lane >> 2, tq = lane & 3;
  const int r0 = warp * 16 + gq, r1 = r0 + 8;          // rows of plain products
  const int e0 = warp * 16 + 2 * gq, e1 = e0 + 1;      // rows of transposed-A products
  const bool stochastic = p.stochastic != 0;
  const float inv_sqrt_d = 0.17677669529663687f;
  const int height = p.S / p.W;

  for (int i = tid; i < ATTN_BWD_SMEM / 4; i += AT_THREADS) reinterpret_cast<uint32_t*>(smem)[i] = 0u;
  __syncthreads();
  if (tid < 4 * AT_D) AFF[tid] = p.affine[tid];

  // Parameter-gradient sums of this thread: its lane is always the same 8 dimensions of the same (Q or K, head).
  float acc_scale[8], acc_bias[8], acc_x[8], acc_y[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) acc_scale[j] = acc_bias[j] = acc_x[j] = acc_y[j] = 0.f;

  for (int b = blockIdx.x; b < p.B; b += gridDim.x) {
    const __nv_bfloat16* board = p.qkv + (size_t)b * p.S * (AT_TOKEN / 2);
    uint32_t rng = rng_seed(*p.seed, (uint32_t)b, (uint32_t)tid);
    __syncthreads();  // tables written; the previous board is finished with every tile
    attn_qk_rows<true>(board, p.trig, smem, p.S, p.eps,
                       [](bool, int, int, int, int, const float*, const float*, const float*, const float*, float) {});
    attn_v_rows(board, smem, p.S);
    // Output cotangent to E4M3 with one scale per (token, head) vector: 4 lanes per vector, 8 tokens per pass.
    {
      const int lane_id = tid % 24, slot = tid / 24, h = lane_id >> 2, c = lane_id & 3;
      int8_t* tile = reinterpret_cast<int8_t*>(smem + AT_DOT + h * AT_TILE);
      const char* src = reinterpret_cast<const char*>(p.dout) + (size_t)b * p.S * 384;
      for (int it = 0; it * 8 < p.S; ++it) {
        const int s_raw = slot + it * 8;
        const bool ok = s_raw < p.S;
        const int s = ok ? s_raw : 0;
        float v[8];
        unpack_bf16x8(*reinterpret_cast<const uint4*>(src + (size_t)s * 384 + lane_id * 16), v);
        float peak = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) peak = fmaxf(peak, fabsf(v[j]));
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 1));
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 2));
        const float inv = peak > 0.f ? 256.0f / peak : 0.f;  // E4M3 saturates at 448
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] *= inv;
        if (ok) {
          *reinterpret_cast<uint64_t*>(at<AT_ROWS>(tile, s, c * 8)) = pack_e4m3x8(v);
          if (c == 0) SDO[h * AT_ROWS + s] = peak * (1.0f / 256.0f);
        }
      }
    }
    __syncthreads();
    {  // warp w reduces the scales of head w: P is scaled by them for dV and must stay inside E4M3
      float m = fmaxf(fmaxf(SDO[warp * AT_ROWS + lane], SDO[warp * AT_ROWS + 32 + lane]), SDO[warp * AT_ROWS + 64 + lane]);
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
      if (lane == 0) SMX[warp] = m;
    }
    __syncthreads();

    for (int h = 0; h < AT_H; ++h) {
      int8_t* QT = reinterpret_cast<int8_t*>(smem + AT_QT + h * AT_TILE);
      int8_t* KT = reinterpret_cast<int8_t*>(smem + AT_KT + h * AT_TILE);
      int8_t* VT = reinterpret_cast<int8_t*>(smem + AT_VT + h * AT_TILE);
      int8_t* DOT = reinterpret_cast<int8_t*>(smem + AT_DOT + h * AT_TILE);
      const float* SQ = reinterpret_cast<const float*>(smem + AT_SQ) + h * AT_ROWS;
      const float* SK = reinterpret_cast<const float*>(smem + AT_SK) + h * AT_ROWS;
      const float* SD = SDO + h * AT_ROWS;

      float pr[12][4];
      attn_scores_softmax(QT, KT, SQ, SK, p.S, pr);
      // dP = dO V^T: rows are the warp's queries, 12 tiles of 8 keys.
      float dp[12][4];
      {
#pragma unroll
        for (int j = 0; j < 12; ++j) dp[j][0] = dp[j][1] = dp[j][2] = dp[j][3] = 0.f;
        uint32_t a[4];
        attn_a_rows(DOT, 0, a);
#pragma unroll
        for (int p2 = 0; p2 < 6; ++p2) {
          uint32_t bb[4];
          ldm(bb, at<AT_ROWS>(VT, p2 * 16 + (lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) * 16));
          mma_e4m3(dp[p2 * 2], a, bb[0], bb[1]);
          mma_e4m3(dp[p2 * 2 + 1], a, bb[2], bb[3]);
        }
      }
      // dS = P * (dP - sum P dP) / sqrt(32), in place of dP.
      const float sd0 = SD[r0], sd1 = SD[r1];
      float t0 = 0.f, t1 = 0.f;
#pragma unroll
      for (int nj = 0; nj < 12; ++nj) {
        dp[nj][0] *= sd0; dp[nj][1] *= sd0; dp[nj][2] *= sd1; dp[nj][3] *= sd1;
        t0 += pr[nj][0] * dp[nj][0] + pr[nj][1] * dp[nj][1];
        t1 += pr[nj][2] * dp[nj][2] + pr[nj][3] * dp[nj][3];
      }
      t0 += __shfl_xor_sync(0xffffffffu, t0, 1);
      t0 += __shfl_xor_sync(0xffffffffu, t0, 2);
      t1 += __shfl_xor_sync(0xffffffffu, t1, 1);
      t1 += __shfl_xor_sync(0xffffffffu, t1, 2);
      const float sq0 = SQ[r0], sq1 = SQ[r1];
      float m0 = 0.f, m1 = 0.f, mk = 0.f;  // row maxima of dS * sk, head maximum of dS * sq
#pragma unroll
      for (int nj = 0; nj < 12; ++nj) {
        const float2 sk = *reinterpret_cast<const float2*>(SK + nj * 8 + 2 * tq);
        dp[nj][0] = pr[nj][0] * (dp[nj][0] - t0) * inv_sqrt_d;
        dp[nj][1] = pr[nj][1] * (dp[nj][1] - t0) * inv_sqrt_d;
        dp[nj][2] = pr[nj][2] * (dp[nj][2] - t1) * inv_sqrt_d;
        dp[nj][3] = pr[nj][3] * (dp[nj][3] - t1) * inv_sqrt_d;
        m0 = fmaxf(m0, fmaxf(fabsf(dp[nj][0] * sk.x), fabsf(dp[nj][1] * sk.y)));
        m1 = fmaxf(m1, fmaxf(fabsf(dp[nj][2] * sk.x), fabsf(dp[nj][3] * sk.y)));
        mk = fmaxf(mk, fmaxf(fmaxf(fabsf(dp[nj][0]), fabsf(dp[nj][1])) * sq0, fmaxf(fabsf(dp[nj][2]), fabsf(dp[nj][3])) * sq1));
      }
      m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
      m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
      m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
      m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) mk = fmaxf(mk, __shfl_xor_sync(0xffffffffu, mk, o));
      if (lane == 0) WMX[warp] = mk;
      // dS * sk as INT8 with a row scale (for dQ).
      const float iq0 = inverse_from_peak(m0), iq1 = inverse_from_peak(m1);
#pragma unroll
      for (int nj = 0; nj < 12; ++nj) {
        const int key = nj * 8 + 2 * tq;
        const float2 sk = *reinterpret_cast<const float2*>(SK + key);
        *reinterpret_cast<uint16_t*>(at<AT_ROWS>(DST, r0, key)) =
            pack_s8x2(quant_dither(dp[nj][0] * sk.x * iq0, rng, stochastic), quant_dither(dp[nj][1] * sk.y * iq0, rng, stochastic));
        *reinterpret_cast<uint16_t*>(at<AT_ROWS>(DST, r1, key)) =
            pack_s8x2(quant_dither(dp[nj][2] * sk.x * iq1, rng, stochastic), quant_dither(dp[nj][3] * sk.y * iq1, rng, stochastic));
      }
      __syncwarp();
      // dQ~ = (dS * sk) K~q: own rows of DST, K transposed.
      int qa[4][4];
#pragma unroll
      for (int j = 0; j < 4; ++j) qa[j][0] = qa[j][1] = qa[j][2] = qa[j][3] = 0;
#pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        uint32_t a[4], bt[4][2];
        attn_a_rows(DST, ks, a);
        attn_bt(KT, ks, bt);
#pragma unroll
        for (int j = 0; j < 4; ++j) mma_s8(qa[j], a, bt[j][0], bt[j][1]);
      }
      float dq[4][4];
      const float rs0 = scale_from_peak(m0), rs1 = scale_from_peak(m1);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        dq[j][0] = (float)qa[j][0] * rs0; dq[j][1] = (float)qa[j][1] * rs0;
        dq[j][2] = (float)qa[j][2] * rs1; dq[j][3] = (float)qa[j][3] * rs1;
      }
      __syncthreads();  // P is complete; every warp is done with K~ and with its rows of DST

      // dS * sq as INT8 with one scale for the head (the contraction of dK runs over queries).
      float pk = 0.f;
#pragma unroll
      for (int i = 0; i < 6; ++i) pk = fmaxf(pk, WMX[i]);
      const float ik = inverse_from_peak(pk), tk = scale_from_peak(pk);
      const float smx = SMX[h];
      const float pv0 = smx > 0.f ? sd0 * (256.0f / smx) : 0.f, pv1 = smx > 0.f ? sd1 * (256.0f / smx) : 0.f;
#pragma unroll
      for (int nj = 0; nj < 12; ++nj) {
        const int key = nj * 8 + 2 * tq;
        *reinterpret_cast<uint16_t*>(at<AT_ROWS>(DST, r0, key)) =
            pack_s8x2(quant_dither(dp[nj][0] * sq0 * ik, rng, stochastic), quant_dither(dp[nj][1] * sq0 * ik, rng, stochastic));
        *reinterpret_cast<uint16_t*>(at<AT_ROWS>(DST, r1, key)) =
            pack_s8x2(quant_dither(dp[nj][2] * sq1 * ik, rng, stochastic), quant_dither(dp[nj][3] * sq1 * ik, rng, stochastic));
        // P * (scale of the dO vector of its row), in place of P, for dV.
        *reinterpret_cast<uint16_t*>(at<AT_ROWS>(PT, r0, key)) = pack_e4m3x2(pr[nj][0] * pv0, pr[nj][1] * pv0);
        *reinterpret_cast<uint16_t*>(at<AT_ROWS>(PT, r1, key)) = pack_e4m3x2(pr[nj][2] * pv1, pr[nj][3] * pv1);
      }
      __syncthreads();  // scaled P and the second DST are complete

      // dV = P'^T dO and dK~ = (dS * sq)^T Q~q: rows are the warp's 16 keys (even/odd order).
      float dv[4][4];
      int ka[4][4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        dv[j][0] = dv[j][1] = dv[j][2] = dv[j][3] = 0.f;
        ka[j][0] = ka[j][1] = ka[j][2] = ka[j][3] = 0;
      }
#pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        uint32_t a[4], bt[4][2];
        attn_at(PT, ks, a);
        attn_bt(DOT, ks, bt);
#pragma unroll
        for (int j = 0; j < 4; ++j) mma_e4m3(dv[j], a, bt[j][0], bt[j][1]);
        attn_at(DST, ks, a);
        attn_bt(QT, ks, bt);
#pragma unroll
        for (int j = 0; j < 4; ++j) mma_s8(ka[j], a, bt[j][0], bt[j][1]);
      }
      __syncthreads();  // every warp is done with Q~, V and dO of this head: stage the cotangents over them

      // Stage dQ~ over the K tile, dK~ over the Q tile, dV over the V tile, as E4M3 with a scale per warp.
      float vq[4][4], vk[4][4], vv[4][4];
      float mq = 0.f, mkk = 0.f, mv = 0.f;
#pragma unroll
      for (int cb = 0; cb < 2; ++cb)
#pragma unroll
        for (int second = 0; second < 2; ++second) {
          attn_quad(dq, cb, second, 1.0f, vq[cb * 2 + second]);
          float kf4[4][4];
#pragma unroll
          for (int j = 0; j < 4; ++j) { kf4[j][0] = (float)ka[j][0]; kf4[j][1] = (float)ka[j][1]; kf4[j][2] = (float)ka[j][2]; kf4[j][3] = (float)ka[j][3]; }
          attn_quad(kf4, cb, second, tk, vk[cb * 2 + second]);
          attn_quad(dv, cb, second, smx * (1.0f / 256.0f), vv[cb * 2 + second]);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            mq = fmaxf(mq, fabsf(vq[cb * 2 + second][j]));
            mkk = fmaxf(mkk, fabsf(vk[cb * 2 + second][j]));
            mv = fmaxf(mv, fabsf(vv[cb * 2 + second][j]));
          }
        }
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        mq = fmaxf(mq, __shfl_xor_sync(0xffffffffu, mq, o));
        mkk = fmaxf(mkk, __shfl_xor_sync(0xffffffffu, mkk, o));
        mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, o));
      }
      const float nq = mq > 0.f ? 256.0f / mq : 0.f, nk = mkk > 0.f ? 256.0f / mkk : 0.f, nv = mv > 0.f ? 256.0f / mv : 0.f;
      if (lane == 0) {
        GSC[(0 * AT_H + h) * 6 + warp] = mq * (1.0f / 256.0f);
        GSC[(1 * AT_H + h) * 6 + warp] = mkk * (1.0f / 256.0f);
        GSC[(2 * AT_H + h) * 6 + warp] = mv * (1.0f / 256.0f);
      }
#pragma unroll
      for (int cb = 0; cb < 2; ++cb)
#pragma unroll
        for (int second = 0; second < 2; ++second) {
          const int kb = cb * 16 + 4 * tq;
          const float* q4 = vq[cb * 2 + second];
          const float* k4 = vk[cb * 2 + second];
          const float* v4 = vv[cb * 2 + second];
          const int rq = second ? r1 : r0, rk = second ? e1 : e0;
          if (rq < p.S)
            *reinterpret_cast<uint32_t*>(at<AT_ROWS>(KT, rq, kb)) =
                (uint32_t)pack_e4m3x2(q4[0] * nq, q4[1] * nq) | ((uint32_t)pack_e4m3x2(q4[2] * nq, q4[3] * nq) << 16);
          if (rk < p.S) {
            *reinterpret_cast<uint32_t*>(at<AT_ROWS>(QT, rk, kb)) =
                (uint32_t)pack_e4m3x2(k4[0] * nk, k4[1] * nk) | ((uint32_t)pack_e4m3x2(k4[2] * nk, k4[3] * nk) << 16);
            *reinterpret_cast<uint32_t*>(at<AT_ROWS>(VT, rk, kb)) =
                (uint32_t)pack_e4m3x2(v4[0] * nv, v4[1] * nv) | ((uint32_t)pack_e4m3x2(v4[2] * nv, v4[3] * nv) << 16);
          }
        }
    }
    __syncthreads();

    // ---- Final pass over the board's tokens: undo the rotation and the RMSNorm, write dqkv.
    char* dst = reinterpret_cast<char*>(p.dqkv) + (size_t)b * p.S * AT_TOKEN;
    attn_qk_rows<false>(board, p.trig, smem, p.S, p.eps,
                        [&](bool ok, int s, int proj, int h, int c, const float* vn, const float* z, const float* zp,
                            const float* cs, float rstd) {
      const int lane_id = tid % 48;
      const bool first = c < 2;
      // dQ~ was staged over the K tile and dK~ over the Q tile.
      const int8_t* tile = reinterpret_cast<const int8_t*>(smem + (proj ? AT_QT : AT_KT) + h * AT_TILE);
      const float sc = GSC[(proj * AT_H + h) * 6 + (s >> 4)];
      float d[8], dpart[8];
      unpack_e4m3x8(*reinterpret_cast<const uint64_t*>(at<AT_ROWS>(const_cast<int8_t*>(tile), s, c * 8)), d);
#pragma unroll
      for (int j = 0; j < 8; ++j) d[j] *= sc;
#pragma unroll
      for (int j = 0; j < 8; ++j) dpart[j] = __shfl_xor_sync(0xffffffffu, d[j], 2);
      const float xs = (float)(s % p.W) - 0.5f * (float)(p.W - 1), ys = (float)(s / p.W) - 0.5f * (float)(height - 1);
      const float4 ga0 = *reinterpret_cast<const float4*>(AFF + (2 * proj) * AT_D + c * 8);
      const float4 ga1 = *reinterpret_cast<const float4*>(AFF + (2 * proj) * AT_D + c * 8 + 4);
      const float gam[8] = {ga0.x, ga0.y, ga0.z, ga0.w, ga1.x, ga1.y, ga1.z, ga1.w};
      float dz[8], dn[8];
      float dot = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float co = cs[2 * j], si = cs[2 * j + 1];
        const float dy0 = first ? d[j] : dpart[j], dy1 = first ? dpart[j] : d[j];  // cotangents of the two rotated halves
        dz[j] = first ? fmaf(dy0, co, dy1 * si) : fmaf(dy1, co, -dy0 * si);
        if (first && ok) {
          const float za = z[j], zb = zp[j];
          const float dth = (dy1 * za - dy0 * zb) * co - (dy0 * za + dy1 * zb) * si;
          acc_x[j] = fmaf(dth, xs, acc_x[j]);
          acc_y[j] = fmaf(dth, ys, acc_y[j]);
        }
        dn[j] = dz[j] * gam[j];
        dot = fmaf(dn[j], vn[j], dot);
        if (ok) {
          acc_scale[j] = fmaf(dz[j], vn[j], acc_scale[j]);
          acc_bias[j] += dz[j];
        }
      }
      dot += __shfl_xor_sync(0xffffffffu, dot, 1);
      dot += __shfl_xor_sync(0xffffffffu, dot, 2);
      const float mean = dot * (1.0f / AT_D);
      float dx[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) dx[j] = rstd * (dn[j] - vn[j] * mean);
      if (ok) *reinterpret_cast<uint4*>(dst + (size_t)s * AT_TOKEN + lane_id * 16) = pack_bf16x8(dx);
    });
    {
      const int lane_id = tid % 24, slot = tid / 24, h = lane_id >> 2, c = lane_id & 3;
      const int8_t* tile = reinterpret_cast<const int8_t*>(smem + AT_VT + h * AT_TILE);
      for (int s = slot; s < p.S; s += 8) {
        float v[8];
        unpack_e4m3x8(*reinterpret_cast<const uint64_t*>(at<AT_ROWS>(const_cast<int8_t*>(tile), s, c * 8)), v);
        const float sc = GSC[(2 * AT_H + h) * 6 + (s >> 4)];
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] *= sc;
        *reinterpret_cast<uint4*>(dst + (size_t)s * AT_TOKEN + 768 + lane_id * 16) = pack_bf16x8(v);
      }
    }
  }
  float* out = p.dparams + ((size_t)blockIdx.x * AT_THREADS + tid) * 32;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    *reinterpret_cast<float4*>(out + j * 4) = make_float4(acc_scale[j * 4], acc_scale[j * 4 + 1], acc_scale[j * 4 + 2], acc_scale[j * 4 + 3]);
    *reinterpret_cast<float4*>(out + 8 + j * 4) = make_float4(acc_bias[j * 4], acc_bias[j * 4 + 1], acc_bias[j * 4 + 2], acc_bias[j * 4 + 3]);
    *reinterpret_cast<float4*>(out + 16 + j * 4) = make_float4(acc_x[j * 4], acc_x[j * 4 + 1], acc_x[j * 4 + 2], acc_x[j * 4 + 3]);
    *reinterpret_cast<float4*>(out + 24 + j * 4) = make_float4(acc_y[j * 4], acc_y[j * 4 + 1], acc_y[j * 4 + 2], acc_y[j * 4 + 3]);
  }
}

inline int sm_count() {
  static int sms = 0;
  if (sms == 0) {
    int device = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    if (sms <= 0) sms = 1;
  }
  return sms;
}

inline cudaError_t launch_ffn_fwd(const FfnFwd& p, cudaStream_t stream) {
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(ffn_fwd_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, FFN_FWD_SMEM);
    configured = true;
  }
  const int n_tiles = (p.M + T - 1) / T;
  const int grid = n_tiles < sm_count() ? n_tiles : sm_count();
  ffn_fwd_kernel<<<grid, THREADS, FFN_FWD_SMEM, stream>>>(p);
  return cudaGetLastError();
}

inline cudaError_t launch_ffn_bwd(const FfnBwd& p, cudaStream_t stream) {
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(ffn_bwd_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, FFN_BWD_SMEM);
    configured = true;
  }
  const int grid = p.n_tiles < sm_count() ? p.n_tiles : sm_count();
  ffn_bwd_kernel<<<grid, THREADS, FFN_BWD_SMEM, stream>>>(p);
  return cudaGetLastError();
}

// Splits per chunk so that blocks * splits fills the SMs once and never needs a second wave of CTAs.
inline int dw_splits(int NP, int WA, int n_tiles) {
  const int nblocks = NP / (32 * WA);
  int splits = sm_count() / nblocks;
  if (splits > n_tiles) splits = n_tiles;
  return splits < 1 ? 1 : splits;
}

// out[NP][192] (+)= P^T Q over the chunk. `partial` must hold dw_splits(...) * NP * 192 floats.
template <int WA>
inline cudaError_t launch_dw(DwGemm p, float* out, bool accumulate, cudaStream_t stream) {
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(dw_kernel<WA>, cudaFuncAttributeMaxDynamicSharedMemorySize, dw_smem_bytes<WA>());
    configured = true;
  }
  p.splits = dw_splits(p.NP, WA, p.n_tiles);
  const int nblocks = p.NP / (32 * WA);
  dw_kernel<WA><<<nblocks * p.splits, WA * 128, dw_smem_bytes<WA>(), stream>>>(p);
  const int count = p.NP * C;
  dw_reduce_kernel<<<(count / 4 + 255) / 256, 256, 0, stream>>>(p.partial, out, count, p.splits, accumulate ? 1 : 0);
  return cudaGetLastError();
}

template <class Params, class Kernel>
inline cudaError_t launch_tiles(Kernel kernel, const Params& p, int n_tiles, int smem, bool& configured, cudaStream_t stream) {
  if (!configured) {
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    configured = true;
  }
  const int grid = n_tiles < sm_count() ? n_tiles : sm_count();
  kernel<<<grid, THREADS, smem, stream>>>(p);
  return cudaGetLastError();
}
inline cudaError_t launch_qkv_fwd(const QkvFwd& p, cudaStream_t stream) {
  static bool configured = false;
  return launch_tiles(qkv_fwd_kernel, p, (p.M + T - 1) / T, QKV_FWD_SMEM, configured, stream);
}
inline cudaError_t launch_out_fwd(const OutFwd& p, cudaStream_t stream) {
  static bool configured = false;
  return launch_tiles(out_fwd_kernel, p, (p.M + T - 1) / T, OUT_FWD_SMEM, configured, stream);
}
inline cudaError_t launch_out_bwd(const OutBwd& p, cudaStream_t stream) {
  static bool configured = false;
  return launch_tiles(out_bwd_kernel, p, p.n_tiles, OUT_BWD_SMEM, configured, stream);
}
inline cudaError_t launch_qkv_bwd(const QkvBwd& p, cudaStream_t stream) {
  static bool configured = false;
  return launch_tiles(qkv_bwd_kernel, p, p.n_tiles, QKV_BWD_SMEM, configured, stream);
}

inline cudaError_t launch_attn_bwd(const AttnBwd& p, cudaStream_t stream) {
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(attn_bwd_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, ATTN_BWD_SMEM);
    configured = true;
  }
  const int grid = p.B < sm_count() ? p.B : sm_count();
  attn_bwd_kernel<<<grid, AT_THREADS, ATTN_BWD_SMEM, stream>>>(p);
  return cudaGetLastError();
}

inline cudaError_t launch_attn_fwd(const AttnFwd& p, cudaStream_t stream) {
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(attn_fwd_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, ATTN_FWD_SMEM);
    configured = true;
  }
  const int grid = p.B < sm_count() ? p.B : sm_count();
  attn_fwd_kernel<<<grid, AT_THREADS, ATTN_FWD_SMEM, stream>>>(p);
  return cudaGetLastError();
}

}  // namespace scacchi_kata_fused
