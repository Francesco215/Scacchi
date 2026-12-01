// SM120 inference for flat KataTransformer models with C=192, H=6, D=32.
// Process boards in chunks to reuse scratch between layers. NVFP4 projections
// prefetch complete K=192 weight tiles. Each attention head uses two warps.

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

#include "cache_key.cuh"
#include "sm120_mxfp.cuh"

namespace scacchi_kata_tf_sm120 {

using scacchi_net::CacheKey;
using scacchi_net::CacheWrite;
using scacchi_net::cache_try_acquire;
using scacchi_net::hash_cache_key;
using namespace scacchi_sm120;

constexpr int K_C = 192;
constexpr int K_C2 = 96;
constexpr int K_H = 6;
constexpr int K_D = 32;
constexpr int K_HEAD_C = 48;
constexpr int K_VAL_H = 128;
constexpr int K_BM128 = 128;
constexpr int K_BM64 = 64;
constexpr int K_BCHUNK = 1024;
constexpr int K_QKV_FP4_SMEM = 12288 + 1536 + 12288 + 1536;
constexpr int K_QKV_ROPE_MAX_CELLS = 81;  // base + 2 * 81 * 128 B fits in 48 KiB
constexpr float K_RMS_EPS = 1e-5f;
constexpr float K_INV_SQRT_D_LOG2E = 0.2550348688296215f;

constexpr float NVFP4_INV_OUTER_X = 8.0f;
constexpr float NVFP4_OUTER_X = 0.125f;

constexpr int PREC_NVFP4_46 = 0;
constexpr int PREC_MXFP8 = 1;
constexpr int PREC_NVFP4_RTN = 2;

struct KataTfSm120HeadsPtrs {
  const float* final_norm_sb;
  const __nv_bfloat16* conv1pgv;
  const float* head_norm_sb;
  const float* linear_g_w;
  const float* pol_w;
  const float* pol_b;
  const float* q_w;
  const float* q_b;
  const float* pass_pol_w;
  const float* pass_pol_b;
  const float* pass_q_w;
  const float* pass_q_b;
  const float* val_l1_w;
  const float* val_l1_b;
  const float* val_out_w;
  const float* val_out_b;
};

struct KataTfSm120Params {
  const uint8_t* obs;
  const int32_t* d_boards;
  int max_boards;
  int side;
  int cells;
  int s_pad32;
  int in_ch;
  int stem_in;
  int stem_k_pad;
  int canon_hex;
  int A;
  int K;
  int L;
  int FFN;
  int attn_prec;
  int ffn_prec;
  int last_mxfp8;
  const __nv_bfloat16* stem_w;
  const float* stem_b;
  const float* attn_norm_sb;
  const float* ffn_norm_sb;
  const float* qk_norm_sb;
  const float* rope_cs;
  const uint8_t* w_qkv_data;
  const uint8_t* w_qkv_sf;
  const float* w_qkv_outer;
  const uint8_t* w_out_data;
  const uint8_t* w_out_sf;
  const float* w_out_outer;
  const uint8_t* w_gu_data;
  const uint8_t* w_gu_sf;
  const float* w_gu_outer;
  const uint8_t* w_down_data;
  const uint8_t* w_down_sf;
  const float* w_down_outer;
  const float* qkv_fp8_scales;
  KataTfSm120HeadsPtrs heads;
  float* logits;
  float* vprobs;
  float* qprobs;
  CacheWrite cw;
  __nv_bfloat16* sc_x;
  // Physical strides stay constant even when projection precision changes in-place.
  int act_stride, sf_stride;
  uint8_t* sc_act_data;
  uint8_t* sc_act_sf;
  uint8_t* sc_qkv;
};

__device__ __forceinline__ int v_key_perm32(int k) {
  return (k & ~15) | ((k & 8) >> 2) | ((k & 6) << 1) | (k & 1);
}

// Load [BM, 192] quantized activation tile using 256 threads
template <int BM, bool USE_NVFP4>
__device__ __forceinline__ void load_act_tile_256(
    const uint8_t* __restrict__ act_data,
    const uint8_t* __restrict__ act_sf,
    uint32_t act_smem_u32,
    uint32_t* act_sf_u32,
    int m0, int M_chunk, int tid, int act_stride, int sf_stride) {
  if constexpr (USE_NVFP4) {
    // 3 K-tiles x BM rows x 2 chunks16 (BM=64 -> 384 chunks, BM=128 -> 768 chunks)
    for (int idx = tid; idx < 3 * BM * 2; idx += 256) {
      const int ch16 = idx & 1;
      const int tmp = idx >> 1;
      const int row = tmp & (BM - 1);
      const int kk = tmp / BM;
      const int g_row = m0 + row;
      const bool ok = g_row < M_chunk;
      cp_async16(act_smem_u32 + (uint32_t)(kk * BM * 32 + swz32(row, ch16)),
                 act_data + (size_t)(ok ? g_row : 0) * act_stride + kk * 32 + ch16 * 16, ok);
    }
    for (int idx = tid; idx < 3 * BM; idx += 256) {
      const int row = idx & (BM - 1);
      const int kk = idx / BM;
      const int g_row = m0 + row;
      uint32_t v = 0u;
      if (g_row < M_chunk) v = *reinterpret_cast<const uint32_t*>(act_sf + (size_t)g_row * sf_stride + kk * 4);
      act_sf_u32[kk * BM + row] = v;
    }
  } else {
    // MXFP8: 6 K-tiles x BM rows x 2 chunks16
    for (int idx = tid; idx < 6 * BM * 2; idx += 256) {
      const int ch16 = idx & 1;
      const int tmp = idx >> 1;
      const int row = tmp & (BM - 1);
      const int kk = tmp / BM;
      const int g_row = m0 + row;
      const bool ok = g_row < M_chunk;
      cp_async16(act_smem_u32 + (uint32_t)(kk * BM * 32 + swz32(row, ch16)),
                 act_data + (size_t)(ok ? g_row : 0) * act_stride + kk * 32 + ch16 * 16, ok);
    }
    if (tid < BM) {
      const int g_row = m0 + tid;
      uint32_t s0 = 0x7f7f7f7fu, s1 = 0x7f7f7f7fu;
      if (g_row < M_chunk) {
        const uint8_t* p = act_sf + (size_t)g_row * sf_stride;
        s0 = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
        s1 = (uint32_t)p[4] | ((uint32_t)p[5] << 8) | 0x7f7f0000u;
      }
      act_sf_u32[tid] = s0;
      act_sf_u32[BM + tid] = s1;
    }
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();
}

// Helper: Issue async load of FULL [N_ROWS, 192] NVFP4 weight tile (all 3 K-tiles!) using 256 threads
// Layout in SMEM: data [3, N_ROWS, 32B swz32] + sf [3, N_ROWS] u32.
template <int N_ROWS>
__device__ __forceinline__ void prefetch_nvfp4_w_full192(
    uint32_t dst_data_u32, uint32_t* dst_sf_u32,
    const uint8_t* __restrict__ W_data, const uint8_t* __restrict__ W_sf, int tid) {
  // Data: 3 * N_ROWS * 2 chunks16 (N_ROWS=64 -> 384 chunks, N_ROWS=128 -> 768 chunks)
#pragma unroll
  for (int idx = tid; idx < 3 * N_ROWS * 2; idx += 256) {
    const int ch16 = idx & 1;
    const int tmp = idx >> 1;
    const int row = tmp & (N_ROWS - 1);
    const int kk = tmp / N_ROWS;
    cp_async16(dst_data_u32 + (uint32_t)(kk * N_ROWS * 32 + swz32(row, ch16)),
               W_data + (size_t)row * 96 + kk * 32 + ch16 * 16, true);
  }
  // Scales: 3 * N_ROWS u32 (N_ROWS=64 -> 192 loads, N_ROWS=128 -> 384 loads)
  for (int idx = tid; idx < 3 * N_ROWS; idx += 256) {
    const int row = idx & (N_ROWS - 1);
    const int kk = idx / N_ROWS;
    dst_sf_u32[kk * N_ROWS + row] = *reinterpret_cast<const uint32_t*>(W_sf + (size_t)row * 12 + kk * 4);
  }
}

template <bool OUT_NVFP4, bool USE_46>
__device__ __forceinline__ void warp_norm_quant_192(
    const float2 (&x)[3], const float2 (&ns)[3], const float2 (&nb)[3],
    int g_row, int lane, uint8_t* act_data, uint8_t* act_sf, int act_stride, int sf_stride) {
  float sq = 0.f;
#pragma unroll
  for (int j = 0; j < 3; ++j) sq = fmaf(x[j].x, x[j].x, fmaf(x[j].y, x[j].y, sq));
  const float rstd = rsqrtf(warp_sum(sq) * (1.0f / K_C) + K_RMS_EPS);
  if constexpr (OUT_NVFP4) {
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const float vx = fmaf(x[j].x * rstd, ns[j].x, nb[j].x);
      const float vy = fmaf(x[j].y * rstd, ns[j].y, nb[j].y);
      uint8_t sf, b;
      quant_oct16_nvfp4<USE_46>(vx, vy, NVFP4_INV_OUTER_X, sf, b);
      act_data[(size_t)g_row * act_stride + j * 32 + lane] = b;
      if ((lane & 7) == 0) act_sf[(size_t)g_row * sf_stride + j * 4 + (lane >> 3)] = sf;
    }
  } else {
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const float vx = fmaf(x[j].x * rstd, ns[j].x, nb[j].x);
      const float vy = fmaf(x[j].y * rstd, ns[j].y, nb[j].y);
      uint8_t sf;
      uint16_t b2;
      quant_hex32_mxfp8(vx, vy, sf, b2);
      *reinterpret_cast<uint16_t*>(act_data + (size_t)g_row * act_stride + j * 64 + lane * 2) = b2;
      if ((lane & 15) == 0) act_sf[(size_t)g_row * sf_stride + j * 2 + (lane >> 4)] = sf;
    }
  }
}

// ============================================================================
// KERNEL 1: BF16 Tensor Core 3x3 Stem + Fused Layer-0 RMSNorm -> act_q
// ============================================================================
template <bool OUT_NVFP4, bool USE_46>
__global__ void __launch_bounds__(256, 2) sm120_stem_norm_quant_kernel(
    const __grid_constant__ KataTfSm120Params P, int b0, int chunk_boards) {
  const int active = P.d_boards ? *P.d_boards : P.max_boards;
  if (b0 >= active) return;
  const int cur_boards = min(chunk_boards, active - b0);
  const int M_chunk = cur_boards * P.cells;
  const int m0 = blockIdx.x * K_BM64;
  if (m0 >= M_chunk) return;

  // SMEM: 29,696 B
  //   K-loop: a_smem[64,32] bf16 (4 KB) + b_smem 2-buf [192,32] bf16 (24 KB) + LUT (768 B) = 28.75 KB
  //   Epilogue: x_stage[64,192] bf16 (24 KB)
  extern __shared__ __align__(128) char smem[];
  __nv_bfloat16* a_smem = reinterpret_cast<__nv_bfloat16*>(smem);            // 4,096 B
  char* b_smem = smem + 4096;                                                // 24,576 B
  uint8_t* k_tap = reinterpret_cast<uint8_t*>(b_smem + 24576);               // 384 B
  uint8_t* k_ch = k_tap + 384;                                               // 384 B

  const uint32_t a_u32 = smem_u32(a_smem);
  const uint32_t b_u32 = smem_u32(b_smem);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;  // 0..3
  const int wn = warp & 1;   // 0..1
  const int gid = lane >> 2;
  const int c_in_n8 = (lane & 3) * 2;
  const int my_r0 = wm * 16 + gid;
  const int my_r1 = my_r0 + 8;

  const int side = P.side;
  const int cells = P.cells;
  const int stem_in = P.stem_in;
  const int in_ch = P.in_ch;
  const int k_total = 9 * stem_in;
  const int kiters = P.stem_k_pad >> 5;

  for (int i = tid; i < P.stem_k_pad; i += 256) {
    if (i < k_total) {
      int t = i / stem_in;
      k_tap[i] = (uint8_t)t;
      k_ch[i] = (uint8_t)(i - t * stem_in);
    } else {
      k_tap[i] = 255u;
      k_ch[i] = 0u;
    }
  }
  __syncthreads();

  const int a_row = tid >> 2;  // 0..63
  const int a_ch = tid & 3;
  const int g_m = m0 + a_row;
  const bool a_valid = g_m < M_chunk;
  const int a_board_loc = a_valid ? (g_m / cells) : 0;
  const int a_cell = a_valid ? (g_m - a_board_loc * cells) : 0;
  const int a_y = a_cell / side;
  const int a_x = a_cell - a_y * side;
  const uint8_t* obs_b = P.obs + (size_t)(b0 + a_board_loc) * cells * in_ch;
  const bool is_white = (P.canon_hex && a_valid) ? (obs_b[2] != 0) : false;

  auto load_b = [&](int st, int kk) {
    const uint32_t dst_base = b_u32 + (uint32_t)((st & 1) * 12288);
#pragma unroll
    for (int idx = tid; idx < K_C * 4; idx += 256) {
      const int n = idx >> 2, ch = idx & 3;
      cp_async16(dst_base + (uint32_t)swz64(n, ch),
                 P.stem_w + (size_t)n * P.stem_k_pad + kk * 32 + ch * 8, true);
    }
  };

  float acc[12][4];
#pragma unroll
  for (int i = 0; i < 12; ++i)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[i][e] = 0.f;

  load_b(0, 0);
  cp_async_commit();

  for (int kk = 0; kk < kiters; ++kk) {
    uint16_t vals[8];
    const int k_base = kk * 32 + a_ch * 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      uint16_t bf = 0u;
      if (a_valid) {
        const int tap = (int)k_tap[k_base + j];
        if (tap < 9) {
          const int yy = a_y + (tap / 3) - 1;
          const int xx = a_x + (tap % 3) - 1;
          if (yy >= 0 && yy < side && xx >= 0 && xx < side) {
            const int c = (int)k_ch[k_base + j];
            if (P.canon_hex) {
              if (c == 2) bf = 0x3f80u;
              else {
                const int sy = is_white ? xx : yy, sx = is_white ? yy : xx;
                if (obs_b[(sy * side + sx) * 4 + c]) bf = 0x3f80u;
              }
            } else {
              if (c == in_ch || obs_b[(yy * side + xx) * in_ch + c]) bf = 0x3f80u;
            }
          }
        }
      }
      vals[j] = bf;
    }
    uint4 pk;
    pk.x = (uint32_t)vals[0] | ((uint32_t)vals[1] << 16);
    pk.y = (uint32_t)vals[2] | ((uint32_t)vals[3] << 16);
    pk.z = (uint32_t)vals[4] | ((uint32_t)vals[5] << 16);
    pk.w = (uint32_t)vals[6] | ((uint32_t)vals[7] << 16);
    *reinterpret_cast<uint4*>(smem + swz64(a_row, a_ch)) = pk;

    cp_async_wait<0>();
    __syncthreads();
    if (kk + 1 < kiters) { load_b(kk + 1, kk + 1); cp_async_commit(); }

    const uint32_t b_tile = b_u32 + (uint32_t)((kk & 1) * 12288);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a[4];
      ldmatrix_x4(a, a_u32 + swz64(wm * 16 + (lane & 15), ks * 2 + (lane >> 4)));
#pragma unroll
      for (int rc = 0; rc < 3; ++rc) {
        uint32_t b[2][4];
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          const int brow = rc * 64 + wn * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3);
          ldmatrix_x4(b[np], b_tile + swz64(brow, ks * 2 + ((lane >> 3) & 1)));
        }
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          mma_bf16(acc[rc * 4 + nj], a, b[nj >> 1][(nj & 1) * 2], b[nj >> 1][(nj & 1) * 2 + 1]);
        }
      }
    }
    __syncthreads();
  }

  __nv_bfloat162* x_st2 = reinterpret_cast<__nv_bfloat162*>(smem);
#pragma unroll
  for (int rc = 0; rc < 3; ++rc) {
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
      const int idx = rc * 4 + nj;
      const int col = rc * 64 + wn * 32 + nj * 8 + c_in_n8;
      const int p32 = (col >> 1) & 31;
      const float b0c = P.stem_b[col], b1c = P.stem_b[col + 1];
      x_st2[(my_r0 * 3 + rc) * 32 + (p32 ^ ((my_r0 & 7) << 2))] =
          __floats2bfloat162_rn(acc[idx][0] + b0c, acc[idx][1] + b1c);
      x_st2[(my_r1 * 3 + rc) * 32 + (p32 ^ ((my_r1 & 7) << 2))] =
          __floats2bfloat162_rn(acc[idx][2] + b0c, acc[idx][3] + b1c);
    }
  }
  __syncthreads();

  const float2* nsb2 = reinterpret_cast<const float2*>(P.attn_norm_sb);
  float2 ns[3], nb[3];
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    ns[j] = nsb2[j * 32 + lane];
    nb[j] = nsb2[K_C2 + j * 32 + lane];
  }
  const int rows_here = min(K_BM64, M_chunk - m0);
  for (int r = warp; r < rows_here; r += 8) {
    const int g_row = m0 + r;
    __nv_bfloat162* xdst = reinterpret_cast<__nv_bfloat162*>(P.sc_x + (size_t)g_row * K_C);
    float2 xv[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const __nv_bfloat162 xb = x_st2[(r * 3 + j) * 32 + (lane ^ ((r & 7) << 2))];
      xdst[j * 32 + lane] = xb;
      xv[j] = __bfloat1622float2(xb);
    }
    warp_norm_quant_192<OUT_NVFP4, USE_46>(xv, ns, nb, g_row, lane, P.sc_act_data, P.sc_act_sf, P.act_stride, P.sf_stride);
  }
}

// ============================================================================
// KERNEL 2: Pipelined Full-K QKV GEMM + QK-Norm + Precomputed 2D RoPE
// ============================================================================
template <bool USE_NVFP4, bool STAGE_ROPE = false>
__global__ void __launch_bounds__(256, 2) sm120_qkv_qknorm_rope_kernel(
    const __grid_constant__ KataTfSm120Params P, int layer, int b0, int chunk_boards,
    const uint8_t* __restrict__ w_qkv_data_l,
    const uint8_t* __restrict__ w_qkv_sf_l) {
  const int active = P.d_boards ? *P.d_boards : P.max_boards;
  if (b0 >= active) return;
  const int cur_boards = min(chunk_boards, active - b0);
  const int M_chunk = cur_boards * P.cells;
  const int m0 = blockIdx.x * K_BM128;
  if (m0 >= M_chunk) return;

  // SMEM:
  //   NVFP4: act(12K)+act_sf(1.5K) + w_2buf FULL 64x192 (2*6K + 2*0.75K = 13.5K) = 27.0 KB
  //   MXFP8: act(24K)+act_sf(1.0K) + w_3stage 64x32 (3*2K + 3*0.25K = 6.75K) = 31.75 KB
  extern __shared__ __align__(128) char smem[];
  constexpr int ACT_DATA_B = USE_NVFP4 ? (3 * K_BM128 * 32) : (6 * K_BM128 * 32);
  constexpr int ACT_SF_U32 = USE_NVFP4 ? (3 * K_BM128) : (2 * K_BM128);
  char* act_smem = smem;
  uint32_t* act_sf_u32 = reinterpret_cast<uint32_t*>(act_smem + ACT_DATA_B);
  char* w_data_smem = reinterpret_cast<char*>(act_sf_u32 + ACT_SF_U32);
  constexpr int W_DATA_TOTAL = USE_NVFP4 ? (2 * 6144) : (3 * 2048);
  uint32_t* w_sf_u32 = reinterpret_cast<uint32_t*>(w_data_smem + W_DATA_TOTAL);

  const uint32_t act_u32 = smem_u32(act_smem);
  const uint32_t wd_u32 = smem_u32(w_data_smem);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;  // 0..3 (32 rows/warp = MT=2!)
  const int wn = warp & 1;   // 0..1
  const int gid = lane >> 2;
  const int qtid = lane & 3;
  const int c_in_n8 = qtid * 2;

  load_act_tile_256<K_BM128, USE_NVFP4>(P.sc_act_data, P.sc_act_sf, act_u32, act_sf_u32, m0, M_chunk, tid, P.act_stride, P.sf_stride);

  const int cells = P.cells;
  const int s_pad32 = P.s_pad32;

  // Precompute (board_loc, cell) for all 4 rows owned by this thread (MT=2 x 2 halves)
  int r_b[4], r_c[4];
  bool r_ok[4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int gr0 = m0 + wm * 32 + mi * 16 + gid;
    const int gr1 = gr0 + 8;
    r_ok[mi * 2 + 0] = gr0 < M_chunk;
    r_ok[mi * 2 + 1] = gr1 < M_chunk;
    r_b[mi * 2 + 0] = r_ok[mi * 2 + 0] ? (gr0 / cells) : 0;
    r_c[mi * 2 + 0] = r_ok[mi * 2 + 0] ? (gr0 - r_b[mi * 2 + 0] * cells) : 0;
    r_b[mi * 2 + 1] = r_ok[mi * 2 + 1] ? (gr1 / cells) : 0;
    r_c[mi * 2 + 1] = r_ok[mi * 2 + 1] ? (gr1 - r_b[mi * 2 + 1] * cells) : 0;
  }

  constexpr size_t MAT_DATA_B = USE_NVFP4 ? (size_t)K_C * 96 : (size_t)K_C * 192;
  constexpr size_t MAT_SF_B = USE_NVFP4 ? (size_t)K_C * 12 : (size_t)K_C * 6;
  constexpr size_t ROW_DATA_B = USE_NVFP4 ? 96 : 192;
  constexpr size_t ROW_SF_B = USE_NVFP4 ? 12 : 6;

  const uint8_t* w_ptrs_d[9] = {
    w_qkv_data_l + 0 * 64 * ROW_DATA_B,
    w_qkv_data_l + MAT_DATA_B + 0 * 64 * ROW_DATA_B,
    w_qkv_data_l + 2 * MAT_DATA_B + 0 * 64 * ROW_DATA_B,
    w_qkv_data_l + 1 * 64 * ROW_DATA_B,
    w_qkv_data_l + MAT_DATA_B + 1 * 64 * ROW_DATA_B,
    w_qkv_data_l + 2 * MAT_DATA_B + 1 * 64 * ROW_DATA_B,
    w_qkv_data_l + 2 * 64 * ROW_DATA_B,
    w_qkv_data_l + MAT_DATA_B + 2 * 64 * ROW_DATA_B,
    w_qkv_data_l + 2 * MAT_DATA_B + 2 * 64 * ROW_DATA_B,
  };
  const uint8_t* w_ptrs_sf[9] = {
    w_qkv_sf_l + 0 * 64 * ROW_SF_B,
    w_qkv_sf_l + MAT_SF_B + 0 * 64 * ROW_SF_B,
    w_qkv_sf_l + 2 * MAT_SF_B + 0 * 64 * ROW_SF_B,
    w_qkv_sf_l + 1 * 64 * ROW_SF_B,
    w_qkv_sf_l + MAT_SF_B + 1 * 64 * ROW_SF_B,
    w_qkv_sf_l + 2 * MAT_SF_B + 1 * 64 * ROW_SF_B,
    w_qkv_sf_l + 2 * 64 * ROW_SF_B,
    w_qkv_sf_l + MAT_SF_B + 2 * 64 * ROW_SF_B,
    w_qkv_sf_l + 2 * MAT_SF_B + 2 * 64 * ROW_SF_B,
  };

  const float* sq_out = P.w_qkv_outer + (size_t)layer * 3 * K_C;
  const float* sk_out = sq_out + K_C;
  const float* sv_out = sk_out + K_C;
  const float* qkn = P.qk_norm_sb + (size_t)layer * 4 * K_D;
  const float* rope_l = P.rope_cs + (size_t)layer * K_H * cells * 32;
  const float* fp8_sc = P.qkv_fp8_scales + (size_t)layer * 14;
  const float q_fp8_sc = fp8_sc[0], k_fp8_sc = fp8_sc[1];

  const size_t qkv_plane = (size_t)chunk_boards * K_H * s_pad32 * K_D;
  uint8_t* Q_buf = P.sc_qkv;
  uint8_t* K_buf = Q_buf + qkv_plane;
  uint8_t* V_buf = K_buf + qkv_plane;

  // Four lanes own one 32-byte head row in the MMA accumulator layout.
  // Transpose their 4x4 FP8 pairs in registers, then write a single sector.
  auto store_head_row = [&](uint8_t* dst, bool valid, const uint32_t (&pairs)[4]) {
    const uint32_t a = pairs[0] | pairs[1] << 16;
    const uint32_t b = pairs[2] | pairs[3] << 16;
    const uint32_t selector = (qtid & 1) ? 0x3276u : 0x5410u;
    const uint32_t left = __byte_perm(a, __shfl_xor_sync(0xffffffffu, a, 1), selector);
    const uint32_t right = __byte_perm(b, __shfl_xor_sync(0xffffffffu, b, 1), selector);
    const uint32_t other = __shfl_xor_sync(0xffffffffu, (qtid & 2) ? left : right, 2);
    if (valid) reinterpret_cast<uint2*>(dst)[qtid] =
        (qtid & 2) ? make_uint2(other, right) : make_uint2(left, other);
  };

  auto epilogue_qk = [&](const float (&acc)[2][4][4], const float* w_out_ptr, const float* qkn_s,
                         const float* qkn_b, const float* rope_h, float fp8_s, int h, uint8_t* dst_buf) {
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      float2 v0[4], v1[4];
      float sq0 = 0.f, sq1 = 0.f;
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        const int col = wn * 32 + nj * 8 + c_in_n8;
        const float s0 = USE_NVFP4 ? (NVFP4_OUTER_X * w_out_ptr[col]) : 1.0f;
        const float s1 = USE_NVFP4 ? (NVFP4_OUTER_X * w_out_ptr[col + 1]) : 1.0f;
        v0[nj] = make_float2(acc[mi][nj][0] * s0, acc[mi][nj][1] * s1);
        v1[nj] = make_float2(acc[mi][nj][2] * s0, acc[mi][nj][3] * s1);
        sq0 = fmaf(v0[nj].x, v0[nj].x, fmaf(v0[nj].y, v0[nj].y, sq0));
        sq1 = fmaf(v1[nj].x, v1[nj].x, fmaf(v1[nj].y, v1[nj].y, sq1));
      }
      sq0 += __shfl_xor_sync(0xffffffffu, sq0, 1);
      sq0 += __shfl_xor_sync(0xffffffffu, sq0, 2);
      sq1 += __shfl_xor_sync(0xffffffffu, sq1, 1);
      sq1 += __shfl_xor_sync(0xffffffffu, sq1, 2);
      const float rstd0 = rsqrtf(sq0 * (1.0f / K_D) + K_RMS_EPS);
      const float rstd1 = rsqrtf(sq1 * (1.0f / K_D) + K_RMS_EPS);
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        const int d = nj * 8 + c_in_n8;
        const float ns0 = qkn_s[d], ns1 = qkn_s[d + 1];
        const float nb0 = qkn_b[d], nb1 = qkn_b[d + 1];
        v0[nj].x = fmaf(v0[nj].x * rstd0, ns0, nb0);
        v0[nj].y = fmaf(v0[nj].y * rstd0, ns1, nb1);
        v1[nj].x = fmaf(v1[nj].x * rstd1, ns0, nb0);
        v1[nj].y = fmaf(v1[nj].y * rstd1, ns1, nb1);
      }
      const int idx0 = mi * 2 + 0, idx1 = mi * 2 + 1;
      auto coefficient = [&](int cell, int pair) {
        // Shared tiles XOR consecutive 16-byte chunks by row so each
        // four-lane group can read its own position without bank collisions.
        const int index = STAGE_ROPE ? (((pair >> 1) ^ (cell & 7)) * 2 + (pair & 1)) : pair;
        return reinterpret_cast<const float2*>(rope_h + cell * 32)[index];
      };
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int d_lo = p * 8 + c_in_n8;
        const float2 cs0e = coefficient(r_c[idx0], d_lo), cs0o = coefficient(r_c[idx0], d_lo + 1);
        const float2 cs1e = coefficient(r_c[idx1], d_lo), cs1o = coefficient(r_c[idx1], d_lo + 1);
        float a, b;
        a = v0[p].x; b = v0[p + 2].x;
        v0[p].x = fmaf(a, cs0e.x, -b * cs0e.y); v0[p + 2].x = fmaf(a, cs0e.y, b * cs0e.x);
        a = v0[p].y; b = v0[p + 2].y;
        v0[p].y = fmaf(a, cs0o.x, -b * cs0o.y); v0[p + 2].y = fmaf(a, cs0o.y, b * cs0o.x);
        a = v1[p].x; b = v1[p + 2].x;
        v1[p].x = fmaf(a, cs1e.x, -b * cs1e.y); v1[p + 2].x = fmaf(a, cs1e.y, b * cs1e.x);
        a = v1[p].y; b = v1[p + 2].y;
        v1[p].y = fmaf(a, cs1o.x, -b * cs1o.y); v1[p + 2].y = fmaf(a, cs1o.y, b * cs1o.x);
      }
      uint8_t* dst0 = dst_buf + ((size_t)(r_b[idx0] * K_H + h) * s_pad32 + r_c[idx0]) * K_D;
      uint8_t* dst1 = dst_buf + ((size_t)(r_b[idx1] * K_H + h) * s_pad32 + r_c[idx1]) * K_D;
      uint32_t p0[4], p1[4];
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        p0[nj] = pack_e4m3x2(v0[nj].x * fp8_s, v0[nj].y * fp8_s);
        p1[nj] = pack_e4m3x2(v1[nj].x * fp8_s, v1[nj].y * fp8_s);
      }
      store_head_row(dst0, r_ok[idx0], p0);
      store_head_row(dst1, r_ok[idx1], p1);
    }
  };

  auto epilogue_v = [&](const float (&acc)[2][4][4], const float* w_out_ptr, float v_sc, int h) {
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int idx0 = mi * 2 + 0, idx1 = mi * 2 + 1;
      uint8_t* vdst0 = V_buf + ((size_t)(r_b[idx0] * K_H + h) * s_pad32 + r_c[idx0]) * K_D;
      uint8_t* vdst1 = V_buf + ((size_t)(r_b[idx1] * K_H + h) * s_pad32 + r_c[idx1]) * K_D;
      uint32_t p0[4], p1[4];
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        const int col = wn * 32 + nj * 8 + c_in_n8;
        const float s0 = (USE_NVFP4 ? (NVFP4_OUTER_X * w_out_ptr[col]) : 1.0f) * v_sc;
        const float s1 = (USE_NVFP4 ? (NVFP4_OUTER_X * w_out_ptr[col + 1]) : 1.0f) * v_sc;
        p0[nj] = pack_e4m3x2(acc[mi][nj][0] * s0, acc[mi][nj][1] * s1);
        p1[nj] = pack_e4m3x2(acc[mi][nj][2] * s0, acc[mi][nj][3] * s1);
      }
      store_head_row(vdst0, r_ok[idx0], p0);
      store_head_row(vdst1, r_ok[idx1], p1);
    }
  };

  if constexpr (USE_NVFP4) {
    // Full-K 192-elem double-buffered pipeline across all 9 Q/K/V slices
    // The nine Q/K/V slices alternate between two shared-memory buffers.
    float* rope_stage = reinterpret_cast<float*>(smem + K_QKV_FP4_SMEM);
    auto stage_rope_pair = [&](int head_pair) {
      if constexpr (STAGE_ROPE) {
        const uint32_t dst = smem_u32(rope_stage);
        for (int i = tid; i < 2 * cells * 8; i += 256) {
          const int row = i >> 3, cell = row < cells ? row : row - cells;
          const int swizzled = row * 8 + ((i & 7) ^ (cell & 7));
          cp_async16(dst + swizzled * 16, rope_l + (size_t)head_pair * 2 * cells * 32 + i * 4, true);
        }
      }
    };
    stage_rope_pair(0);
    prefetch_nvfp4_w_full192<64>(wd_u32, w_sf_u32, w_ptrs_d[0], w_ptrs_sf[0], tid);
    cp_async_commit();
    for (int step = 0; step < 9; ++step) {
      cp_async_wait<0>();
      __syncthreads();
      if (step + 1 < 9) {
        prefetch_nvfp4_w_full192<64>(
            wd_u32 + (uint32_t)(((step + 1) & 1) * 6144),
            w_sf_u32 + ((step + 1) & 1) * 192,
            w_ptrs_d[step + 1], w_ptrs_sf[step + 1], tid);
        // During V, the current pair has finished both RoPE epilogues.
        // Prefetch the next pair alongside its weights into the same tile.
        if ((step + 1) % 3 == 0) stage_rope_pair((step + 1) / 3);
        cp_async_commit();
      }
      const uint32_t b_base = wd_u32 + (uint32_t)((step & 1) * 6144);
      const uint32_t* sf_base = w_sf_u32 + (step & 1) * 192;
      float acc[2][4][4] = {};
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        const uint32_t a_tile = act_u32 + (uint32_t)(kk * K_BM128 * 32);
        const uint32_t b_tile = b_base + (uint32_t)(kk * 2048);
        uint32_t b[2][4];
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          const int brow = wn * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3);
          ldmatrix_x4(b[np], b_tile + swz32(brow, (lane >> 3) & 1));
        }
        const uint32_t sfb = sf_base[kk * 64 + wn * 32 + qtid * 8 + gid];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          uint32_t a[4];
          ldmatrix_x4(a, a_tile + swz32(wm * 32 + mi * 16 + (lane & 15), lane >> 4));
          const uint32_t sfa = act_sf_u32[kk * K_BM128 + wm * 32 + mi * 16 + (qtid & 1) * 8 + gid];
#pragma unroll
          for (int nj = 0; nj < 4; ++nj) {
            mma_nvfp4(acc[mi][nj], a, b[nj >> 1][(nj & 1) * 2], b[nj >> 1][(nj & 1) * 2 + 1], sfa, sfb, (uint16_t)nj);
          }
        }
      }
      const int hp = step / 3;
      const int kind = step - hp * 3;
      const int h = hp * 2 + wn;
      const float* rope_h = STAGE_ROPE ? rope_stage + (size_t)wn * cells * 32 : rope_l + (size_t)h * cells * 32;
      if (kind == 0) epilogue_qk(acc, sq_out + hp * 64, qkn, qkn + K_D, rope_h, q_fp8_sc, h, Q_buf);
      else if (kind == 1) epilogue_qk(acc, sk_out + hp * 64, qkn + 2 * K_D, qkn + 3 * K_D, rope_h, k_fp8_sc, h, K_buf);
      else epilogue_v(acc, sv_out + hp * 64, fp8_sc[2 + h], h);
    }
  } else {
    // MXFP8: 3-stage pipeline across 6 K-steps of 32
    const uint32_t sfa0[2] = {
      act_sf_u32[wm * 32 + 0 + (qtid & 1) * 8 + gid],
      act_sf_u32[wm * 32 + 16 + (qtid & 1) * 8 + gid],
    };
    const uint32_t sfa1[2] = {
      act_sf_u32[K_BM128 + wm * 32 + 0 + (qtid & 1) * 8 + gid],
      act_sf_u32[K_BM128 + wm * 32 + 16 + (qtid & 1) * 8 + gid],
    };
    for (int step = 0; step < 9; ++step) {
      const uint8_t* wd = w_ptrs_d[step];
      const uint8_t* wsf = w_ptrs_sf[step];
      auto load_wk = [&](int st, int kk) {
        if (tid < 128) {
          const int row = tid >> 1, ch16 = tid & 1;
          cp_async16(wd_u32 + (uint32_t)((st % 3) * 2048 + swz32(row, ch16)),
                     wd + (size_t)row * 192 + kk * 32 + ch16 * 16, true);
        } else if (tid < 192) {
          const int row = tid - 128;
          w_sf_u32[(st % 3) * 64 + row] = (uint32_t)wsf[(size_t)row * 6 + kk];
        }
      };
      float acc[2][4][4] = {};
      load_wk(0, 0); cp_async_commit();
      load_wk(1, 1); cp_async_commit();
#pragma unroll
      for (int kk = 0; kk < 6; ++kk) {
        if (kk + 2 < 6) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();
        if (kk + 2 < 6) { load_wk(kk + 2, kk + 2); cp_async_commit(); }
        const uint32_t b_tile = wd_u32 + (uint32_t)((kk % 3) * 2048);
        const uint32_t a_tile = act_u32 + (uint32_t)(kk * K_BM128 * 32);
        const uint32_t sfb = w_sf_u32[(kk % 3) * 64 + wn * 32 + qtid * 8 + gid];
        const uint16_t bid_a = (uint16_t)(kk & 3);
        uint32_t b[2][4];
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          const int brow = wn * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3);
          ldmatrix_x4(b[np], b_tile + swz32(brow, (lane >> 3) & 1));
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          uint32_t a[4];
          ldmatrix_x4(a, a_tile + swz32(wm * 32 + mi * 16 + (lane & 15), lane >> 4));
          const uint32_t sfa = (kk < 4) ? sfa0[mi] : sfa1[mi];
#pragma unroll
          for (int nj = 0; nj < 4; ++nj) {
            mma_mxfp8(acc[mi][nj], a, b[nj >> 1][(nj & 1) * 2], b[nj >> 1][(nj & 1) * 2 + 1],
                      sfa, sfb, bid_a, 0, 0, (uint16_t)nj);
          }
        }
      }
      __syncthreads();
      const int hp = step / 3;
      const int kind = step - hp * 3;
      const int h = hp * 2 + wn;
      const float* rope_h = rope_l + (size_t)h * cells * 32;
      if (kind == 0) epilogue_qk(acc, sq_out + hp * 64, qkn, qkn + K_D, rope_h, q_fp8_sc, h, Q_buf);
      else if (kind == 1) epilogue_qk(acc, sk_out + hp * 64, qkn + 2 * K_D, qkn + 3 * K_D, rope_h, k_fp8_sc, h, K_buf);
      else epilogue_v(acc, sv_out + hp * 64, fp8_sc[2 + h], h);
    }
  }
}

// ============================================================================
// KERNEL 3: Two warps per attention head cooperate on loading K and V.
// ============================================================================
__host__ __device__ inline int sm120_attn_smem_bytes(int s_pad32) {
  // Per head: k_smem (s_pad32*32) + v_smem (s_pad32*32) + 2*q_tile (1024 B)
  // Go 9x9 (s_pad32=96): 6 * (3072 + 3072 + 1024) = 43,008 B
  return K_H * (2 * s_pad32 * K_D + 32 * K_D);
}

template <bool OUT_NVFP4, bool USE_46>
__global__ void __launch_bounds__(384, 2) sm120_flash_attn_fp8_kernel(
    const __grid_constant__ KataTfSm120Params P, int layer, int b0, int chunk_boards) {
  const int active = P.d_boards ? *P.d_boards : P.max_boards;
  if (b0 >= active) return;
  const int cur_boards = min(chunk_boards, active - b0);
  const int b_loc = blockIdx.x;
  if (b_loc >= cur_boards) return;

  const int warp = threadIdx.x >> 5;  // 0..11
  const int h = warp >> 1;            // 0..5 (2 warps per head!)
  const int wh = warp & 1;            // 0 or 1
  const int lane = threadIdx.x & 31;
  const int gid = lane >> 2;
  const int qtid = lane & 3;
  const int c_in_n8 = qtid * 2;
  const int cells = P.cells;
  const int s_pad32 = P.s_pad32;

  extern __shared__ __align__(128) char smem[];
  const int per_h = 2 * s_pad32 * K_D + 32 * K_D;
  uint8_t* k_smem = reinterpret_cast<uint8_t*>(smem) + h * per_h;
  uint8_t* v_smem = k_smem + s_pad32 * K_D;
  uint8_t* q_smem = v_smem + s_pad32 * K_D + wh * (16 * K_D);

  const uint32_t k_u32 = smem_u32(k_smem);
  const uint32_t v_u32 = smem_u32(v_smem);
  const uint32_t q_u32 = smem_u32(q_smem);

  const size_t qkv_plane = (size_t)chunk_boards * K_H * s_pad32 * K_D;
  const size_t bh_off = (size_t)(b_loc * K_H + h) * s_pad32 * K_D;
  const uint8_t* Q_h = P.sc_qkv + bh_off;
  const uint8_t* K_h = P.sc_qkv + qkv_plane + bh_off;
  const uint8_t* V_h = P.sc_qkv + 2 * qkv_plane + bh_off;

  const float* fp8_sc = P.qkv_fp8_scales + (size_t)layer * 14;
  const float s_unscale = K_INV_SQRT_D_LOG2E / (fp8_sc[0] * fp8_sc[1]);
  const float inv_v_sc = fp8_sc[8 + h];

  // Cooperative 2-warp K_h load (half the work per warp!)
  for (int row_base = wh * 16; row_base < s_pad32; row_base += 32) {
    const int r = row_base + (lane >> 1);
    const int ch16 = lane & 1;
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (r < cells) val = *reinterpret_cast<const uint4*>(K_h + r * K_D + ch16 * 16);
    *reinterpret_cast<uint4*>(k_smem + swz32(r, ch16)) = val;
  }

  // Cooperative 2-warp V_h load + FA3 zero-shuffle permutation
  for (int k = wh; k < s_pad32; k += 2) {
    const uint8_t v_val = (k < cells) ? V_h[k * K_D + lane] : 0u;
    const int t32 = k >> 5;
    const int kp = v_key_perm32(k & 31);
    const int sw_ch = (kp >> 4) ^ ((lane >> 2) & 1);
    v_smem[t32 * 1024 + lane * 32 + (sw_ch << 4) + (kp & 15)] = v_val;
  }
  __syncthreads();  // 1 single barrier for the entire FlashAttn kernel

  // Each of the 2 warps handles half the Q tiles (stride 32)
  for (int q0 = wh * 16; q0 < cells; q0 += 32) {
    {
      const int r = lane >> 1, ch16 = lane & 1;
      uint4 qv = make_uint4(0u, 0u, 0u, 0u);
      if (q0 + r < cells) qv = *reinterpret_cast<const uint4*>(Q_h + (q0 + r) * K_D + ch16 * 16);
      *reinterpret_cast<uint4*>(q_smem + swz32(r, ch16)) = qv;
    }
    __syncwarp();
    uint32_t qa[4];
    ldmatrix_x4(qa, q_u32 + swz32(lane & 15, lane >> 4));
    // Every lane must finish reading Q before the next tile reuses its storage.
    __syncwarp();

    float m0 = -1e30f, m1 = -1e30f, d0 = 0.f, d1 = 0.f;
    float aacc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};

    for (int t0 = 0; t0 < s_pad32; t0 += 32) {
      uint32_t kb0[4], kb1[4];
      const int kb_row0 = t0 + (lane & 7) + ((lane >> 4) << 3);
      const int kb_ch = (lane >> 3) & 1;
      ldmatrix_x4(kb0, k_u32 + swz32(kb_row0, kb_ch));
      ldmatrix_x4(kb1, k_u32 + swz32(kb_row0 + 16, kb_ch));

      float s0[4] = {0,0,0,0}, s1[4] = {0,0,0,0}, s2[4] = {0,0,0,0}, s3[4] = {0,0,0,0};
      mma_fp8_fast(s0, qa, kb0[0], kb0[1]);
      mma_fp8_fast(s1, qa, kb0[2], kb0[3]);
      mma_fp8_fast(s2, qa, kb1[0], kb1[1]);
      mma_fp8_fast(s3, qa, kb1[2], kb1[3]);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        s0[e] *= s_unscale; s1[e] *= s_unscale;
        s2[e] *= s_unscale; s3[e] *= s_unscale;
      }
      if (t0 + 32 > cells) {
        const int k0 = t0 + c_in_n8;
        if (k0 >= cells)      { s0[0] = -1e30f; s0[2] = -1e30f; }
        if (k0 + 1 >= cells)  { s0[1] = -1e30f; s0[3] = -1e30f; }
        if (k0 + 8 >= cells)  { s1[0] = -1e30f; s1[2] = -1e30f; }
        if (k0 + 9 >= cells)  { s1[1] = -1e30f; s1[3] = -1e30f; }
        if (k0 + 16 >= cells) { s2[0] = -1e30f; s2[2] = -1e30f; }
        if (k0 + 17 >= cells) { s2[1] = -1e30f; s2[3] = -1e30f; }
        if (k0 + 24 >= cells) { s3[0] = -1e30f; s3[2] = -1e30f; }
        if (k0 + 25 >= cells) { s3[1] = -1e30f; s3[3] = -1e30f; }
      }

      float rm0 = fmaxf(fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1])),
                        fmaxf(fmaxf(s2[0], s2[1]), fmaxf(s3[0], s3[1])));
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
      float rm1 = fmaxf(fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3])),
                        fmaxf(fmaxf(s2[2], s2[3]), fmaxf(s3[2], s3[3])));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

      const float mn0 = fmaxf(m0, rm0), mn1 = fmaxf(m1, rm1);
      const float a0 = exp2f(m0 - mn0), a1 = exp2f(m1 - mn1);
      const float b0_s = 8.0f - mn0, b1_s = 8.0f - mn1;
      const float p00 = exp2f(s0[0] + b0_s), p01 = exp2f(s0[1] + b0_s);
      const float p10 = exp2f(s1[0] + b0_s), p11 = exp2f(s1[1] + b0_s);
      const float p20 = exp2f(s2[0] + b0_s), p21 = exp2f(s2[1] + b0_s);
      const float p30 = exp2f(s3[0] + b0_s), p31 = exp2f(s3[1] + b0_s);
      const float p02 = exp2f(s0[2] + b1_s), p03 = exp2f(s0[3] + b1_s);
      const float p12 = exp2f(s1[2] + b1_s), p13 = exp2f(s1[3] + b1_s);
      const float p22 = exp2f(s2[2] + b1_s), p23 = exp2f(s2[3] + b1_s);
      const float p32 = exp2f(s3[2] + b1_s), p33 = exp2f(s3[3] + b1_s);

      float rs0 = ((p00 + p01) + (p10 + p11)) + ((p20 + p21) + (p30 + p31));
      rs0 += __shfl_xor_sync(0xffffffffu, rs0, 1);
      rs0 += __shfl_xor_sync(0xffffffffu, rs0, 2);
      float rs1 = ((p02 + p03) + (p12 + p13)) + ((p22 + p23) + (p32 + p33));
      rs1 += __shfl_xor_sync(0xffffffffu, rs1, 1);
      rs1 += __shfl_xor_sync(0xffffffffu, rs1, 2);

      d0 = fmaf(d0, a0, rs0); d1 = fmaf(d1, a1, rs1);
      m0 = mn0; m1 = mn1;
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        aacc[nj][0] *= a0; aacc[nj][1] *= a0;
        aacc[nj][2] *= a1; aacc[nj][3] *= a1;
      }
      uint32_t p_reg[4];
      p_reg[0] = pack_e4m3x4(p00, p01, p10, p11);
      p_reg[1] = pack_e4m3x4(p02, p03, p12, p13);
      p_reg[2] = pack_e4m3x4(p20, p21, p30, p31);
      p_reg[3] = pack_e4m3x4(p22, p23, p32, p33);

      const uint32_t vt_tile = v_u32 + (uint32_t)((t0 >> 5) * 1024);
      const int vd0 = (lane & 7) + ((lane >> 4) << 3);
      const int v_ch = (lane >> 3) & 1;
      uint32_t vb0[4], vb1[4];
      ldmatrix_x4(vb0, vt_tile + swz32(vd0, v_ch));
      ldmatrix_x4(vb1, vt_tile + swz32(16 + vd0, v_ch));

      mma_fp8_fast(aacc[0], p_reg, vb0[0], vb0[1]);
      mma_fp8_fast(aacc[1], p_reg, vb0[2], vb0[3]);
      mma_fp8_fast(aacc[2], p_reg, vb1[0], vb1[1]);
      mma_fp8_fast(aacc[3], p_reg, vb1[2], vb1[3]);
    }

    const float inv_d0 = inv_v_sc / d0;
    const float inv_d1 = inv_v_sc / d1;
    const int r0 = q0 + gid;
    const int r1 = r0 + 8;
    const int g_r0 = b_loc * cells + r0;
    const int g_r1 = b_loc * cells + r1;

    if constexpr (OUT_NVFP4) {
      auto write_nvfp4_row = [&](int r_cell, int g_r, int half_idx) {
        const float inv_d = (half_idx == 0) ? inv_d0 : inv_d1;
        const int e0 = half_idx * 2, e1 = e0 + 1;
        uint8_t sf0, b00, b01, sf1, b10, b11;
        quant_quad16_nvfp4_mma<USE_46>(
            aacc[0][e0] * inv_d, aacc[0][e1] * inv_d, aacc[1][e0] * inv_d, aacc[1][e1] * inv_d,
            NVFP4_INV_OUTER_X, sf0, b00, b01);
        quant_quad16_nvfp4_mma<USE_46>(
            aacc[2][e0] * inv_d, aacc[2][e1] * inv_d, aacc[3][e0] * inv_d, aacc[3][e1] * inv_d,
            NVFP4_INV_OUTER_X, sf1, b10, b11);
        const int base = lane & ~3;
        const uint32_t w0 = ((uint32_t)__shfl_sync(0xffffffffu, b00, base + 0))
                          | ((uint32_t)__shfl_sync(0xffffffffu, b00, base + 1) << 8)
                          | ((uint32_t)__shfl_sync(0xffffffffu, b00, base + 2) << 16)
                          | ((uint32_t)__shfl_sync(0xffffffffu, b00, base + 3) << 24);
        const uint32_t w1 = ((uint32_t)__shfl_sync(0xffffffffu, b01, base + 0))
                          | ((uint32_t)__shfl_sync(0xffffffffu, b01, base + 1) << 8)
                          | ((uint32_t)__shfl_sync(0xffffffffu, b01, base + 2) << 16)
                          | ((uint32_t)__shfl_sync(0xffffffffu, b01, base + 3) << 24);
        const uint32_t w2 = ((uint32_t)__shfl_sync(0xffffffffu, b10, base + 0))
                          | ((uint32_t)__shfl_sync(0xffffffffu, b10, base + 1) << 8)
                          | ((uint32_t)__shfl_sync(0xffffffffu, b10, base + 2) << 16)
                          | ((uint32_t)__shfl_sync(0xffffffffu, b10, base + 3) << 24);
        const uint32_t w3 = ((uint32_t)__shfl_sync(0xffffffffu, b11, base + 0))
                          | ((uint32_t)__shfl_sync(0xffffffffu, b11, base + 1) << 8)
                          | ((uint32_t)__shfl_sync(0xffffffffu, b11, base + 2) << 16)
                          | ((uint32_t)__shfl_sync(0xffffffffu, b11, base + 3) << 24);
        if (r_cell < cells && qtid == 0) {
          *reinterpret_cast<uint4*>(P.sc_act_data + (size_t)g_r * P.act_stride + h * 16) = make_uint4(w0, w1, w2, w3);
          *reinterpret_cast<uint16_t*>(P.sc_act_sf + (size_t)g_r * P.sf_stride + h * 2) =
              (uint16_t)sf0 | ((uint16_t)sf1 << 8);
        }
      };
      write_nvfp4_row(r0, g_r0, 0);
      write_nvfp4_row(r1, g_r1, 1);
    } else {
      auto write_mxfp8_row = [&](int r_cell, int g_r, int half_idx) {
        const float inv_d = (half_idx == 0) ? inv_d0 : inv_d1;
        const int e0 = half_idx * 2, e1 = e0 + 1;
        float v[8] = {
          aacc[0][e0] * inv_d, aacc[0][e1] * inv_d,
          aacc[1][e0] * inv_d, aacc[1][e1] * inv_d,
          aacc[2][e0] * inv_d, aacc[2][e1] * inv_d,
          aacc[3][e0] * inv_d, aacc[3][e1] * inv_d
        };
        uint8_t sf;
        uint16_t b2[4];
        quant_quad32_mxfp8_mma(v, sf, b2);
        uint8_t* dst = P.sc_act_data + (size_t)g_r * P.act_stride + h * 32;
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          const uint32_t lo = b2[nj];
          const uint32_t hi = __shfl_xor_sync(0xffffffffu, lo, 1);
          if (r_cell < cells && (qtid & 1) == 0) {
            *reinterpret_cast<uint32_t*>(dst + nj * 8 + qtid * 2) = lo | (hi << 16);
          }
        }
        if (r_cell < cells && qtid == 0) P.sc_act_sf[(size_t)g_r * P.sf_stride + h] = sf;
      };
      write_mxfp8_row(r0, g_r0, 0);
      write_mxfp8_row(r1, g_r1, 1);
    }
  }
}

// ============================================================================
// KERNEL 4a: Full-K Pipelined O-proj + Residual Add + FFN RMSNorm -> act_q
// ============================================================================
template <bool IN_NVFP4, bool OUT_NVFP4, bool OUT_46>
__global__ void __launch_bounds__(256, 2) sm120_o_res_norm_kernel(
    const __grid_constant__ KataTfSm120Params P, int layer, int b0, int chunk_boards,
    const uint8_t* __restrict__ w_out_data_l,
    const uint8_t* __restrict__ w_out_sf_l) {
  const int active = P.d_boards ? *P.d_boards : P.max_boards;
  if (b0 >= active) return;
  const int cur_boards = min(chunk_boards, active - b0);
  const int M_chunk = cur_boards * P.cells;
  const int m0 = blockIdx.x * K_BM64;
  if (m0 >= M_chunk) return;

  // SMEM: max(20.25 KB NVFP4 / 19.5 KB MXFP8, 24 KB epilogue) = 24,576 B
  extern __shared__ __align__(128) char smem[];
  constexpr int ACT_DATA_B = IN_NVFP4 ? (3 * K_BM64 * 32) : (6 * K_BM64 * 32);
  constexpr int ACT_SF_U32 = IN_NVFP4 ? (3 * K_BM64) : (2 * K_BM64);
  char* act_smem = smem;
  uint32_t* act_sf_u32 = reinterpret_cast<uint32_t*>(act_smem + ACT_DATA_B);
  char* w_data_smem = reinterpret_cast<char*>(act_sf_u32 + ACT_SF_U32);
  constexpr int W_DATA_TOTAL = IN_NVFP4 ? (2 * 6144) : (3 * 2048);
  uint32_t* w_sf_u32 = reinterpret_cast<uint32_t*>(w_data_smem + W_DATA_TOTAL);

  const uint32_t act_u32 = smem_u32(act_smem);
  const uint32_t wd_u32 = smem_u32(w_data_smem);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;  // 0..3
  const int wn = warp & 1;   // 0..1
  const int gid = lane >> 2;
  const int qtid = lane & 3;
  const int c_in_n8 = qtid * 2;
  const int my_r0 = wm * 16 + gid;
  const int my_r1 = my_r0 + 8;

  load_act_tile_256<K_BM64, IN_NVFP4>(P.sc_act_data, P.sc_act_sf, act_u32, act_sf_u32, m0, M_chunk, tid, P.act_stride, P.sf_stride);

  float oacc[12][4];
#pragma unroll
  for (int i = 0; i < 12; ++i)
#pragma unroll
    for (int e = 0; e < 4; ++e) oacc[i][e] = 0.f;

  if constexpr (IN_NVFP4) {
    // Double-buffer all three full-K slices
    prefetch_nvfp4_w_full192<64>(wd_u32, w_sf_u32, w_out_data_l, w_out_sf_l, tid);
    cp_async_commit();
#pragma unroll
    for (int rc = 0; rc < 3; ++rc) {
      cp_async_wait<0>();
      __syncthreads();
      if (rc + 1 < 3) {
        prefetch_nvfp4_w_full192<64>(
            wd_u32 + (uint32_t)(((rc + 1) & 1) * 6144),
            w_sf_u32 + ((rc + 1) & 1) * 192,
            w_out_data_l + (size_t)((rc + 1) * 64) * 96,
            w_out_sf_l + (size_t)((rc + 1) * 64) * 12, tid);
        cp_async_commit();
      }
      const uint32_t b_base = wd_u32 + (uint32_t)((rc & 1) * 6144);
      const uint32_t* sf_base = w_sf_u32 + (rc & 1) * 192;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        uint32_t a[4];
        ldmatrix_x4(a, act_u32 + (uint32_t)(kk * K_BM64 * 32) + swz32(wm * 16 + (lane & 15), lane >> 4));
        const uint32_t sfa = act_sf_u32[kk * K_BM64 + wm * 16 + (qtid & 1) * 8 + gid];
        const uint32_t b_tile = b_base + (uint32_t)(kk * 2048);
        const uint32_t sfb = sf_base[kk * 64 + wn * 32 + qtid * 8 + gid];
        uint32_t b[2][4];
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          const int brow = wn * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3);
          ldmatrix_x4(b[np], b_tile + swz32(brow, (lane >> 3) & 1));
        }
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          mma_nvfp4(oacc[rc * 4 + nj], a, b[nj >> 1][(nj & 1) * 2], b[nj >> 1][(nj & 1) * 2 + 1],
                    sfa, sfb, (uint16_t)nj);
        }
      }
    }
    __syncthreads();
  } else {
    const uint32_t sfa0 = act_sf_u32[wm * 16 + (qtid & 1) * 8 + gid];
    const uint32_t sfa1 = act_sf_u32[K_BM64 + wm * 16 + (qtid & 1) * 8 + gid];
#pragma unroll
    for (int rc = 0; rc < 3; ++rc) {
      const uint8_t* wd = w_out_data_l + (size_t)(rc * 64) * 192;
      const uint8_t* wsf = w_out_sf_l + (size_t)(rc * 64) * 6;
      auto load_wk = [&](int st, int kk) {
        if (tid < 128) {
          const int row = tid >> 1, ch16 = tid & 1;
          cp_async16(wd_u32 + (uint32_t)((st % 3) * 2048 + swz32(row, ch16)),
                     wd + (size_t)row * 192 + kk * 32 + ch16 * 16, true);
        } else if (tid < 192) {
          const int row = tid - 128;
          w_sf_u32[(st % 3) * 64 + row] = (uint32_t)wsf[(size_t)row * 6 + kk];
        }
      };
      load_wk(0, 0); cp_async_commit();
      load_wk(1, 1); cp_async_commit();
#pragma unroll
      for (int kk = 0; kk < 6; ++kk) {
        if (kk + 2 < 6) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();
        if (kk + 2 < 6) { load_wk(kk + 2, kk + 2); cp_async_commit(); }
        const uint32_t b_tile = wd_u32 + (uint32_t)((kk % 3) * 2048);
        const uint32_t a_tile = act_u32 + (uint32_t)(kk * K_BM64 * 32);
        const uint32_t sfa = (kk < 4) ? sfa0 : sfa1;
        const uint16_t bid_a = (uint16_t)(kk & 3);
        const uint32_t sfb = w_sf_u32[(kk % 3) * 64 + wn * 32 + qtid * 8 + gid];
        uint32_t a[4];
        ldmatrix_x4(a, a_tile + swz32(wm * 16 + (lane & 15), lane >> 4));
        uint32_t b[2][4];
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          const int brow = wn * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3);
          ldmatrix_x4(b[np], b_tile + swz32(brow, (lane >> 3) & 1));
        }
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          mma_mxfp8(oacc[rc * 4 + nj], a, b[nj >> 1][(nj & 1) * 2], b[nj >> 1][(nj & 1) * 2 + 1],
                    sfa, sfb, bid_a, 0, 0, (uint16_t)nj);
        }
      }
      __syncthreads();
    }
  }

  const float* wo_out = P.w_out_outer + (size_t)layer * K_C;
  __nv_bfloat162* st2 = reinterpret_cast<__nv_bfloat162*>(smem);
#pragma unroll
  for (int rc = 0; rc < 3; ++rc) {
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
      const int idx = rc * 4 + nj;
      const int col = rc * 64 + wn * 32 + nj * 8 + c_in_n8;
      const int p32 = (col >> 1) & 31;
      const float s0 = IN_NVFP4 ? (NVFP4_OUTER_X * wo_out[col]) : 1.0f;
      const float s1 = IN_NVFP4 ? (NVFP4_OUTER_X * wo_out[col + 1]) : 1.0f;
      st2[(my_r0 * 3 + rc) * 32 + (p32 ^ ((my_r0 & 7) << 2))] =
          __floats2bfloat162_rn(oacc[idx][0] * s0, oacc[idx][1] * s1);
      st2[(my_r1 * 3 + rc) * 32 + (p32 ^ ((my_r1 & 7) << 2))] =
          __floats2bfloat162_rn(oacc[idx][2] * s0, oacc[idx][3] * s1);
    }
  }
  __syncthreads();

  const float2* nsb2 = reinterpret_cast<const float2*>(P.ffn_norm_sb + (size_t)layer * 2 * K_C);
  float2 ns[3], nb[3];
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    ns[j] = nsb2[j * 32 + lane];
    nb[j] = nsb2[K_C2 + j * 32 + lane];
  }
  const int rows_here = min(K_BM64, M_chunk - m0);
  for (int r = warp; r < rows_here; r += 8) {
    const int g_row = m0 + r;
    __nv_bfloat162* xp = reinterpret_cast<__nv_bfloat162*>(P.sc_x + (size_t)g_row * K_C);
    float2 xv[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const float2 cur = __bfloat1622float2(xp[j * 32 + lane]);
      const float2 add = __bfloat1622float2(st2[(r * 3 + j) * 32 + (lane ^ ((r & 7) << 2))]);
      const __nv_bfloat162 nxt = __floats2bfloat162_rn(cur.x + add.x, cur.y + add.y);
      xp[j * 32 + lane] = nxt;
      xv[j] = __bfloat1622float2(nxt);
    }
    warp_norm_quant_192<OUT_NVFP4, OUT_46>(xv, ns, nb, g_row, lane, P.sc_act_data, P.sc_act_sf, P.act_stride, P.sf_stride);
  }
}

// ============================================================================
// KERNEL 4b: SwiGLU FFN, residual, and next normalization
// W_down[cc] (6.75 KB) prefetches behind GU[cc]+SwiGLU; W_gu[cc+1] (13.5 KB) behind Down[cc]
// ============================================================================
template <bool FFN_NVFP4, bool FFN_46, bool NEXT_NVFP4, bool NEXT_46, bool IS_LAST>
__global__ void __launch_bounds__(256, 2) sm120_ffn_res_norm_kernel(
    const __grid_constant__ KataTfSm120Params P, int layer, int b0, int chunk_boards,
    const uint8_t* __restrict__ w_gu_data_l,
    const uint8_t* __restrict__ w_gu_sf_l,
    const uint8_t* __restrict__ w_down_data_l,
    const uint8_t* __restrict__ w_down_sf_l) {
  const int active = P.d_boards ? *P.d_boards : P.max_boards;
  if (b0 >= active) return;
  const int cur_boards = min(chunk_boards, active - b0);
  const int M_chunk = cur_boards * P.cells;
  const int m0 = blockIdx.x * K_BM64;
  if (m0 >= M_chunk) return;

  // SMEM:
  //   NVFP4: act(6K)+act_sf(0.75K) + sub(2K)+sub_sf(0.25K) + w_gu_full(12K+1.5K) + w_dn_full(6K+0.75K) = 29.25 KB
  //   MXFP8: act(12K)+act_sf(0.5K) + sub(4K)+sub_sf(0.25K) + w_stage(8K+1K) = 25.75 KB
  //   Epilogue: x_stage(24 KB)
  extern __shared__ __align__(128) char smem[];
  constexpr int ACT_DATA_B = FFN_NVFP4 ? (3 * K_BM64 * 32) : (6 * K_BM64 * 32);
  constexpr int ACT_SF_U32 = FFN_NVFP4 ? (3 * K_BM64) : (2 * K_BM64);
  constexpr int SUB_DATA_B = FFN_NVFP4 ? (K_BM64 * 32) : (2 * K_BM64 * 32);
  char* act_smem = smem;
  uint32_t* act_sf_u32 = reinterpret_cast<uint32_t*>(act_smem + ACT_DATA_B);
  char* sub_smem = reinterpret_cast<char*>(act_sf_u32 + ACT_SF_U32);
  uint32_t* sub_sf_u32 = reinterpret_cast<uint32_t*>(sub_smem + SUB_DATA_B);  // 64 u32 = 256 B
  char* w_buf = reinterpret_cast<char*>(sub_sf_u32 + K_BM64);

  // NVFP4 buffers: w_gu_data(12,288) + w_gu_sf(1,536) + w_dn_data(6,144) + w_dn_sf(768)
  char* w_gu_d_sm = w_buf;
  uint32_t* w_gu_sf_sm = reinterpret_cast<uint32_t*>(w_gu_d_sm + 12288);
  char* w_dn_d_sm = reinterpret_cast<char*>(w_gu_sf_sm + 384);
  uint32_t* w_dn_sf_sm = reinterpret_cast<uint32_t*>(w_dn_d_sm + 6144);

  // MXFP8 buffers: w_stage(8,192) + w_sf(1,024)
  char* w_mx_stage = w_buf;
  uint32_t* w_mx_sf = reinterpret_cast<uint32_t*>(w_mx_stage + 8192);

  const uint32_t act_u32 = smem_u32(act_smem);
  const uint32_t sub_u32 = smem_u32(sub_smem);
  const uint32_t wgu_u32 = smem_u32(w_gu_d_sm);
  const uint32_t wdn_u32 = smem_u32(w_dn_d_sm);
  const uint32_t wmx_u32 = smem_u32(w_mx_stage);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;  // 0..3
  const int wn = warp & 1;   // 0..1
  const int gid = lane >> 2;
  const int qtid = lane & 3;
  const int c_in_n8 = qtid * 2;
  const int my_r0 = wm * 16 + gid;
  const int my_r1 = my_r0 + 8;

  load_act_tile_256<K_BM64, FFN_NVFP4>(P.sc_act_data, P.sc_act_sf, act_u32, act_sf_u32, m0, M_chunk, tid, P.act_stride, P.sf_stride);

  const int FFN = P.FFN;
  const int n_chunks = FFN >> 6;
  const float* sgu_l = P.w_gu_outer + (size_t)layer * (2 * FFN);
  const float* sd_l = P.w_down_outer + (size_t)layer * K_C;
  const size_t DN_ROW_B = FFN_NVFP4 ? (size_t)(FFN >> 1) : (size_t)FFN;
  const size_t DN_SF_B = FFN_NVFP4 ? (size_t)(FFN >> 4) : (size_t)(FFN >> 5);

  float down_acc[12][4];
#pragma unroll
  for (int i = 0; i < 12; ++i)
#pragma unroll
    for (int e = 0; e < 4; ++e) down_acc[i][e] = 0.f;

  if constexpr (FFN_NVFP4) {
    auto prefetch_wd_full = [&](int cc) {
      // Load ALL 192 rows x 32 B of W_down[:, cc*64 : cc*64+64] = 384 cp_async16 + 192 u32 scales
#pragma unroll
      for (int idx = tid; idx < K_C * 2; idx += 256) {
        const int row = idx >> 1, ch16 = idx & 1;
        cp_async16(wdn_u32 + (uint32_t)swz32(row, ch16),
                   w_down_data_l + (size_t)row * DN_ROW_B + cc * 32 + ch16 * 16, true);
      }
      if (tid < K_C) {
        w_dn_sf_sm[tid] = *reinterpret_cast<const uint32_t*>(w_down_sf_l + (size_t)tid * DN_SF_B + cc * 4);
      }
    };

    // Prefetch W_gu[0] (13.5 KB) before loop
    prefetch_nvfp4_w_full192<128>(wgu_u32, w_gu_sf_sm, w_gu_data_l, w_gu_sf_l, tid);
    cp_async_commit();

    for (int cc = 0; cc < n_chunks; ++cc) {
      cp_async_wait<0>();
      __syncthreads();
      // Overlap W_down[cc] (6.75 KB) prefetch behind GU[cc] + SwiGLU + quant
      prefetch_wd_full(cc);
      cp_async_commit();

      // 1. ALL 3 K-steps of Gate & Up back-to-back (24 MMAs, ZERO barriers!)
      float gacc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
      float uacc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        uint32_t a[4];
        ldmatrix_x4(a, act_u32 + (uint32_t)(kk * K_BM64 * 32) + swz32(wm * 16 + (lane & 15), lane >> 4));
        const uint32_t sfa = act_sf_u32[kk * K_BM64 + wm * 16 + (qtid & 1) * 8 + gid];
        const uint32_t b_tile = wgu_u32 + (uint32_t)(kk * 4096);
        const uint32_t sfb_g = w_gu_sf_sm[kk * 128 + wn * 32 + qtid * 8 + gid];
        const uint32_t sfb_u = w_gu_sf_sm[kk * 128 + 64 + wn * 32 + qtid * 8 + gid];
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t bg[4];
          const int brow = wn * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3);
          ldmatrix_x4(bg, b_tile + swz32(brow, (lane >> 3) & 1));
          mma_nvfp4(gacc[np * 2 + 0], a, bg[0], bg[1], sfa, sfb_g, (uint16_t)(np * 2 + 0));
          mma_nvfp4(gacc[np * 2 + 1], a, bg[2], bg[3], sfa, sfb_g, (uint16_t)(np * 2 + 1));
        }
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t bu[4];
          const int brow = 64 + wn * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3);
          ldmatrix_x4(bu, b_tile + swz32(brow, (lane >> 3) & 1));
          mma_nvfp4(uacc[np * 2 + 0], a, bu[0], bu[1], sfa, sfb_u, (uint16_t)(np * 2 + 0));
          mma_nvfp4(uacc[np * 2 + 1], a, bu[2], bu[3], sfa, sfb_u, (uint16_t)(np * 2 + 1));
        }
      }

      // 2. SwiGLU + block-16 NVFP4 quant into sub_smem (while W_down[cc] finishes arriving!)
      const float* sg_c = sgu_l + cc * 128;
      const float* su_c = sg_c + 64;
      float sw0[8], sw1[8];
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        const int col = wn * 32 + nj * 8 + c_in_n8;
        const float wg0 = NVFP4_OUTER_X * sg_c[col], wg1 = NVFP4_OUTER_X * sg_c[col + 1];
        const float wu0 = NVFP4_OUTER_X * su_c[col], wu1 = NVFP4_OUTER_X * su_c[col + 1];
        sw0[2 * nj + 0] = silu_f32(gacc[nj][0] * wg0) * (uacc[nj][0] * wu0);
        sw0[2 * nj + 1] = silu_f32(gacc[nj][1] * wg1) * (uacc[nj][1] * wu1);
        sw1[2 * nj + 0] = silu_f32(gacc[nj][2] * wg0) * (uacc[nj][2] * wu0);
        sw1[2 * nj + 1] = silu_f32(gacc[nj][3] * wg1) * (uacc[nj][3] * wu1);
      }
      auto store_sub_nvfp4 = [&](int r_loc, const float (&sw)[8]) {
        uint8_t sf0, b00, b01, sf1, b10, b11;
        quant_quad16_nvfp4_mma<FFN_46>(sw[0], sw[1], sw[2], sw[3], NVFP4_INV_OUTER_X, sf0, b00, b01);
        quant_quad16_nvfp4_mma<FFN_46>(sw[4], sw[5], sw[6], sw[7], NVFP4_INV_OUTER_X, sf1, b10, b11);
        const int base = lane & ~3;
        const uint32_t w0 = ((uint32_t)__shfl_sync(0xffffffffu, b00, base + 0))
                          | ((uint32_t)__shfl_sync(0xffffffffu, b00, base + 1) << 8)
                          | ((uint32_t)__shfl_sync(0xffffffffu, b00, base + 2) << 16)
                          | ((uint32_t)__shfl_sync(0xffffffffu, b00, base + 3) << 24);
        const uint32_t w1 = ((uint32_t)__shfl_sync(0xffffffffu, b01, base + 0))
                          | ((uint32_t)__shfl_sync(0xffffffffu, b01, base + 1) << 8)
                          | ((uint32_t)__shfl_sync(0xffffffffu, b01, base + 2) << 16)
                          | ((uint32_t)__shfl_sync(0xffffffffu, b01, base + 3) << 24);
        const uint32_t w2 = ((uint32_t)__shfl_sync(0xffffffffu, b10, base + 0))
                          | ((uint32_t)__shfl_sync(0xffffffffu, b10, base + 1) << 8)
                          | ((uint32_t)__shfl_sync(0xffffffffu, b10, base + 2) << 16)
                          | ((uint32_t)__shfl_sync(0xffffffffu, b10, base + 3) << 24);
        const uint32_t w3 = ((uint32_t)__shfl_sync(0xffffffffu, b11, base + 0))
                          | ((uint32_t)__shfl_sync(0xffffffffu, b11, base + 1) << 8)
                          | ((uint32_t)__shfl_sync(0xffffffffu, b11, base + 2) << 16)
                          | ((uint32_t)__shfl_sync(0xffffffffu, b11, base + 3) << 24);
        if (qtid == 0) {
          *reinterpret_cast<uint4*>(sub_smem + swz32(r_loc, wn)) = make_uint4(w0, w1, w2, w3);
          *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(sub_sf_u32) + r_loc * 4 + wn * 2) =
              (uint16_t)sf0 | ((uint16_t)sf1 << 8);
        }
      };
      store_sub_nvfp4(my_r0, sw0);
      store_sub_nvfp4(my_r1, sw1);

      // Wait for W_down[cc] + sync sub_smem, then IMMEDIATELY prefetch W_gu[cc+1] behind Down[cc]
      cp_async_wait<0>();
      __syncthreads();
      if (cc + 1 < n_chunks) {
        prefetch_nvfp4_w_full192<128>(
            wgu_u32, w_gu_sf_sm,
            w_gu_data_l + (size_t)((cc + 1) * 128) * 96,
            w_gu_sf_l + (size_t)((cc + 1) * 128) * 12, tid);
        cp_async_commit();
      }

      // 3. ALL rc = 0..2 of W_down[cc] back-to-back (12 MMAs, ZERO barriers!)
      uint32_t a[4];
      ldmatrix_x4(a, sub_u32 + swz32(wm * 16 + (lane & 15), lane >> 4));
      const uint32_t sfa = sub_sf_u32[wm * 16 + (qtid & 1) * 8 + gid];
#pragma unroll
      for (int rc = 0; rc < 3; ++rc) {
        const uint32_t sfb = w_dn_sf_sm[rc * 64 + wn * 32 + qtid * 8 + gid];
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t b[4];
          const int brow = rc * 64 + wn * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3);
          ldmatrix_x4(b, wdn_u32 + swz32(brow, (lane >> 3) & 1));
          mma_nvfp4(down_acc[rc * 4 + np * 2 + 0], a, b[0], b[1], sfa, sfb, (uint16_t)(np * 2 + 0));
          mma_nvfp4(down_acc[rc * 4 + np * 2 + 1], a, b[2], b[3], sfa, sfb, (uint16_t)(np * 2 + 1));
        }
      }
    }
    __syncthreads();
  } else {
    // MXFP8 FFN
    const uint32_t sfa0 = act_sf_u32[wm * 16 + (qtid & 1) * 8 + gid];
    const uint32_t sfa1 = act_sf_u32[K_BM64 + wm * 16 + (qtid & 1) * 8 + gid];
    for (int cc = 0; cc < n_chunks; ++cc) {
      float gacc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
      float uacc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
      const uint8_t* wgu_d = w_gu_data_l + (size_t)(cc * 128) * 192;
      const uint8_t* wgu_sf = w_gu_sf_l + (size_t)(cc * 128) * 6;
      auto load_gu = [&](int st, int kk) {
        const int row = tid >> 1, ch16 = tid & 1;
        cp_async16(wmx_u32 + (uint32_t)((st & 1) * 4096 + swz32(row, ch16)),
                   wgu_d + (size_t)row * 192 + kk * 32 + ch16 * 16, true);
        if (tid < 128) w_mx_sf[(st & 1) * 128 + tid] = (uint32_t)wgu_sf[(size_t)tid * 6 + kk];
      };
      load_gu(0, 0);
      cp_async_commit();
#pragma unroll
      for (int kk = 0; kk < 6; ++kk) {
        cp_async_wait<0>();
        __syncthreads();
        if (kk + 1 < 6) { load_gu(kk + 1, kk + 1); cp_async_commit(); }
        const uint32_t b_tile = wmx_u32 + (uint32_t)((kk & 1) * 4096);
        const uint32_t a_tile = act_u32 + (uint32_t)(kk * K_BM64 * 32);
        uint32_t a[4];
        ldmatrix_x4(a, a_tile + swz32(wm * 16 + (lane & 15), lane >> 4));
        const uint32_t sfa = (kk < 4) ? sfa0 : sfa1;
        const uint16_t bid_a = (uint16_t)(kk & 3);
        const uint32_t sfb_g = w_mx_sf[(kk & 1) * 128 + wn * 32 + qtid * 8 + gid];
        const uint32_t sfb_u = w_mx_sf[(kk & 1) * 128 + 64 + wn * 32 + qtid * 8 + gid];
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t bg[4];
          const int brow = wn * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3);
          ldmatrix_x4(bg, b_tile + swz32(brow, (lane >> 3) & 1));
          mma_mxfp8(gacc[np * 2 + 0], a, bg[0], bg[1], sfa, sfb_g, bid_a, 0, 0, (uint16_t)(np * 2 + 0));
          mma_mxfp8(gacc[np * 2 + 1], a, bg[2], bg[3], sfa, sfb_g, bid_a, 0, 0, (uint16_t)(np * 2 + 1));
        }
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t bu[4];
          const int brow = 64 + wn * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3);
          ldmatrix_x4(bu, b_tile + swz32(brow, (lane >> 3) & 1));
          mma_mxfp8(uacc[np * 2 + 0], a, bu[0], bu[1], sfa, sfb_u, bid_a, 0, 0, (uint16_t)(np * 2 + 0));
          mma_mxfp8(uacc[np * 2 + 1], a, bu[2], bu[3], sfa, sfb_u, bid_a, 0, 0, (uint16_t)(np * 2 + 1));
        }
      }
      __syncthreads();

      float sw0[8], sw1[8];
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        sw0[2 * nj + 0] = silu_f32(gacc[nj][0]) * uacc[nj][0];
        sw0[2 * nj + 1] = silu_f32(gacc[nj][1]) * uacc[nj][1];
        sw1[2 * nj + 0] = silu_f32(gacc[nj][2]) * uacc[nj][2];
        sw1[2 * nj + 1] = silu_f32(gacc[nj][3]) * uacc[nj][3];
      }
      auto store_sub_mxfp8 = [&](int r_loc, const float (&sw)[8]) {
        uint8_t sf;
        uint16_t b2[4];
        quant_quad32_mxfp8_mma(sw, sf, b2);
        char* tile_p = sub_smem + wn * K_BM64 * 32;
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          const uint32_t lo = b2[nj];
          const uint32_t hi = __shfl_xor_sync(0xffffffffu, lo, 1);
          if ((qtid & 1) == 0) {
            const int ch16 = nj >> 1;
            const int off_in_16 = (nj & 1) * 8 + qtid * 2;
            *reinterpret_cast<uint32_t*>(tile_p + swz32(r_loc, ch16) + off_in_16) = lo | (hi << 16);
          }
        }
        if (qtid == 0) reinterpret_cast<uint8_t*>(sub_sf_u32)[r_loc * 4 + wn] = sf;
      };
      store_sub_mxfp8(my_r0, sw0);
      store_sub_mxfp8(my_r1, sw1);
      __syncthreads();

      auto load_wd = [&](int st, int rc) {
        const int kk = tid >> 7;
        const int rem = tid & 127;
        const int row = rem >> 1, ch16 = rem & 1;
        cp_async16(wmx_u32 + (uint32_t)((st & 1) * 4096 + kk * 2048 + swz32(row, ch16)),
                   w_down_data_l + (size_t)(rc * 64 + row) * DN_ROW_B + (cc * 2 + kk) * 32 + ch16 * 16, true);
        if (tid < 64) {
          const uint8_t* sp = w_down_sf_l + (size_t)(rc * 64 + tid) * DN_SF_B + cc * 2;
          w_mx_sf[(st & 1) * 64 + tid] = (uint32_t)sp[0] | ((uint32_t)sp[1] << 8);
        }
      };
      load_wd(0, 0);
      cp_async_commit();
      uint32_t a0[4], a1[4];
      ldmatrix_x4(a0, sub_u32 + swz32(wm * 16 + (lane & 15), lane >> 4));
      ldmatrix_x4(a1, sub_u32 + (uint32_t)(K_BM64 * 32) + swz32(wm * 16 + (lane & 15), lane >> 4));
      const uint32_t sfa = sub_sf_u32[wm * 16 + (qtid & 1) * 8 + gid];
#pragma unroll
      for (int rc = 0; rc < 3; ++rc) {
        cp_async_wait<0>();
        __syncthreads();
        if (rc + 1 < 3) { load_wd(rc + 1, rc + 1); cp_async_commit(); }
        const uint32_t b_base = wmx_u32 + (uint32_t)((rc & 1) * 4096);
        const uint32_t sfb = w_mx_sf[(rc & 1) * 64 + wn * 32 + qtid * 8 + gid];
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t b0[4], b1[4];
          const int brow = wn * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3);
          ldmatrix_x4(b0, b_base + swz32(brow, (lane >> 3) & 1));
          ldmatrix_x4(b1, b_base + 2048u + swz32(brow, (lane >> 3) & 1));
          mma_mxfp8(down_acc[rc * 4 + np * 2 + 0], a0, b0[0], b0[1], sfa, sfb, 0, 0, 0, (uint16_t)(np * 2 + 0));
          mma_mxfp8(down_acc[rc * 4 + np * 2 + 1], a0, b0[2], b0[3], sfa, sfb, 0, 0, 0, (uint16_t)(np * 2 + 1));
          mma_mxfp8(down_acc[rc * 4 + np * 2 + 0], a1, b1[0], b1[1], sfa, sfb, 1, 1, 0, (uint16_t)(np * 2 + 0));
          mma_mxfp8(down_acc[rc * 4 + np * 2 + 1], a1, b1[2], b1[3], sfa, sfb, 1, 1, 0, (uint16_t)(np * 2 + 1));
        }
      }
      __syncthreads();
    }
  }

  __nv_bfloat162* st2 = reinterpret_cast<__nv_bfloat162*>(smem);
#pragma unroll
  for (int rc = 0; rc < 3; ++rc) {
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
      const int idx = rc * 4 + nj;
      const int col = rc * 64 + wn * 32 + nj * 8 + c_in_n8;
      const int p32 = (col >> 1) & 31;
      const float s0 = FFN_NVFP4 ? (NVFP4_OUTER_X * sd_l[col]) : 1.0f;
      const float s1 = FFN_NVFP4 ? (NVFP4_OUTER_X * sd_l[col + 1]) : 1.0f;
      st2[(my_r0 * 3 + rc) * 32 + (p32 ^ ((my_r0 & 7) << 2))] =
          __floats2bfloat162_rn(down_acc[idx][0] * s0, down_acc[idx][1] * s1);
      st2[(my_r1 * 3 + rc) * 32 + (p32 ^ ((my_r1 & 7) << 2))] =
          __floats2bfloat162_rn(down_acc[idx][2] * s0, down_acc[idx][3] * s1);
    }
  }
  __syncthreads();

  const float2* nsb2 = reinterpret_cast<const float2*>(
      IS_LAST ? P.heads.final_norm_sb : (P.attn_norm_sb + (size_t)(layer + 1) * 2 * K_C));
  float2 ns[3], nb[3];
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    ns[j] = nsb2[j * 32 + lane];
    nb[j] = nsb2[K_C2 + j * 32 + lane];
  }
  const int rows_here = min(K_BM64, M_chunk - m0);
  for (int r = warp; r < rows_here; r += 8) {
    const int g_row = m0 + r;
    __nv_bfloat162* xp = reinterpret_cast<__nv_bfloat162*>(P.sc_x + (size_t)g_row * K_C);
    float2 xv[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const float2 cur = __bfloat1622float2(xp[j * 32 + lane]);
      const float2 add = __bfloat1622float2(st2[(r * 3 + j) * 32 + (lane ^ ((r & 7) << 2))]);
      const __nv_bfloat162 nxt = __floats2bfloat162_rn(cur.x + add.x, cur.y + add.y);
      if constexpr (!IS_LAST) xp[j * 32 + lane] = nxt;
      xv[j] = __bfloat1622float2(nxt);
    }
    if constexpr (IS_LAST) {
      float sq = 0.f;
#pragma unroll
      for (int j = 0; j < 3; ++j) sq = fmaf(xv[j].x, xv[j].x, fmaf(xv[j].y, xv[j].y, sq));
      const float rstd = rsqrtf(warp_sum(sq) * (1.0f / K_C) + K_RMS_EPS);
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        xp[j * 32 + lane] = __floats2bfloat162_rn(
            silu_f32(fmaf(xv[j].x * rstd, ns[j].x, nb[j].x)),
            silu_f32(fmaf(xv[j].y * rstd, ns[j].y, nb[j].y)));
      }
    } else {
      warp_norm_quant_192<NEXT_NVFP4, NEXT_46>(xv, ns, nb, g_row, lane, P.sc_act_data, P.sc_act_sf, P.act_stride, P.sf_stride);
    }
  }
}

// ============================================================================
// KERNEL 5a: Exact BF16 Tensor Core conv1pgv
// ============================================================================
__global__ void __launch_bounds__(256, 2) sm120_heads_conv1pgv_kernel(
    const __grid_constant__ KataTfSm120Params P, int b0, int chunk_boards) {
  const int active = P.d_boards ? *P.d_boards : P.max_boards;
  if (b0 >= active) return;
  const int cur_boards = min(chunk_boards, active - b0);
  const int M_chunk = cur_boards * P.cells;
  const int m0 = blockIdx.x * K_BM64;
  if (m0 >= M_chunk) return;

  // SMEM: 2 stages x (64 + 192) * 64 = 32,768 B
  extern __shared__ __align__(128) char smem[];
  constexpr int STAGE_B = (K_BM64 + K_C) * 64;  // 16,384 B
  const uint32_t sm0 = smem_u32(smem);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int gid = lane >> 2;
  const int c_in_n8 = (lane & 3) * 2;
  const int my_r0 = wm * 16 + gid;
  const int my_r1 = my_r0 + 8;

  auto load_stage = [&](int st, int kk) {
    const uint32_t a_dst = sm0 + (uint32_t)((st & 1) * STAGE_B);
    const uint32_t b_dst = a_dst + K_BM64 * 64;
    {
      const int row = tid >> 2, ch = tid & 3;
      const int g_row = m0 + row;
      const bool ok = g_row < M_chunk;
      cp_async16(a_dst + (uint32_t)swz64(row, ch),
                 P.sc_x + (size_t)(ok ? g_row : 0) * K_C + kk * 32 + ch * 8, ok);
    }
#pragma unroll
    for (int idx = tid; idx < K_C * 4; idx += 256) {
      const int row = idx >> 2, ch = idx & 3;
      cp_async16(b_dst + (uint32_t)swz64(row, ch),
                 P.heads.conv1pgv + (size_t)row * K_C + kk * 32 + ch * 8, true);
    }
  };

  float acc[12][4];
#pragma unroll
  for (int i = 0; i < 12; ++i)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[i][e] = 0.f;

  load_stage(0, 0);
  cp_async_commit();
#pragma unroll
  for (int kk = 0; kk < 6; ++kk) {
    cp_async_wait<0>();
    __syncthreads();
    if (kk + 1 < 6) { load_stage(kk + 1, kk + 1); cp_async_commit(); }
    const uint32_t a_tile = sm0 + (uint32_t)((kk & 1) * STAGE_B);
    const uint32_t b_tile = a_tile + K_BM64 * 64;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a[4];
      ldmatrix_x4(a, a_tile + swz64(wm * 16 + (lane & 15), ks * 2 + (lane >> 4)));
#pragma unroll
      for (int rc = 0; rc < 3; ++rc) {
        uint32_t b[2][4];
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          const int brow = rc * 64 + wn * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3);
          ldmatrix_x4(b[np], b_tile + swz64(brow, ks * 2 + ((lane >> 3) & 1)));
        }
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          mma_bf16(acc[rc * 4 + nj], a, b[nj >> 1][(nj & 1) * 2], b[nj >> 1][(nj & 1) * 2 + 1]);
        }
      }
    }
  }
  __syncthreads();

  __nv_bfloat16* pgv_smem = reinterpret_cast<__nv_bfloat16*>(smem);
  constexpr int TS = 152;
#pragma unroll
  for (int rc = 0; rc < 3; ++rc) {
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
      const int col = rc * 64 + wn * 32 + nj * 8 + c_in_n8;
      if (col < 144) {
        *reinterpret_cast<__nv_bfloat162*>(pgv_smem + my_r0 * TS + col) =
            __floats2bfloat162_rn(acc[rc * 4 + nj][0], acc[rc * 4 + nj][1]);
        *reinterpret_cast<__nv_bfloat162*>(pgv_smem + my_r1 * TS + col) =
            __floats2bfloat162_rn(acc[rc * 4 + nj][2], acc[rc * 4 + nj][3]);
      }
    }
  }
  __syncthreads();

  __nv_bfloat16* pgv_out = reinterpret_cast<__nv_bfloat16*>(P.sc_qkv);
  const int rows_here = min(K_BM64, M_chunk - m0);
  for (int idx = tid; idx < rows_here * 18; idx += 256) {
    const int r = idx / 18, c16 = idx - r * 18;
    *reinterpret_cast<uint4*>(pgv_out + (size_t)(m0 + r) * 144 + c16 * 8) =
        *reinterpret_cast<const uint4*>(pgv_smem + r * TS + c16 * 8);
  }
}

// ============================================================================
// KERNEL 5b: Parallel KataGo Policy/Q + Global-Pool Value Heads + CacheWrite
//
// ============================================================================
__global__ void __launch_bounds__(256, 4) sm120_heads_pool_out_kernel(
    const __grid_constant__ KataTfSm120Params P, int b0, int chunk_boards) {
  const int active = P.d_boards ? *P.d_boards : P.max_boards;
  if (b0 >= active) return;
  const int cur_boards = min(chunk_boards, active - b0);
  const int b_loc = blockIdx.x;
  if (b_loc >= cur_boards) return;

  const int board = b0 + b_loc;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int side = P.side;
  const int cells = P.cells;
  const int A = P.A;
  const int K = P.K;

  const uint8_t* obs_b = P.obs + (size_t)board * cells * P.in_ch;
  const bool is_white = P.canon_hex ? (obs_b[2] != 0) : false;
  const __nv_bfloat16* pgv_b = reinterpret_cast<const __nv_bfloat16*>(P.sc_qkv) + (size_t)b_loc * cells * 144;

  __shared__ float g_mean[48], g_max[48], v_mean[48], v_max[48];
  __shared__ float w_gsum[8 * 48], w_gmax[8 * 48], w_vsum[8 * 48], w_vmax[8 * 48];
  __shared__ float g_bias[48], val_h[K_VAL_H], v_out_s[16], s_pq[16];
  __shared__ float s_pol_w[48], s_q_w[16 * 48], s_q_b[16];
  __shared__ bool won_slot;

  for (int i = tid; i < 8 * 48; i += 256) {
    w_gsum[i] = 0.f; w_gmax[i] = -1e30f;
    w_vsum[i] = 0.f; w_vmax[i] = -1e30f;
  }
  if (tid < 48) s_pol_w[tid] = P.heads.pol_w[tid];
  if (tid < K) s_q_b[tid] = P.heads.q_b[tid];
  for (int i = tid; i < K * 48; i += 256) s_q_w[i] = P.heads.q_w[i];
  __syncthreads();

  const float gns0 = P.heads.head_norm_sb[0 * 48 + lane];
  const float gnb0 = P.heads.head_norm_sb[1 * 48 + lane];
  const float gns1 = (lane < 16) ? P.heads.head_norm_sb[0 * 48 + 32 + lane] : 0.f;
  const float gnb1 = (lane < 16) ? P.heads.head_norm_sb[1 * 48 + 32 + lane] : 0.f;
  const float vns0 = P.heads.head_norm_sb[4 * 48 + lane];
  const float vnb0 = P.heads.head_norm_sb[5 * 48 + lane];
  const float vns1 = (lane < 16) ? P.heads.head_norm_sb[4 * 48 + 32 + lane] : 0.f;
  const float vnb1 = (lane < 16) ? P.heads.head_norm_sb[5 * 48 + 32 + lane] : 0.f;

  for (int cell = warp; cell < cells; cell += 8) {
    const __nv_bfloat16* row = pgv_b + cell * 144;
    const float g0 = __bfloat162float(row[48 + lane]);
    const float g1 = (lane < 16) ? __bfloat162float(row[48 + 32 + lane]) : 0.f;
    const float grstd = rsqrtf(warp_sum(g0 * g0 + g1 * g1) * (1.0f / K_HEAD_C) + K_RMS_EPS);
    const float go0 = silu_f32(fmaf(g0 * grstd, gns0, gnb0));
    w_gsum[warp * 48 + lane] += go0;
    w_gmax[warp * 48 + lane] = fmaxf(w_gmax[warp * 48 + lane], go0);
    if (lane < 16) {
      const float go1 = silu_f32(fmaf(g1 * grstd, gns1, gnb1));
      w_gsum[warp * 48 + 32 + lane] += go1;
      w_gmax[warp * 48 + 32 + lane] = fmaxf(w_gmax[warp * 48 + 32 + lane], go1);
    }
    const float v0 = __bfloat162float(row[96 + lane]);
    const float v1 = (lane < 16) ? __bfloat162float(row[96 + 32 + lane]) : 0.f;
    const float vrstd = rsqrtf(warp_sum(v0 * v0 + v1 * v1) * (1.0f / K_HEAD_C) + K_RMS_EPS);
    const float vo0 = silu_f32(fmaf(v0 * vrstd, vns0, vnb0));
    w_vsum[warp * 48 + lane] += vo0;
    w_vmax[warp * 48 + lane] = fmaxf(w_vmax[warp * 48 + lane], vo0);
    if (lane < 16) {
      const float vo1 = silu_f32(fmaf(v1 * vrstd, vns1, vnb1));
      w_vsum[warp * 48 + 32 + lane] += vo1;
      w_vmax[warp * 48 + 32 + lane] = fmaxf(w_vmax[warp * 48 + 32 + lane], vo1);
    }
  }
  __syncthreads();

  const float inv_cells = 1.0f / (float)cells;
  if (tid < 48) {
    float gs = 0.f, gm = -1e30f, vs = 0.f, vm = -1e30f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      gs += w_gsum[w * 48 + tid]; gm = fmaxf(gm, w_gmax[w * 48 + tid]);
      vs += w_vsum[w * 48 + tid]; vm = fmaxf(vm, w_vmax[w * 48 + tid]);
    }
    g_mean[tid] = gs * inv_cells; g_max[tid] = gm;
    v_mean[tid] = vs * inv_cells; v_max[tid] = vm;
  }
  __syncthreads();

  if (tid < 48) {
    float acc = 0.f;
    for (int j = 0; j < 48; ++j) acc = fmaf(g_mean[j], P.heads.linear_g_w[j * 48 + tid], acc);
    for (int j = 0; j < 48; ++j) acc = fmaf(g_max[j], P.heads.linear_g_w[(48 + j) * 48 + tid], acc);
    g_bias[tid] = acc;
  } else if (tid < 48 + K_VAL_H) {
    const int o = tid - 48;
    float acc = P.heads.val_l1_b[o];
    for (int j = 0; j < 48; ++j) acc = fmaf(v_mean[j], P.heads.val_l1_w[j * K_VAL_H + o], acc);
    for (int j = 0; j < 48; ++j) acc = fmaf(v_max[j], P.heads.val_l1_w[(48 + j) * K_VAL_H + o], acc);
    val_h[o] = silu_f32(acc);
  } else if (A == cells + 1 && tid >= 176 && tid < 176 + K) {
    const int k = tid - 176;
    float acc = P.heads.pass_q_b[k];
    for (int j = 0; j < 48; ++j) acc = fmaf(g_mean[j], P.heads.pass_q_w[j * K + k], acc);
    for (int j = 0; j < 48; ++j) acc = fmaf(g_max[j], P.heads.pass_q_w[(48 + j) * K + k], acc);
    s_pq[k] = acc;
  } else if (A == cells + 1 && P.logits && tid == 192) {
    float pa = P.heads.pass_pol_b[0];
    for (int j = 0; j < 48; ++j) pa = fmaf(g_mean[j], P.heads.pass_pol_w[j], pa);
    for (int j = 0; j < 48; ++j) pa = fmaf(g_max[j], P.heads.pass_pol_w[48 + j], pa);
    P.logits[(size_t)board * A + cells] = pa;
  }
  __syncthreads();

  if (tid < K) {
    float acc = P.heads.val_out_b[tid];
    for (int j = 0; j < K_VAL_H; ++j) acc = fmaf(val_h[j], P.heads.val_out_w[j * K + tid], acc);
    v_out_s[tid] = acc;
  }
  if (A == cells + 1 && warp == 1) {
    const float v = (lane < K) ? s_pq[lane] : -1e30f;
    const float mx = warp_max(v);
    const float e = (lane < K) ? __expf(v - mx) : 0.f;
    const float tot = warp_sum(e);
    if (lane < K) P.qprobs[((size_t)board * A + cells) * K + lane] = e / tot;
  }
  __syncwarp();
  if (warp == 0) {
    const float v = (lane < K) ? v_out_s[lane] : -1e30f;
    const float mx = warp_max(v);
    const float e = (lane < K) ? __expf(v - mx) : 0.f;
    const float tot = warp_sum(e);
    if (lane < K) P.vprobs[(size_t)board * K + lane] = e / tot;
  }

  const float pns0 = P.heads.head_norm_sb[2 * 48 + lane];
  const float pnb0 = P.heads.head_norm_sb[3 * 48 + lane];
  const float pns1 = (lane < 16) ? P.heads.head_norm_sb[2 * 48 + 32 + lane] : 0.f;
  const float pnb1 = (lane < 16) ? P.heads.head_norm_sb[3 * 48 + 32 + lane] : 0.f;

  for (int cell = warp; cell < cells; cell += 8) {
    const __nv_bfloat16* row = pgv_b + cell * 144;
    float hp0 = __bfloat162float(row[lane]) + g_bias[lane];
    float hp1 = (lane < 16) ? (__bfloat162float(row[32 + lane]) + g_bias[32 + lane]) : 0.f;
    const float prstd = rsqrtf(warp_sum(hp0 * hp0 + hp1 * hp1) * (1.0f / K_HEAD_C) + K_RMS_EPS);
    hp0 = silu_f32(fmaf(hp0 * prstd, pns0, pnb0));
    hp1 = (lane < 16) ? silu_f32(fmaf(hp1 * prstd, pns1, pnb1)) : 0.f;

    const int y = cell / side, x = cell - y * side;
    const int dst_action = is_white ? (x * side + y) : cell;

    if (P.logits) {
      float pdot = hp0 * s_pol_w[lane];
      if (lane < 16) pdot = fmaf(hp1, s_pol_w[32 + lane], pdot);
      const float pl = warp_sum(pdot) + P.heads.pol_b[0];
      if (lane == 0) P.logits[(size_t)board * A + dst_action] = pl;
    }

    float my_ql = -1e30f;
    for (int k = 0; k < K; ++k) {
      const float* wqk = s_q_w + k * K_HEAD_C;
      float qdot = hp0 * wqk[lane];
      if (lane < 16) qdot = fmaf(hp1, wqk[32 + lane], qdot);
      const float v = warp_sum(qdot) + s_q_b[k];
      if (lane == k) my_ql = v;
    }
    const float qmx = warp_max(my_ql);
    const float qe = (lane < K) ? __expf(my_ql - qmx) : 0.f;
    const float qtot = warp_sum(qe);
    if (lane < K) P.qprobs[((size_t)board * A + dst_action) * K + lane] = qe / qtot;
  }
  __syncthreads();

  if (P.cw.table_locks) {
    const CacheKey mk = P.cw.miss_keys[board];
    if (mk.meta & 0x80000000u) {
      const uint32_t tag = 2u + *P.cw.cache_wave;
      const uint32_t slot = hash_cache_key(mk);
      if (tid == 0) won_slot = cache_try_acquire(P.cw.table_locks, slot, tag);
      __syncthreads();
      if (won_slot) {
        if (tid == 0) P.cw.table_keys[slot] = mk;
        if (tid < K) P.cw.table_v[(size_t)slot * K + tid] = __float2bfloat16_rn(P.vprobs[(size_t)board * K + tid]);
        const int AK = A * K;
        for (int idx = tid; idx < AK; idx += 256) {
          P.cw.table_q[(size_t)slot * AK + idx] = __float2bfloat16_rn(P.qprobs[(size_t)board * AK + idx]);
        }
        __syncthreads();
        if (tid == 0) { __threadfence(); atomicExch(&P.cw.table_locks[slot], tag); }
      }
    }
  }
}

// ============================================================================
// Host Launcher
// ============================================================================
inline cudaError_t configure_large_attention(int bytes) {
  if (bytes <= 48 * 1024) return cudaSuccess;
  // This opt-in is scoped to the current CUDA device. Different XLA executors
  // may call this function concurrently or switch devices on a single thread.
  for (const void* kernel : {reinterpret_cast<const void*>(sm120_flash_attn_fp8_kernel<true, true>),
                             reinterpret_cast<const void*>(sm120_flash_attn_fp8_kernel<true, false>),
                             reinterpret_cast<const void*>(sm120_flash_attn_fp8_kernel<false, false>)}) {
    cudaError_t status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (status != cudaSuccess) return status;
  }
  return cudaSuccess;
}

inline cudaError_t launch_kata_tf_sm120(KataTfSm120Params P, cudaStream_t stream) {
  // O and FFN load a tile, then publish its normalized outputs in place.
  // A common row stride keeps other CTAs' still-live input rows disjoint.
  const bool uses_mxfp8 = P.last_mxfp8 || P.attn_prec == PREC_MXFP8 || P.ffn_prec == PREC_MXFP8;
  const bool uses_fp4 = P.attn_prec != PREC_MXFP8 || P.ffn_prec != PREC_MXFP8;
  P.act_stride = uses_mxfp8 ? 192 : 96;
  P.sf_stride = uses_fp4 ? 12 : 6;
  if (P.max_boards <= 0) return cudaSuccess;

  const int chunk_b = std::min(P.max_boards, K_BCHUNK);
  const int attn_smem = sm120_attn_smem_bytes(P.s_pad32);
  const cudaError_t configured = configure_large_attention(attn_smem);
  if (configured != cudaSuccess) return configured;
  constexpr int STEM_SMEM = 4096 + 24576 + 768;             // 29,440 B
  constexpr int QKV_SMEM_FP8 = 24576 + 1024 + 6144 + 768;   // 32,512 B
  constexpr int O_SMEM = 24576;                              // 24,576 B
  constexpr int FFN_SMEM = 30720;                            // 30,720 B
  constexpr int CONV_SMEM = 32768;                           // 32,768 B

  auto layer_attn_prec = [&](int l) -> int {
    return (P.last_mxfp8 && l == P.L - 1) ? PREC_MXFP8 : P.attn_prec;
  };
  auto layer_ffn_prec = [&](int l) -> int {
    return (P.last_mxfp8 && l == P.L - 1) ? PREC_MXFP8 : P.ffn_prec;
  };

  size_t off_qkv_d[16], off_qkv_sf[16], off_out_d[16], off_out_sf[16];
  size_t off_gu_d[16], off_gu_sf[16], off_dn_d[16], off_dn_sf[16];
  size_t cq_d = 0, cq_s = 0, co_d = 0, co_s = 0, cg_d = 0, cg_s = 0, cd_d = 0, cd_s = 0;
  for (int l = 0; l < P.L; ++l) {
    off_qkv_d[l] = cq_d; off_qkv_sf[l] = cq_s;
    off_out_d[l] = co_d; off_out_sf[l] = co_s;
    off_gu_d[l] = cg_d;  off_gu_sf[l] = cg_s;
    off_dn_d[l] = cd_d;  off_dn_sf[l] = cd_s;
    const bool a_fp4 = (layer_attn_prec(l) != PREC_MXFP8);
    const bool f_fp4 = (layer_ffn_prec(l) != PREC_MXFP8);
    cq_d += (size_t)3 * K_C * (a_fp4 ? 96 : 192);
    cq_s += (size_t)3 * K_C * (a_fp4 ? 12 : 6);
    co_d += (size_t)K_C * (a_fp4 ? 96 : 192);
    co_s += (size_t)K_C * (a_fp4 ? 12 : 6);
    cg_d += (size_t)(2 * P.FFN) * (f_fp4 ? 96 : 192);
    cg_s += (size_t)(2 * P.FFN) * (f_fp4 ? 12 : 6);
    cd_d += (size_t)K_C * (f_fp4 ? (size_t)(P.FFN >> 1) : (size_t)P.FFN);
    cd_s += (size_t)K_C * (f_fp4 ? (size_t)(P.FFN >> 4) : (size_t)(P.FFN >> 5));
  }

  for (int b0 = 0; b0 < P.max_boards; b0 += chunk_b) {
    const int cb = std::min(chunk_b, P.max_boards - b0);
    const int m_tiles128 = (cb * P.cells + K_BM128 - 1) / K_BM128;
    const int m_tiles64 = (cb * P.cells + K_BM64 - 1) / K_BM64;

    const int p0 = layer_attn_prec(0);
    if (p0 == PREC_NVFP4_46) {
      sm120_stem_norm_quant_kernel<true, true><<<m_tiles64, 256, STEM_SMEM, stream>>>(P, b0, cb);
    } else if (p0 == PREC_NVFP4_RTN) {
      sm120_stem_norm_quant_kernel<true, false><<<m_tiles64, 256, STEM_SMEM, stream>>>(P, b0, cb);
    } else {
      sm120_stem_norm_quant_kernel<false, false><<<m_tiles64, 256, STEM_SMEM, stream>>>(P, b0, cb);
    }

    for (int l = 0; l < P.L; ++l) {
      const int ap = layer_attn_prec(l);
      const int fp = layer_ffn_prec(l);
      const bool a_fp4 = (ap != PREC_MXFP8);
      const bool a_46 = (ap == PREC_NVFP4_46);
      const bool f_fp4 = (fp != PREC_MXFP8);
      const bool f_46 = (fp == PREC_NVFP4_46);

      if (a_fp4 && P.cells <= K_QKV_ROPE_MAX_CELLS) {
        const int bytes = K_QKV_FP4_SMEM + 2 * P.cells * K_D * sizeof(float);
        sm120_qkv_qknorm_rope_kernel<true, true><<<m_tiles128, 256, bytes, stream>>>(
            P, l, b0, cb, P.w_qkv_data + off_qkv_d[l], P.w_qkv_sf + off_qkv_sf[l]);
      } else if (a_fp4) {
        sm120_qkv_qknorm_rope_kernel<true><<<m_tiles128, 256, K_QKV_FP4_SMEM, stream>>>(
            P, l, b0, cb, P.w_qkv_data + off_qkv_d[l], P.w_qkv_sf + off_qkv_sf[l]);
      } else {
        sm120_qkv_qknorm_rope_kernel<false><<<m_tiles128, 256, QKV_SMEM_FP8, stream>>>(
            P, l, b0, cb, P.w_qkv_data + off_qkv_d[l], P.w_qkv_sf + off_qkv_sf[l]);
      }

      if (a_fp4 && a_46) {
        sm120_flash_attn_fp8_kernel<true, true><<<cb, 384, attn_smem, stream>>>(P, l, b0, cb);
      } else if (a_fp4) {
        sm120_flash_attn_fp8_kernel<true, false><<<cb, 384, attn_smem, stream>>>(P, l, b0, cb);
      } else {
        sm120_flash_attn_fp8_kernel<false, false><<<cb, 384, attn_smem, stream>>>(P, l, b0, cb);
      }

      const uint8_t* wo_d = P.w_out_data + off_out_d[l];
      const uint8_t* wo_s = P.w_out_sf + off_out_sf[l];
      if (a_fp4 && f_fp4 && f_46) {
        sm120_o_res_norm_kernel<true, true, true><<<m_tiles64, 256, O_SMEM, stream>>>(P, l, b0, cb, wo_d, wo_s);
      } else if (a_fp4 && f_fp4) {
        sm120_o_res_norm_kernel<true, true, false><<<m_tiles64, 256, O_SMEM, stream>>>(P, l, b0, cb, wo_d, wo_s);
      } else if (!a_fp4 && f_fp4 && f_46) {
        sm120_o_res_norm_kernel<false, true, true><<<m_tiles64, 256, O_SMEM, stream>>>(P, l, b0, cb, wo_d, wo_s);
      } else if (!a_fp4 && f_fp4) {
        sm120_o_res_norm_kernel<false, true, false><<<m_tiles64, 256, O_SMEM, stream>>>(P, l, b0, cb, wo_d, wo_s);
      } else {
        sm120_o_res_norm_kernel<false, false, false><<<m_tiles64, 256, O_SMEM, stream>>>(P, l, b0, cb, wo_d, wo_s);
      }

      const uint8_t* wg_d = P.w_gu_data + off_gu_d[l];
      const uint8_t* wg_s = P.w_gu_sf + off_gu_sf[l];
      const uint8_t* wd_d = P.w_down_data + off_dn_d[l];
      const uint8_t* wd_s = P.w_down_sf + off_dn_sf[l];
      const bool is_last = (l == P.L - 1);
      if (is_last) {
        if (f_fp4 && f_46) {
          sm120_ffn_res_norm_kernel<true, true, false, false, true><<<m_tiles64, 256, FFN_SMEM, stream>>>(
              P, l, b0, cb, wg_d, wg_s, wd_d, wd_s);
        } else if (f_fp4) {
          sm120_ffn_res_norm_kernel<true, false, false, false, true><<<m_tiles64, 256, FFN_SMEM, stream>>>(
              P, l, b0, cb, wg_d, wg_s, wd_d, wd_s);
        } else {
          sm120_ffn_res_norm_kernel<false, false, false, false, true><<<m_tiles64, 256, FFN_SMEM, stream>>>(
              P, l, b0, cb, wg_d, wg_s, wd_d, wd_s);
        }
      } else {
        const int np = layer_attn_prec(l + 1);
        const bool n_fp4 = (np != PREC_MXFP8);
        if (f_fp4 && f_46 && n_fp4) {
          sm120_ffn_res_norm_kernel<true, true, true, true, false><<<m_tiles64, 256, FFN_SMEM, stream>>>(
              P, l, b0, cb, wg_d, wg_s, wd_d, wd_s);
        } else if (f_fp4 && f_46 && !n_fp4) {
          sm120_ffn_res_norm_kernel<true, true, false, false, false><<<m_tiles64, 256, FFN_SMEM, stream>>>(
              P, l, b0, cb, wg_d, wg_s, wd_d, wd_s);
        } else if (f_fp4 && !f_46 && n_fp4) {
          sm120_ffn_res_norm_kernel<true, false, true, false, false><<<m_tiles64, 256, FFN_SMEM, stream>>>(
              P, l, b0, cb, wg_d, wg_s, wd_d, wd_s);
        } else if (f_fp4 && !f_46 && !n_fp4) {
          sm120_ffn_res_norm_kernel<true, false, false, false, false><<<m_tiles64, 256, FFN_SMEM, stream>>>(
              P, l, b0, cb, wg_d, wg_s, wd_d, wd_s);
        } else {
          sm120_ffn_res_norm_kernel<false, false, false, false, false><<<m_tiles64, 256, FFN_SMEM, stream>>>(
              P, l, b0, cb, wg_d, wg_s, wd_d, wd_s);
        }
      }
    }

    sm120_heads_conv1pgv_kernel<<<m_tiles64, 256, CONV_SMEM, stream>>>(P, b0, cb);
    sm120_heads_pool_out_kernel<<<cb, 256, 0, stream>>>(P, b0, cb);
  }
  return cudaGetLastError();
}

}  // namespace scacchi_kata_tf_sm120
