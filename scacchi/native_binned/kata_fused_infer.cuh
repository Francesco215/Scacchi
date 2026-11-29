// Board-resident fused INT8 inference network for the flat KataTransformer (192 channels, at most 81 cells).
//
// One CTA per SM takes a board from its observation planes to its policy, value and Q beliefs: the 3x3
// stem, every trunk layer and the heads, with the residual stream in shared memory throughout, so no
// activation crosses global memory. The weights are a stream of 12.5 KB blocks in the order they are
// used, read once per board and double-buffered one block ahead, so their loads hide behind the products.
// The stem and the heads can be left out (the stream then enters and leaves as BF16), which is how a
// model with canonicalized Hex observations uses the trunk and how each part is tested on its own.
//
// Twelve warps: six row warps of 16 cells (96 rows, the cells of a 9x9 board plus 15 zero rows) times
// two column warps. The arithmetic is that of the training kernels' forward passes (kata_fused.cuh):
// per-token INT8 activations rounded to nearest, per-row INT8 weights.

#pragma once

#include "kata_fused.cuh"

namespace scacchi_kata_fused {

constexpr int IN_THREADS = 384;
constexpr int IN_ROWS = 96;
constexpr int IN_CELLS = 81;                  // largest board: its BF16 stream is all the shared memory left
constexpr int IN_WBLK = GRP * C + 256;        // one weight block: 64 x 192 INT8 codes, then 64 f32 row scales
constexpr int IN_ATT_BLOCKS = 12;             // per layer: three head pairs of (V, K, Q, output projection)
constexpr int IN_ATT_TABLE = 4 * C - 64;      // floats: gamma, beta, output row scales, Q/K affine [4][32]
constexpr int IN_FFN_TABLE = 3 * C;           // floats: gamma, beta, down row scales
constexpr int IN_TABLE = IN_ATT_TABLE + IN_FFN_TABLE;
constexpr int IN_EDGE_BLOCKS = 3;             // blocks of the stem (192 outputs) and of the heads (3 x 48 outputs)
constexpr int IN_MAX_BINS = 16;

// Float parameters outside the weight stream: the stem bias and everything the heads need.
constexpr int HEAD_C = 48;                                   // channels of the policy, pooling and value convolutions
constexpr int VAL_H = 128;                                   // hidden width of the value head
constexpr int AX_STEM_BIAS = 0;                              // [192]
constexpr int AX_FINAL = AX_STEM_BIAS + C;                   // final norm: gamma[192], beta[192]
constexpr int AX_NORM_P = AX_FINAL + 2 * C;                  // norms of the three head groups, in their order in the
constexpr int AX_NORM_G = AX_NORM_P + 2 * HEAD_C;            //   weight stream: policy, pooling, value; gamma[48], beta[48]
constexpr int AX_NORM_V = AX_NORM_G + 2 * HEAD_C;
constexpr int AX_LINEAR_G = AX_NORM_V + 2 * HEAD_C;          // [96 pooled][48]
constexpr int AX_POLICY = AX_LINEAR_G + 2 * HEAD_C * HEAD_C; // w[48], bias, padded to 64
constexpr int AX_PASS_POLICY = AX_POLICY + 64;               // w[96], bias, padded to 112
constexpr int AX_VALUE_L1 = AX_PASS_POLICY + 112;            // [96 pooled][128], then bias[128]
constexpr int AX_BINS = AX_VALUE_L1 + 2 * HEAD_C * VAL_H + VAL_H;
// From AX_BINS on, for K bins: q_w[K][48], q_b[K], pass_q_w[K][96], pass_q_b[K], value_out_w[K][128],
// value_out_b[K], support[K].
__host__ __device__ constexpr int aux_floats(int K) { return AX_BINS + K * (3 * HEAD_C + VAL_H + 4); }

struct NetFwd {
  const uint8_t* obs;       // [B][S][obs_ch] observation planes, 0 or 1 (stem)
  const __nv_bfloat16* x;   // [B][S][192] residual stream entering the first block (no stem)
  const int8_t* w;          // [3 + L * (12 + 3 * F / 64) + 3][IN_WBLK]: stem, layers, heads, in the order they are used
  const float* tables;      // [L][IN_TABLE]
  const float* trig;        // [L][S][6][16][2] (cos, sin) of the rotary angles
  const float* aux;         // [aux_floats(K)]
  __nv_bfloat16* y;         // [B][S][192] trunk output (no heads)
  float* logits;            // [B][A] policy logits (heads)
  float* value;             // [B] 2 * E[outcome] - 1
  float* value_probs;       // [B][K]
  float* action_probs;      // [B][A][K]
  int B;
  int S;                    // cells of a board, at most IN_CELLS
  int W;                    // board width
  int L;                    // layers in the stream
  int F;                    // FFN width, a multiple of 64
  int obs_ch;               // observation planes; the stem adds a constant one and needs 9 * (obs_ch + 1) <= 192
  int A;                    // actions: S, or S + 1 with a pass move
  int K;                    // bins of the value and Q beliefs
  float eps;
  float qk_eps;
  int attention;            // 0 skips the attention sublayers (their blocks stay in the stream)
  int stem;                 // 1: start from `obs`; 0: start from `x`
  int heads;                // 1: write the beliefs; 0: write `y`
  int layers;               // layers to run, at most L
};

// Shared-memory map.
constexpr int IX_X = 0;                               // [81][384 B] BF16 residual stream (rotated chunks)
constexpr int IX_XN = IX_X + IN_CELLS * 2 * C;        // [96][192] INT8 panels: normalized input of the sublayer
constexpr int IX_W = IX_XN + IN_ROWS * C;             // two stages of one weight block
constexpr int IX_SG = IX_W + 2 * IN_WBLK;             // [96][64] INT8 panels: hidden group / attended head pair
constexpr int IX_SXV = IX_SG + IN_ROWS * GRP;         // [96] f32 token scales of XN
constexpr int IX_SSG = IX_SXV + IN_ROWS * 4;          // [96] f32 token scales of SG
constexpr int IX_MX = IX_SSG + IN_ROWS * 4;           // [2][96] f32 partial maxima of the two column warps
constexpr int IX_TAB = IX_MX + 2 * IN_ROWS * 4;       // gamma[192], beta[192], row scales[192], affine[128]
constexpr int IX_SK = IX_TAB + IN_ATT_TABLE * 4;      // [2 heads][96] f32 scales of the rotated K vectors
constexpr int IX_KT = IX_SK + 2 * IN_ROWS * 4;        // [2 heads] tiles of rotated K (INT8, dimensions in fragment order)
constexpr int IX_VT = IX_KT + 2 * AT_TILE;            // [2 heads] tiles of V (E4M3)
constexpr int IX_END = IX_VT + 2 * AT_TILE;
constexpr int NET_FWD_SMEM = IX_END;
static_assert(NET_FWD_SMEM <= 101376, "shared memory of one CTA");
static_assert(IN_ROWS * GRP >= IN_CELLS * 21, "the observation planes of a board fit in SG");

__device__ __forceinline__ float bf16_round(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

__global__ void __launch_bounds__(IN_THREADS, 1) net_fwd_kernel(NetFwd p) {
  extern __shared__ __align__(128) char smem[];
  char* X = smem + IX_X;
  int8_t* XN = reinterpret_cast<int8_t*>(smem + IX_XN);
  char* W = smem + IX_W;
  int8_t* SG = reinterpret_cast<int8_t*>(smem + IX_SG);
  float* SXV = reinterpret_cast<float*>(smem + IX_SXV);
  float* SSG = reinterpret_cast<float*>(smem + IX_SSG);
  float* MX = reinterpret_cast<float*>(smem + IX_MX);
  float* TAB = reinterpret_cast<float*>(smem + IX_TAB);
  const float* GAM = TAB;
  const float* BET = TAB + C;
  const float* SROW = TAB + 2 * C;
  const float* AFF = TAB + 3 * C;
  float* SK = reinterpret_cast<float*>(smem + IX_SK);

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp >> 1, wn = warp & 1;
  const int gq = lane >> 2, tq = lane & 3;
  const int r0 = wm * 16 + gq, r1 = r0 + 8;   // the two rows whose products this thread holds
  const int groups = p.F / GRP;
  const int per_layer = IN_ATT_BLOCKS + 3 * groups;
  const int first = p.attention ? 0 : IN_ATT_BLOCKS;
  const int used = per_layer - first;
  const int stem_blocks = p.stem ? IN_EDGE_BLOCKS : 0;
  const int per_board = stem_blocks + p.layers * used + (p.heads ? IN_EDGE_BLOCKS : 0);

  // The k-th block this CTA uses goes to stage k & 1. The same sequence repeats for every board.
  auto load_block = [&](int k) {
    if (per_board == 0) return;  // nothing but a copy of the stream was asked for
    int j = k % per_board, index;
    if (j < stem_blocks) {
      index = j;
    } else if ((j -= stem_blocks) < p.layers * used) {
      index = IN_EDGE_BLOCKS + (j / used) * per_layer + first + j % used;
    } else {
      index = IN_EDGE_BLOCKS + p.L * per_layer + (j - p.layers * used);
    }
    const int8_t* src = p.w + (size_t)index * IN_WBLK;
    char* dst = W + (k & 1) * IN_WBLK;
#pragma unroll
    for (int i = tid; i < IN_WBLK / 16; i += IN_THREADS) cp_async16(dst + i * 16, src + i * 16);
    cp_async_commit();
  };
  int n = 0;  // blocks consumed
  // Entry to the product with the next block: its bytes have arrived, every warp has left the other
  // stage (and finished whatever it wrote for this product), and that stage starts taking the block after.
  auto next_block = [&]() -> int8_t* {
    cp_async_wait<0>();
    __syncthreads();
    load_block(n + 1);
    int8_t* stage = reinterpret_cast<int8_t*>(W + (n & 1) * IN_WBLK);
    ++n;
    return stage;
  };
  auto load_table = [&](const float* src, int count) {
    for (int i = tid; i < count; i += IN_THREADS) TAB[i] = src[i];
  };
  // RMSNorm + affine (+ SiLU for the final norm) + per-token INT8 of the resident stream: 4 threads per
  // row, 48 channels each.
  auto norm_quantize = [&](float eps, bool silu) {
    const int row = tid >> 2, part = tid & 3;
    const bool ok = row < p.S;
    const int c0 = part * 48;
    float v[48];
#pragma unroll
    for (int i = 0; i < 6; ++i)
      unpack_bf16x8_masked(*reinterpret_cast<const uint4*>(X + rot_chunk(ok ? row : 0, part * 6 + i, 2 * C)), ok, v + i * 8);
    uint4 q[3];
    float r;
    const float peak = silu ? norm_quantize_values<true>(v, ok, c0, eps, GAM, BET, q, r)
                            : norm_quantize_values<false>(v, ok, c0, eps, GAM, BET, q, r);
#pragma unroll
    for (int i = 0; i < 3; ++i) *reinterpret_cast<uint4*>(at<IN_ROWS>(XN, row, c0 + i * 16)) = q[i];
    if (part == 0) SXV[row] = scale_from_peak(peak);
  };
  // x += sums * row scale, for this thread's 2 rows x 24 channels.
  auto add_residual = [&](const float (&fa)[12][4]) {
#pragma unroll
    for (int nj = 0; nj < 12; ++nj) {
      const int c = wn * 96 + nj * 8 + 2 * tq;
      const float2 sr = *reinterpret_cast<const float2*>(SROW + c);
      if (r0 < p.S) {
        __nv_bfloat162* x0 = reinterpret_cast<__nv_bfloat162*>(X + rot_chunk(r0, wn * 12 + nj, 2 * C) + 4 * tq);
        const float2 xin = __bfloat1622float2(*x0);
        *x0 = __floats2bfloat162_rn(fmaf(fa[nj][0], sr.x, xin.x), fmaf(fa[nj][1], sr.y, xin.y));
      }
      if (r1 < p.S) {
        __nv_bfloat162* x1 = reinterpret_cast<__nv_bfloat162*>(X + rot_chunk(r1, wn * 12 + nj, 2 * C) + 4 * tq);
        const float2 xin = __bfloat1622float2(*x1);
        *x1 = __floats2bfloat162_rn(fmaf(fa[nj][2], sr.x, xin.x), fmaf(fa[nj][3], sr.y, xin.y));
      }
    }
  };
  // 16 rows of XN against this column warp's 32 rows of a 64-row weight block; converts to float with the
  // token and row scales while the block is still in its stage.
  auto project32 = [&](int8_t* stage, float (&out)[4][4]) {
    int acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0;
#pragma unroll
    for (int ks = 0; ks < 6; ++ks) {
      uint32_t a[4];
      ldm(a, at<IN_ROWS>(XN, wm * 16 + (lane & 15), ks * 32 + (lane >> 4) * 16));
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        uint32_t bb[4];
        ldm(bb, at<GRP>(stage, wn * 32 + half * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 32 + ((lane >> 3) & 1) * 16));
        mma_s8(acc[half * 2], a, bb[0], bb[1]);
        mma_s8(acc[half * 2 + 1], a, bb[2], bb[3]);
      }
    }
    const float* SW = reinterpret_cast<const float*>(stage + GRP * C);
    const float sx0 = SXV[r0], sx1 = SXV[r1];
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
      const float2 sw = *reinterpret_cast<const float2*>(SW + wn * 32 + nj * 8 + 2 * tq);
      out[nj][0] = (float)acc[nj][0] * (sx0 * sw.x);
      out[nj][1] = (float)acc[nj][1] * (sx0 * sw.y);
      out[nj][2] = (float)acc[nj][2] * (sx1 * sw.x);
      out[nj][3] = (float)acc[nj][3] * (sx1 * sw.y);
    }
  };
  // 16 rows of SG (64 channels) against this column warp's 96 rows of a [192][64] block, added to the sums
  // with the rows' SG scales.
  auto project_back = [&](int8_t* stage, float (&fa)[12][4]) {
    int ka[12][4];
#pragma unroll
    for (int j = 0; j < 12; ++j) ka[j][0] = ka[j][1] = ka[j][2] = ka[j][3] = 0;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a[4];
      ldm(a, at<IN_ROWS>(SG, wm * 16 + (lane & 15), ks * 32 + (lane >> 4) * 16));
#pragma unroll
      for (int pr = 0; pr < 6; ++pr) {
        uint32_t bb[4];
        ldm(bb, at<C>(stage, wn * 96 + pr * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 32 + ((lane >> 3) & 1) * 16));
        mma_s8(ka[pr * 2], a, bb[0], bb[1]);
        mma_s8(ka[pr * 2 + 1], a, bb[2], bb[3]);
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
  };
  // This column warp's 32 channels (values hs for 2 rows) of a 64-channel group to per-(row, group) INT8 in SG.
  // The two column warps exchange their maxima through MX; the caller's next_block() publishes SG.
  auto quantize_group = [&](const float (&hs)[4][4]) {
    float mx0 = 0.f, mx1 = 0.f;
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
      mx0 = fmaxf(mx0, fmaxf(fabsf(hs[nj][0]), fabsf(hs[nj][1])));
      mx1 = fmaxf(mx1, fmaxf(fabsf(hs[nj][2]), fabsf(hs[nj][3])));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    if (tq == 0) {
      MX[wn * IN_ROWS + r0] = mx0;
      MX[wn * IN_ROWS + r1] = mx1;
    }
    __syncthreads();
    const float pk0 = fmaxf(mx0, MX[(1 - wn) * IN_ROWS + r0]);
    const float pk1 = fmaxf(mx1, MX[(1 - wn) * IN_ROWS + r1]);
    const float inv0 = inverse_from_peak(pk0), inv1 = inverse_from_peak(pk1);
    if (wn == 0 && tq == 0) {
      SSG[r0] = scale_from_peak(pk0);
      SSG[r1] = scale_from_peak(pk1);
    }
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
      const int col = wn * 32 + nj * 8 + 2 * tq;
      *reinterpret_cast<uint16_t*>(at<IN_ROWS>(SG, r0, col)) =
          pack_s8x2(__float2int_rn(hs[nj][0] * inv0), __float2int_rn(hs[nj][1] * inv0));
      *reinterpret_cast<uint16_t*>(at<IN_ROWS>(SG, r1, col)) =
          pack_s8x2(__float2int_rn(hs[nj][2] * inv1), __float2int_rn(hs[nj][3] * inv1));
    }
  };

  // Q/K RMSNorm + affine + rotary embedding of this column warp's head, in place. z[nj][e] is dimension
  // 8 * nj + 2 * tq + (e & 1) of row r0 (e < 2) or r1; a rotary pair (d, d + 16) sits in one thread.
  // Returns the two rows' largest magnitudes over the head's 32 dimensions.
  auto norm_rotate = [&](float (&z)[4][4], const float* scale, const float* bias, const float (&cs)[2][2][4],
                         float& peak0, float& peak1) {
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
      s0 = fmaf(z[nj][0], z[nj][0], fmaf(z[nj][1], z[nj][1], s0));
      s1 = fmaf(z[nj][2], z[nj][2], fmaf(z[nj][3], z[nj][3], s1));
    }
    s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
    s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
    const float rs0 = rsqrtf(s0 * (1.0f / AT_D) + p.qk_eps), rs1 = rsqrtf(s1 * (1.0f / AT_D) + p.qk_eps);
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
      const float2 ga = *reinterpret_cast<const float2*>(scale + nj * 8 + 2 * tq);
      const float2 be = *reinterpret_cast<const float2*>(bias + nj * 8 + 2 * tq);
      z[nj][0] = fmaf(z[nj][0] * rs0, ga.x, be.x);
      z[nj][1] = fmaf(z[nj][1] * rs0, ga.y, be.y);
      z[nj][2] = fmaf(z[nj][2] * rs1, ga.x, be.x);
      z[nj][3] = fmaf(z[nj][3] * rs1, ga.y, be.y);
    }
    peak0 = peak1 = 0.f;
#pragma unroll
    for (int nj = 0; nj < 2; ++nj)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float co = cs[e >> 1][nj][2 * (e & 1)], si = cs[e >> 1][nj][2 * (e & 1) + 1];
        const float lo = z[nj][e], hi = z[nj + 2][e];
        z[nj][e] = fmaf(lo, co, -hi * si);
        z[nj + 2][e] = fmaf(hi, co, lo * si);
        const float m = fmaxf(fabsf(z[nj][e]), fabsf(z[nj + 2][e]));
        if (e < 2) peak0 = fmaxf(peak0, m); else peak1 = fmaxf(peak1, m);
      }
    peak0 = fmaxf(peak0, __shfl_xor_sync(0xffffffffu, peak0, 1));
    peak0 = fmaxf(peak0, __shfl_xor_sync(0xffffffffu, peak0, 2));
    peak1 = fmaxf(peak1, __shfl_xor_sync(0xffffffffu, peak1, 1));
    peak1 = fmaxf(peak1, __shfl_xor_sync(0xffffffffu, peak1, 2));
  };
  // INT8 codes of a rotated vector as the four words of an MMA A fragment: k position 4 * tq + i of the
  // first half (16 + 4 * tq + i of the second) is dimension 8 * (i >> 1) + 2 * tq + (i & 1) (+ 16). Queries
  // stay in registers in this form; keys are stored with their bytes in the same order.
  auto fragment_words = [&](const float (&z)[4][4], float inv0, float inv1, uint32_t (&w)[4]) {
    w[0] = pack_s8x4(__float2int_rn(z[0][0] * inv0), __float2int_rn(z[0][1] * inv0), __float2int_rn(z[1][0] * inv0), __float2int_rn(z[1][1] * inv0));
    w[1] = pack_s8x4(__float2int_rn(z[0][2] * inv1), __float2int_rn(z[0][3] * inv1), __float2int_rn(z[1][2] * inv1), __float2int_rn(z[1][3] * inv1));
    w[2] = pack_s8x4(__float2int_rn(z[2][0] * inv0), __float2int_rn(z[2][1] * inv0), __float2int_rn(z[3][0] * inv0), __float2int_rn(z[3][1] * inv0));
    w[3] = pack_s8x4(__float2int_rn(z[2][2] * inv1), __float2int_rn(z[2][3] * inv1), __float2int_rn(z[3][2] * inv1), __float2int_rn(z[3][3] * inv1));
  };

  load_block(0);
  for (int b = blockIdx.x; b < p.B; b += gridDim.x) {
    __syncthreads();  // the previous board has left X and every table
    if (p.stem) {
      // ---- Stem: 3x3 convolution of the observation planes plus a constant plane, as a product of the
      // board's patch matrix (cells x 9 taps x planes, zero outside the board) with INT8 weights.
      uint8_t* OBS = reinterpret_cast<uint8_t*>(SG);
      const uint8_t* ob = p.obs + (size_t)b * p.S * p.obs_ch;
#pragma unroll 1
      for (int i = tid; i < p.S * p.obs_ch; i += IN_THREADS) OBS[i] = ob[i];
      __syncthreads();
      {
        const int row = tid >> 2, part = tid & 3;
        const int planes = p.obs_ch + 1, height = p.S / p.W;
        const int cy = row / p.W, cx = row - cy * p.W;
        int tap = (part * 48) / planes, plane = part * 48 - tap * planes;
        // One byte of the patch row: tap `tap` (row-major 3x3) of plane `plane`; then step to the next byte.
        auto next_byte = [&]() -> uint32_t {
          uint32_t bit = 0u;
          if (row < p.S && tap < 9) {
            const int ty = (tap * 11) >> 5;  // tap / 3 for tap < 9
            const int yy = cy + ty - 1, xx = cx + (tap - ty * 3) - 1;
            if (yy >= 0 && yy < height && xx >= 0 && xx < p.W)
              bit = plane < p.obs_ch ? (uint32_t)(OBS[(yy * p.W + xx) * p.obs_ch + plane] != 0) : 1u;
          }
          if (++plane == planes) {
            plane = 0;
            ++tap;
          }
          return bit;
        };
#pragma unroll
        for (int i = 0; i < 3; ++i) {
          uint32_t w4[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const uint32_t b0 = next_byte(), b1 = next_byte(), b2 = next_byte(), b3 = next_byte();
            w4[j] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
          }
          *reinterpret_cast<uint4*>(at<IN_ROWS>(XN, row, part * 48 + i * 16)) = make_uint4(w4[0], w4[1], w4[2], w4[3]);
        }
        if (part == 0) SXV[row] = 1.0f;
      }
#pragma unroll 1
      for (int blk = 0; blk < IN_EDGE_BLOCKS; ++blk) {
        float z[4][4];
        project32(next_block(), z);  // the first entry publishes the patch matrix
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          const int chunk = blk * 8 + wn * 4 + nj;
          const float2 bias = *reinterpret_cast<const float2*>(p.aux + AX_STEM_BIAS + chunk * 8 + 2 * tq);
          if (r0 < p.S)
            *reinterpret_cast<__nv_bfloat162*>(X + rot_chunk(r0, chunk, 2 * C) + 4 * tq) =
                __floats2bfloat162_rn(z[nj][0] + bias.x, z[nj][1] + bias.y);
          if (r1 < p.S)
            *reinterpret_cast<__nv_bfloat162*>(X + rot_chunk(r1, chunk, 2 * C) + 4 * tq) =
                __floats2bfloat162_rn(z[nj][2] + bias.x, z[nj][3] + bias.y);
        }
      }
    } else {
      const char* xb = reinterpret_cast<const char*>(p.x) + (size_t)b * p.S * (2 * C);
#pragma unroll 1
      for (int i = tid; i < p.S * 24; i += IN_THREADS) {
        const int row = i / 24, chunk = i % 24;
        cp_async16(X + rot_chunk(row, chunk, 2 * C), xb + (size_t)row * (2 * C) + chunk * 16);
      }
      cp_async_commit();
    }

    for (int layer = 0; layer < p.layers; ++layer) {
      const float* table = p.tables + (size_t)layer * IN_TABLE;

      // ---- Attention sublayer: x += attention(xn Wqkv) Wout, two heads at a time (one per column warp).
      if (p.attention) {
        load_table(table, IN_ATT_TABLE);
        cp_async_wait<0>();
        __syncthreads();  // the stream (first layer) and the tables are in place; the previous sublayer has updated X
        norm_quantize(p.eps, false);
        float fa[12][4];
#pragma unroll
        for (int j = 0; j < 12; ++j) fa[j][0] = fa[j][1] = fa[j][2] = fa[j][3] = 0.f;
        for (int pair = 0; pair < 3; ++pair) {
          const int head = pair * 2 + wn;
          int8_t* KT = reinterpret_cast<int8_t*>(smem + IX_KT + wn * AT_TILE);
          int8_t* VT = reinterpret_cast<int8_t*>(smem + IX_VT + wn * AT_TILE);
          // Rotary (cos, sin) of this thread's 2 rows x 4 dimension pairs, the same for Q and K.
          float cs[2][2][4];
#pragma unroll
          for (int rr = 0; rr < 2; ++rr) {
            const int row = rr ? r1 : r0;
            const float* tr = p.trig + (((size_t)layer * p.S + (row < p.S ? row : 0)) * AT_H + head) * 32 + 4 * tq;
#pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
              const float4 t = *reinterpret_cast<const float4*>(tr + nj * 16);
              cs[rr][nj][0] = t.x; cs[rr][nj][1] = t.y; cs[rr][nj][2] = t.z; cs[rr][nj][3] = t.w;
            }
          }

          // V of the head: E4M3 tile, dimensions in natural order. Values saturate at 448; a projection of
          // RMS-normalized inputs stays far below that.
          float z[4][4];
          project32(next_block(), z);
#pragma unroll
          for (int nj = 0; nj < 4; ++nj) {
            *reinterpret_cast<uint16_t*>(at<IN_ROWS>(VT, r0, nj * 8 + 2 * tq)) = pack_e4m3x2(z[nj][0], z[nj][1]);
            *reinterpret_cast<uint16_t*>(at<IN_ROWS>(VT, r1, nj * 8 + 2 * tq)) = pack_e4m3x2(z[nj][2], z[nj][3]);
          }

          // K of the head: INT8 tile with one scale per (row, head). The next block's entry publishes V.
          float peak0, peak1;
          uint32_t words[4];
          project32(next_block(), z);
          norm_rotate(z, AFF + 2 * AT_D, AFF + 3 * AT_D, cs, peak0, peak1);
          fragment_words(z, inverse_from_peak(peak0), inverse_from_peak(peak1), words);
          *reinterpret_cast<uint32_t*>(at<IN_ROWS>(KT, r0, 4 * tq)) = words[0];
          *reinterpret_cast<uint32_t*>(at<IN_ROWS>(KT, r1, 4 * tq)) = words[1];
          *reinterpret_cast<uint32_t*>(at<IN_ROWS>(KT, r0, 16 + 4 * tq)) = words[2];
          *reinterpret_cast<uint32_t*>(at<IN_ROWS>(KT, r1, 16 + 4 * tq)) = words[3];
          if (tq == 0) {
            SK[wn * IN_ROWS + r0] = scale_from_peak(peak0);
            SK[wn * IN_ROWS + r1] = scale_from_peak(peak1);
          }

          // Q of the head stays in registers as the A fragment of the scores. This block's entry publishes K.
          project32(next_block(), z);
          norm_rotate(z, AFF, AFF + AT_D, cs, peak0, peak1);
          fragment_words(z, inverse_from_peak(peak0), inverse_from_peak(peak1), words);
          const float inv_sqrt_d = 0.17677669529663687f;
          int sa[12][4];
#pragma unroll
          for (int j = 0; j < 12; ++j) sa[j][0] = sa[j][1] = sa[j][2] = sa[j][3] = 0;
#pragma unroll
          for (int p2 = 0; p2 < 6; ++p2) {
            uint32_t bb[4];
            ldm(bb, at<IN_ROWS>(KT, p2 * 16 + (lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) * 16));
            mma_s8(sa[p2 * 2], words, bb[0], bb[1]);
            mma_s8(sa[p2 * 2 + 1], words, bb[2], bb[3]);
          }
          float pr[12][4];
          attn_softmax(sa, scale_from_peak(peak0) * inv_sqrt_d, scale_from_peak(peak1) * inv_sqrt_d, SK + wn * IN_ROWS, p.S, pr);

          // attended = P V, P straight from registers: k position kappa of a 32-key step is key
          // (kappa & 16) + 8 * ((kappa >> 1) & 1) + 2 * ((kappa >> 2) & 3) + (kappa & 1), and V's rows are read in that order.
          float oa[4][4];
#pragma unroll
          for (int j = 0; j < 4; ++j) oa[j][0] = oa[j][1] = oa[j][2] = oa[j][3] = 0.f;
          const int kappa = slot_token(lane);
          const int vkey = (kappa & 16) + 8 * ((kappa >> 1) & 1) + 2 * ((kappa >> 2) & 3) + (kappa & 1);
#pragma unroll
          for (int ks = 0; ks < 3; ++ks) {
            uint32_t a[4];
#pragma unroll
            for (int f = 0; f < 4; ++f) {
              const int nj = ks * 4 + (f & 2), e = (f & 1) * 2;  // fragment f: rows r0 (even f) / r1, first / second 16 keys
              a[f] = (uint32_t)pack_e4m3x2(pr[nj][e] * 256.0f, pr[nj][e + 1] * 256.0f) |
                     ((uint32_t)pack_e4m3x2(pr[nj + 1][e] * 256.0f, pr[nj + 1][e + 1] * 256.0f) << 16);
            }
#pragma unroll
            for (int cb = 0; cb < 2; ++cb) {
              uint32_t r[4];
              ldm_t(r, at<IN_ROWS>(VT, ks * 32 + vkey, cb * 16));
              mma_e4m3(oa[cb * 2], a, __byte_perm(r[0], r[1], 0x6420), __byte_perm(r[2], r[3], 0x6420));
              mma_e4m3(oa[cb * 2 + 1], a, __byte_perm(r[0], r[1], 0x7531), __byte_perm(r[2], r[3], 0x7531));
            }
          }

          // The pair's attended values (this warp: its head's 32 dimensions) to per-(row, pair) INT8 in SG.
          float av[2][2][4];  // [row][16-dimension chunk][4 consecutive dimensions]
          float mx0 = 0.f, mx1 = 0.f;
#pragma unroll
          for (int cb = 0; cb < 2; ++cb) {
            attn_quad(oa, cb, 0, 1.0f / 256.0f, av[0][cb]);
            attn_quad(oa, cb, 1, 1.0f / 256.0f, av[1][cb]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              mx0 = fmaxf(mx0, fabsf(av[0][cb][i]));
              mx1 = fmaxf(mx1, fabsf(av[1][cb][i]));
            }
          }
          mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
          mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
          mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
          mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
          if (tq == 0) {
            MX[wn * IN_ROWS + r0] = mx0;
            MX[wn * IN_ROWS + r1] = mx1;
          }
          __syncthreads();
          const float pk0 = fmaxf(mx0, MX[(1 - wn) * IN_ROWS + r0]);
          const float pk1 = fmaxf(mx1, MX[(1 - wn) * IN_ROWS + r1]);
          const float inv0 = inverse_from_peak(pk0), inv1 = inverse_from_peak(pk1);
          if (wn == 0 && tq == 0) {
            SSG[r0] = scale_from_peak(pk0);
            SSG[r1] = scale_from_peak(pk1);
          }
#pragma unroll
          for (int cb = 0; cb < 2; ++cb) {
            *reinterpret_cast<uint32_t*>(at<IN_ROWS>(SG, r0, wn * 32 + cb * 16 + 4 * tq)) =
                pack_s8x4(__float2int_rn(av[0][cb][0] * inv0), __float2int_rn(av[0][cb][1] * inv0),
                          __float2int_rn(av[0][cb][2] * inv0), __float2int_rn(av[0][cb][3] * inv0));
            *reinterpret_cast<uint32_t*>(at<IN_ROWS>(SG, r1, wn * 32 + cb * 16 + 4 * tq)) =
                pack_s8x4(__float2int_rn(av[1][cb][0] * inv1), __float2int_rn(av[1][cb][1] * inv1),
                          __float2int_rn(av[1][cb][2] * inv1), __float2int_rn(av[1][cb][3] * inv1));
          }
          project_back(next_block(), fa);  // the pair's slice of the output projection
        }
        __syncthreads();  // every warp has finished the last product: X may change
        add_residual(fa);
        __syncthreads();  // every thread has read this sublayer's row scales: the tables may change
      }

      // ---- FFN sublayer: x += down(silu(gate(xn)) * up(xn)).
      load_table(table + IN_ATT_TABLE, IN_FFN_TABLE);
      cp_async_wait<0>();
      __syncthreads();  // the stream (first layer) and the tables are in place; the previous sublayer has updated X
      norm_quantize(p.eps, false);
      float fa[12][4];
#pragma unroll
      for (int j = 0; j < 12; ++j) fa[j][0] = fa[j][1] = fa[j][2] = fa[j][3] = 0.f;
      for (int g = 0; g < groups; ++g) {
        float gate[4][4], up[4][4];
        project32(next_block(), gate);
        project32(next_block(), up);
#pragma unroll
        for (int nj = 0; nj < 4; ++nj)
#pragma unroll
          for (int e = 0; e < 4; ++e) gate[nj][e] = gate[nj][e] * sigmoid_f32(gate[nj][e]) * up[nj][e];
        quantize_group(gate);
        project_back(next_block(), fa);
      }
      __syncthreads();  // every warp has finished the last product: X may change
      add_residual(fa);
      __syncthreads();  // every thread has read this sublayer's row scales: the tables may change
    }

    if (!p.heads) {
      cp_async_wait<0>();  // with no layer to run, the stream itself may still be arriving
      __syncthreads();
      char* yb = reinterpret_cast<char*>(p.y) + (size_t)b * p.S * (2 * C);
#pragma unroll 1
      for (int i = tid; i < p.S * 24; i += IN_THREADS) {
        const int row = i / 24, chunk = i % 24;
        *reinterpret_cast<uint4*>(yb + (size_t)row * (2 * C) + chunk * 16) = *reinterpret_cast<const uint4*>(X + rot_chunk(row, chunk, 2 * C));
      }
      continue;
    }

    // ---- Heads. h = SiLU(final norm(x)) per-token INT8, then one product with the three 1x1 convolutions
    // (policy, pooling, value: 48 channels each, in three 64-row blocks). Their outputs replace the stream in
    // X as BF16 [cell][3 groups][48]; what follows is small and runs as plain loops.
    load_table(p.aux + AX_FINAL, 2 * C);
    cp_async_wait<0>();
    __syncthreads();
    norm_quantize(p.eps, true);
#pragma unroll 1
    for (int blk = 0; blk < IN_EDGE_BLOCKS; ++blk) {
      float z[4][4];
      project32(next_block(), z);  // after the first entry nothing reads X any more
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        const int chunk = wn * 4 + nj;
        if (chunk * 8 >= HEAD_C) continue;
        if (r0 < p.S)
          *reinterpret_cast<__nv_bfloat162*>(X + rot_chunk(r0, blk * 6 + chunk, 2 * C) + 4 * tq) = __floats2bfloat162_rn(z[nj][0], z[nj][1]);
        if (r1 < p.S)
          *reinterpret_cast<__nv_bfloat162*>(X + rot_chunk(r1, blk * 6 + chunk, 2 * C) + 4 * tq) = __floats2bfloat162_rn(z[nj][2], z[nj][3]);
      }
    }
    cp_async_wait<0>();
    __syncthreads();
    {
      float* POOL = MX;   // [pooling, value][mean[48], max[48]]
      float* GB = SSG;    // [48] pooled bias of the policy group
      float* HV = TAB;    // [128] hidden layer of the value head
      const float* aux = p.aux;
      const int K = p.K;
      const float* q_w = aux + AX_BINS;
      const float* q_b = q_w + K * HEAD_C;
      const float* pass_q_w = q_b + K;
      const float* pass_q_b = pass_q_w + K * 2 * HEAD_C;
      const float* vout_w = pass_q_b + K;
      const float* vout_b = vout_w + K * VAL_H;
      const float* support = vout_b + K;
      // 48 channels of one cell and group, to and from the BF16 tile.
      auto load_group = [&](int row, int group, float (&v)[48]) {
#pragma unroll
        for (int i = 0; i < 6; ++i)
          unpack_bf16x8_masked(*reinterpret_cast<const uint4*>(X + rot_chunk(row, group * 6 + i, 2 * C)), true, v + i * 8);
      };
      // RMSNorm + affine + SiLU of a 48-channel vector, rounding to BF16 where the model does.
      auto norm_silu = [&](float (&v)[48], const float* gb) {
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 48; ++i) ss = fmaf(v[i], v[i], ss);
        const float r = rsqrtf(ss * (1.0f / HEAD_C) + p.eps);
#pragma unroll
        for (int i = 0; i < 48; ++i) {
          const float n = bf16_round(fmaf(v[i] * r, gb[i], gb[HEAD_C + i]));
          v[i] = bf16_round(n * sigmoid_f32(n));
        }
      };
      auto softmax = [&](float (&l)[IN_MAX_BINS]) {
        float m = l[0], sum = 0.f;
        for (int k = 1; k < K; ++k) m = fmaxf(m, l[k]);
        for (int k = 0; k < K; ++k) {
          l[k] = __expf(l[k] - m);
          sum += l[k];
        }
        const float inv = 1.0f / sum;
        for (int k = 0; k < K; ++k) l[k] *= inv;
      };

      // The loops below read small tables from global memory. Each is unrolled so its loads are issued
      // together and their latency is paid once, and no thread runs a long chain while the others wait.
      float* VL = SXV;         // [K] value logits
      float* PQ = SXV + 32;    // [K] Q logits of the pass move

      // A. SiLU(norm) of the pooling and value groups, in place: one thread per (cell, group).
      {
        const int group = tid / IN_ROWS, row = tid % IN_ROWS;
        if ((group == 1 || group == 2) && row < p.S) {
          float v[48];
          load_group(row, group, v);
          norm_silu(v, aux + (group == 1 ? AX_NORM_G : AX_NORM_V));
#pragma unroll
          for (int i = 0; i < 6; ++i) *reinterpret_cast<uint4*>(X + rot_chunk(row, group * 6 + i, 2 * C)) = pack_bf16x8(v + i * 8);
        }
      }
      __syncthreads();
      // B. Mean and max over the board's cells: one thread per (group, channel).
      if (tid < 2 * HEAD_C) {
        const int group = 1 + tid / HEAD_C, c = tid % HEAD_C;
        float sum = 0.f, mx = -3.0e38f;
#pragma unroll 9
        for (int row = 0; row < p.S; ++row) {
          const float v = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(X + rot_chunk(row, group * 6 + (c >> 3), 2 * C))[c & 7]);
          sum += v;
          mx = fmaxf(mx, v);
        }
        POOL[(group - 1) * 2 * HEAD_C + c] = bf16_round(sum / (float)p.S);
        POOL[(group - 1) * 2 * HEAD_C + HEAD_C + c] = mx;
      }
      __syncthreads();
      // C. Dense layers on the pooled vectors: one output per thread, 96 terms each.
      {
        // Warps 0-1: pooled bias of the policy group. Warps 2-5: hidden layer of the value head.
        // Warp 6: policy logit (lane 0) and Q logits (lanes 1..K) of the pass move.
        const float* in = nullptr;
        const float* wt = nullptr;
        int stride = 0;
        if (tid < HEAD_C) {
          in = POOL; wt = aux + AX_LINEAR_G + tid; stride = HEAD_C;
        } else if (tid >= 64 && tid < 64 + VAL_H) {
          in = POOL + 2 * HEAD_C; wt = aux + AX_VALUE_L1 + (tid - 64); stride = VAL_H;
        } else if (p.A > p.S && tid == 192) {
          in = POOL; wt = aux + AX_PASS_POLICY; stride = 1;
        } else if (p.A > p.S && tid > 192 && tid <= 192 + K) {
          in = POOL; wt = pass_q_w + (tid - 193) * 2 * HEAD_C; stride = 1;
        }
        if (in != nullptr) {
          float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int j = 0; j < 2 * HEAD_C; ++j) acc[j & 3] = fmaf(in[j], wt[j * stride], acc[j & 3]);
          const float sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
          if (tid < HEAD_C) {
            GB[tid] = bf16_round(sum);
          } else if (tid < 64 + VAL_H) {
            const float n = bf16_round(sum + aux[AX_VALUE_L1 + 2 * HEAD_C * VAL_H + (tid - 64)]);
            HV[tid - 64] = bf16_round(n * sigmoid_f32(n));
          } else if (tid == 192) {
            p.logits[(size_t)b * p.A + p.S] = sum + aux[AX_PASS_POLICY + 2 * HEAD_C];
          } else {
            PQ[tid - 193] = sum + pass_q_b[tid - 193];
          }
        }
      }
      __syncthreads();
      // D. Per cell (warps 0-2): policy logit and Q belief. Lanes 0..K-1 of warp 4: the value logits.
      if (tid < p.S) {
        float v[48];
        load_group(tid, 0, v);
#pragma unroll
        for (int i = 0; i < 48; ++i) v[i] = bf16_round(v[i] + GB[i]);
        norm_silu(v, aux + AX_NORM_P);
        float pol = aux[AX_POLICY + HEAD_C];
#pragma unroll
        for (int i = 0; i < 48; ++i) pol = fmaf(v[i], aux[AX_POLICY + i], pol);
        p.logits[(size_t)b * p.A + tid] = pol;
        float l[IN_MAX_BINS];
#pragma unroll 1
        for (int k = 0; k < K; ++k) {
          float acc[4] = {q_b[k], 0.f, 0.f, 0.f};
#pragma unroll
          for (int i = 0; i < 48; ++i) acc[i & 3] = fmaf(v[i], q_w[k * HEAD_C + i], acc[i & 3]);
          l[k] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
        }
        softmax(l);
        float* out = p.action_probs + ((size_t)b * p.A + tid) * K;
        for (int k = 0; k < K; ++k) out[k] = l[k];
      } else if (tid >= 128 && tid < 128 + K) {
        const int k = tid - 128;
        float acc[4] = {vout_b[k], 0.f, 0.f, 0.f};
#pragma unroll
        for (int o = 0; o < VAL_H; ++o) acc[o & 3] = fmaf(HV[o], vout_w[k * VAL_H + o], acc[o & 3]);
        VL[k] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
      }
      __syncthreads();
      // E. The two beliefs that needed every bin's logit.
      if (tid == 128) {
        float l[IN_MAX_BINS];
        for (int k = 0; k < K; ++k) l[k] = VL[k];
        softmax(l);
        float mean = 0.f;
        for (int k = 0; k < K; ++k) {
          p.value_probs[(size_t)b * K + k] = l[k];
          mean = fmaf(l[k], support[k], mean);
        }
        p.value[b] = 2.0f * mean - 1.0f;
      } else if (tid == 192 && p.A > p.S) {
        float l[IN_MAX_BINS];
        for (int k = 0; k < K; ++k) l[k] = PQ[k];
        softmax(l);
        float* out = p.action_probs + ((size_t)b * p.A + p.S) * K;
        for (int k = 0; k < K; ++k) out[k] = l[k];
      }
    }
  }
  cp_async_wait<0>();  // the block prefetched for a board that does not come
}

inline cudaError_t launch_net_fwd(const NetFwd& p, cudaStream_t stream) {
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(net_fwd_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, NET_FWD_SMEM);
    configured = true;
  }
  const int grid = p.B < sm_count() ? p.B : sm_count();
  net_fwd_kernel<<<grid, IN_THREADS, NET_FWD_SMEM, stream>>>(p);
  return cudaGetLastError();
}

}  // namespace scacchi_kata_fused
