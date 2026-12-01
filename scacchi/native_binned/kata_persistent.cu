// Cooperative BF16 forward and reverse passes for the four-block 9x9 Kata trunk.
// Every CTA traverses the same stage sequence. Grid barriers protect cross-board
// weight reductions and activation lifetimes inside a single CUDA launch.
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <xla/ffi/api/ffi.h>

#include <algorithm>
#include <cstdint>
#include <string>

namespace kata_train {
namespace cg = cooperative_groups;
namespace wm = nvcuda::wmma;
using bf = __nv_bfloat16;
constexpr int S = 81, H = 6, D = 32, C = H * D, F = 512, T = 128;
constexpr int WeightCount = C * 3 * C + C * C + C * 2 * F + F * C;
constexpr int TapeWidth = 11 * C + 3 * F;
constexpr int ScratchWidth = 11 * C + 3 * F + H * S;
constexpr unsigned mask = 0xffffffffu;
__device__ int lane() { return threadIdx.x & 31; }
__device__ int warp() { return (blockIdx.x * blockDim.x + threadIdx.x) / 32; }
__device__ int warps() { return gridDim.x * blockDim.x / 32; }
__device__ int tid() { return blockIdx.x * blockDim.x + threadIdx.x; }
__device__ int threads() { return gridDim.x * blockDim.x; }
__device__ float warp_sum(float x) {
  for (int i = 16; i; i /= 2)
    x += __shfl_xor_sync(mask, x, i);
  return x;
}
__device__ float warp_max(float x) {
  for (int i = 16; i; i /= 2)
    x = fmaxf(x, __shfl_xor_sync(mask, x, i));
  return x;
}
__device__ bf roundbf(float x) { return __float2bfloat16(x); }

struct Weights {
  bf *qkv, *out, *gu, *down;
  __device__ Weights(bf* start) : qkv(start), out(qkv + C * 3 * C), gu(out + C * C), down(gu + C * 2 * F) {}
};
struct Tape {
  bf *x, *norm1, *raw, *rot, *attention, *mid, *norm2, *gu, *swi;
  __device__ Tape(bf* t, int n)
      : x(t),
        norm1(x + n * C),
        raw(norm1 + n * C),
        rot(raw + n * 3 * C),
        attention(rot + n * 3 * C),
        mid(attention + n * C),
        norm2(mid + n * C),
        gu(norm2 + n * C),
        swi(gu + n * 2 * F) {}
};
struct Scratch {
  bf *upstream, *mid, *norm, *gu, *swi, *attention, *rot, *raw, *dtrig, *ds;
  __device__ Scratch(bf* t, int n)
      : upstream(t),
        mid(upstream + n * C),
        norm(mid + n * C),
        gu(norm + n * C),
        swi(gu + n * 2 * F),
        attention(swi + n * F),
        rot(attention + n * C),
        raw(rot + n * 3 * C),
        dtrig(raw + n * 3 * C),
        ds(dtrig + n * C) {}
};
struct WarpTiles {
  alignas(32) bf a[256], b[256];
  alignas(32) float c[256];
};

// Cooperative warp GEMM. The row/column-major WMMA loads use aligned global
// data on interior tiles; edge tiles are zero-filled explicitly in shared memory.
template <bool TA = false, bool TB = false>
__device__ __noinline__ void gemm(const bf* a, const bf* b, bf* c, int m, int n, int k, WarpTiles* tiles,
                                  const bf* residual = nullptr) {
  WarpTiles& s = tiles[threadIdx.x / 32];
  int nt = (n + 15) / 16, mt = (m + 15) / 16;
  for (int tile = warp(); tile < mt * nt; tile += warps()) {
    int row = 16 * (tile / nt), col = 16 * (tile % nt);
    wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
    wm::fill_fragment(acc, 0.f);
    for (int off = 0; off < k; off += 16) {
      wm::fragment<wm::matrix_a, 16, 16, 16, bf, std::conditional_t<TA, wm::col_major, wm::row_major>> fa;
      wm::fragment<wm::matrix_b, 16, 16, 16, bf, std::conditional_t<TB, wm::col_major, wm::row_major>> fb;
      int lda = TA ? m : k, ldb = TB ? k : n;
      if (row + 16 <= m && off + 16 <= k && lda % 16 == 0)
        wm::load_matrix_sync(fa, a + (TA ? off * m + row : row * k + off), lda);
      else {
        for (int i = lane(); i < 256; i += 32) {
          int r = row + (TA ? i % 16 : i / 16), h = off + (TA ? i / 16 : i % 16);
          s.a[i] = (r < m && h < k) ? a[TA ? h * m + r : r * k + h] : roundbf(0);
        }
        __syncwarp();
        wm::load_matrix_sync(fa, s.a, 16);
      }
      if (col + 16 <= n && off + 16 <= k && ldb % 16 == 0)
        wm::load_matrix_sync(fb, b + (TB ? col * k + off : off * n + col), ldb);
      else {
        for (int i = lane(); i < 256; i += 32) {
          int h = off + (TB ? i % 16 : i / 16), j = col + (TB ? i / 16 : i % 16);
          s.b[i] = (j < n && h < k) ? b[TB ? j * k + h : h * n + j] : roundbf(0);
        }
        __syncwarp();
        wm::load_matrix_sync(fb, s.b, 16);
      }
      wm::mma_sync(acc, fa, fb, acc);
      __syncwarp();
    }
    wm::store_matrix_sync(s.c, acc, 16, wm::mem_row_major);
    __syncwarp();
    for (int i = lane(); i < 256; i += 32) {
      int r = row + i / 16, j = col + i % 16;
      if (r < m && j < n) {
        int idx = r * n + j;
        bf v = roundbf(s.c[i]);
        c[idx] = residual ? v + residual[idx] : v;
      }
    }
    __syncwarp();
  }
}

// Split the large batch/token reduction across warps, then combine partials
// in a fixed order. An expired backward activation supplies the scratch area.
__device__ __noinline__ void weight_gradient(const bf* x, const bf* dy, bf* dw, int rows, int cols,
                                             int tokens, bf* workspace, size_t workspace_elements,
                                             WarpTiles* tiles) {
  auto grid = cg::this_grid();
  int splits = min(64, min((tokens + 511) / 512, int(workspace_elements / (2LL * rows * cols))));
  if (splits < 2) {
    gemm<true, false>(x, dy, dw, rows, cols, tokens, tiles);
    return;
  }
  float* partial = reinterpret_cast<float*>(workspace);
  int tile_k = (tokens + 15) / 16, chunk = (tile_k + splits - 1) / splits;
  splits = (tile_k + chunk - 1) / chunk;
  int tiles_per = (rows / 16) * (cols / 16);
  WarpTiles& temp = tiles[threadIdx.x / 32];
  for (int work = warp(); work < tiles_per * splits; work += warps()) {
    int s = work / tiles_per, tile = work % tiles_per, row = (tile / (cols / 16)) * 16,
        col = (tile % (cols / 16)) * 16;
    wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
    wm::fill_fragment(acc, 0.f);
    for (int block = s * chunk; block < min((s + 1) * chunk, tile_k); block++) {
      int off = block * 16;
      wm::fragment<wm::matrix_a, 16, 16, 16, bf, wm::col_major> a;
      wm::fragment<wm::matrix_b, 16, 16, 16, bf, wm::row_major> b;
      if (off + 16 <= tokens) {
        wm::load_matrix_sync(a, x + off * rows + row, rows);
        wm::load_matrix_sync(b, dy + off * cols + col, cols);
      } else {
        for (int i = lane(); i < 256; i += 32) {
          int r = off + i / 16, j = i % 16;
          temp.a[i] = r < tokens ? x[r * rows + row + j] : roundbf(0);
          temp.b[i] = r < tokens ? dy[r * cols + col + j] : roundbf(0);
        }
        __syncwarp();
        wm::load_matrix_sync(a, temp.a, 16);
        wm::load_matrix_sync(b, temp.b, 16);
      }
      wm::mma_sync(acc, a, b, acc);
    }
    wm::store_matrix_sync(partial + s * rows * cols + row * cols + col, acc, cols, wm::mem_row_major);
  }
  grid.sync();
  for (int i = tid(); i < rows * cols; i += threads()) {
    float sum = 0;
    for (int s = 0; s < splits; s++)
      sum += partial[s * rows * cols + i];
    dw[i] = roundbf(sum);
  }
}

__device__ void norm_fwd(const bf* x, const float* ab, bf* y, int n) {
  for (int r = warp(); r < n; r += warps()) {
    float sq = 0;
    for (int j = lane(); j < C; j += 32) {
      float t = x[r * C + j];
      sq += t * t;
    }
    float inv = rsqrtf(warp_sum(sq) / C + 1.e-5f);
    for (int j = lane(); j < C; j += 32)
      y[r * C + j] = roundbf(float(x[r * C + j]) * inv * ab[j] + ab[C + j]);
  }
}
__device__ void norm_bwd(const bf* x, const bf* dy, const float* ab, const bf* residual, bf* dx, float* rms,
                         int n) {
  for (int r = warp(); r < n; r += warps()) {
    float sq = 0, dot = 0;
    for (int j = lane(); j < C; j += 32) {
      float z = x[r * C + j];
      sq += z * z;
      dot += z * float(dy[r * C + j]) * ab[j];
    }
    float inv = rsqrtf(warp_sum(sq) / C + 1.e-5f), corr = warp_sum(dot) * inv * inv / C;
    if (lane() == 0)
      rms[r] = inv;
    for (int j = lane(); j < C; j += 32) {
      int i = r * C + j;
      dx[i] = roundbf(inv * (float(dy[i]) * ab[j] - float(x[i]) * corr)) + residual[i];
    }
  }
}
// Tile over tokens and contiguous groups of 32 parameters. Each CTA reduces one
// tile locally. The second reduction combines a short row of partials per
// parameter, giving far more parallelism than one strided CTA per parameter.
template <bool QK>
__device__ void norm_parameters(const bf* x, const bf* dy, const float* rms, float* dout, int n,
                                float* scratch, float* partial) {
  constexpr int dim = QK ? D : C, groups = (QK ? 2 : 1) * dim / 32, count = groups * 32, rows_per_tile = 256;
  int rows = QK ? n * H : n, tiles = (rows + rows_per_tile - 1) / rows_per_tile;
  for (int task = blockIdx.x; task < tiles * groups; task += gridDim.x) {
    int tile = task / groups, group = task % groups, p = (group * 32) / dim, j = (group * 32 + lane()) % dim;
    float ds = 0, db = 0;
    int end = min(rows, (tile + 1) * rows_per_tile);
    for (int r = tile * rows_per_tile + threadIdx.x / 32; r < end; r += T / 32) {
      int i = QK ? (r / H) * 3 * C + p * C + (r % H) * D + j : r * C + j;
      float g = dy[i];
      ds += g * float(x[i]) * rms[QK ? r * 2 + p : r];
      db += g;
    }
    scratch[threadIdx.x] = ds;
    scratch[T + threadIdx.x] = db;
    __syncthreads();
    if (threadIdx.x < 32) {
      for (int w = 1; w < T / 32; w++) {
        ds += scratch[w * 32 + lane()];
        db += scratch[T + w * 32 + lane()];
      }
      int idx = tile * 2 * count + 2 * p * dim + j;
      partial[idx] = ds;
      partial[idx + dim] = db;
    }
    __syncthreads();
  }
  cg::this_grid().sync();
  for (int f = blockIdx.x; f < 2 * count; f += gridDim.x) {
    float a = 0;
    for (int t = threadIdx.x; t < tiles; t += T)
      a += partial[t * 2 * count + f];
    scratch[threadIdx.x] = a;
    __syncthreads();
    for (int st = T / 2; st; st /= 2) {
      if (threadIdx.x < st)
        scratch[threadIdx.x] += scratch[threadIdx.x + st];
      __syncthreads();
    }
    if (threadIdx.x == 0)
      dout[f] = scratch[0];
    __syncthreads();
  }
}

__device__ void rotate_fwd(Tape a, const float* ab, const bf* cs, int n) {
  for (int task = warp(); task < n * H; task += warps()) {
    int r = task / H, h = task % H, j = lane(), i = r * 3 * C + h * D + j;
    int ci = ((r % S) * H + h) * D + (j % 16) * 2;
    bf cos = cs[ci], sin = cs[ci + 1];
    for (int p = 0; p < 2; ++p) {
      float z = a.raw[i + p * C];
      float inv = rsqrtf(warp_sum(z * z) / D + 1.e-5f);
      bf x = roundbf(z * inv * ab[2 * p * D + j] + ab[(2 * p + 1) * D + j]);
      bf pair = roundbf(__shfl_xor_sync(mask, float(x), 16));
      a.rot[i + p * C] = j < 16 ? x * cos - pair * sin : x * cos + pair * sin;
    }
    a.rot[i + 2 * C] = a.raw[i + 2 * C];
  }
}
__device__ void rotate_bwd(Tape a, Scratch g, const float* ab, const bf* cs, float* invs, int n) {
  for (int task = warp(); task < n * H; task += warps()) {
    int r = task / H, h = task % H, j = lane(), i = r * 3 * C + h * D + j;
    int ci = ((r % S) * H + h) * D + (j % 16) * 2;
    bf cos = cs[ci], sin = cs[ci + 1];
    float dc = 0, ds = 0;
    for (int p = 0; p < 2; ++p) {
      float raw = a.raw[i + p * C];
      float inv = rsqrtf(warp_sum(raw * raw) / D + 1.e-5f);
      bf z = roundbf(raw * inv * ab[2 * p * D + j] + ab[(2 * p + 1) * D + j]);
      bf grad = g.rot[i + p * C], pair = roundbf(__shfl_xor_sync(mask, float(grad), 16));

      bf dz = j < 16 ? grad * cos + pair * sin : grad * cos - pair * sin;
      bf c_term = grad * z, s_term = j < 16 ? pair * z : -pair * z;
      dc += float(c_term) + __shfl_xor_sync(mask, float(c_term), 16);
      ds += float(s_term) + __shfl_xor_sync(mask, float(s_term), 16);
      float dnorm = float(dz) * ab[2 * p * D + j];
      float correction = warp_sum(dnorm * raw) * inv * inv / D;
      g.raw[i + p * C] = roundbf(inv * (dnorm - raw * correction));
      g.rot[i + p * C] = dz;
      if (j == 0)
        invs[task * 2 + p] = inv;
    }
    float dc_out = __shfl_sync(mask, dc, j / 2), ds_out = __shfl_sync(mask, ds, j / 2);
    g.dtrig[task * D + j] = roundbf(j % 2 == 0 ? dc_out : ds_out);
    g.raw[i + 2 * C] = g.rot[i + 2 * C];
  }
}
__device__ void trig_parameters(const bf* grad, bf* summed, int batch) {
  for (int i = tid(); i < S * C; i += threads()) {
    float v = 0;
    for (int b = 0; b < batch; ++b)
      v += float(grad[b * S * C + i]);
    summed[i] = roundbf(v);
  }
}
// Matrix views describe one board/head slice. Strides also express transpose,
// and permit BF16 tensor products while retaining FP32 softmax probabilities.
template <class Element>
struct BoardMatrix {
  Element* base;
  int board_stride, head_stride, row_stride, col_stride;
  __device__ Element& at(int group, int r, int c) const {
    return base[(group / H) * board_stride + (group % H) * head_stride + r * row_stride + c * col_stride];
  }
  __device__ BoardMatrix transpose() const {
    return {base, board_stride, head_stride, col_stride, row_stride};
  }
};
__device__ BoardMatrix<bf> positions(bf* x, int width) { return {x, S * width, D, width, 1}; }
template <class E>
__device__ BoardMatrix<E> scores(E* x) {
  return {x, H * S * S, S, H * S, 1};
}

template <class A, class B, class O>
__device__ __noinline__ void board_product(BoardMatrix<A> lhs, BoardMatrix<B> rhs, BoardMatrix<O> dst, int m,
                                           int n, int k, int batch, WarpTiles* tiles, float scale = 1.f) {
  WarpTiles& temp = tiles[threadIdx.x / 32];
  const int nc = (n + 15) / 16, tiles_per = nc * ((m + 15) / 16);
  for (int task = warp(); task < batch * H * tiles_per; task += warps()) {
    int group = task / tiles_per, tile = task % tiles_per, row = 16 * (tile / nc), col = 16 * (tile % nc);
    wm::fragment<wm::accumulator, 16, 16, 16, float> out;
    wm::fill_fragment(out, 0.f);
    for (int off = 0; off < k; off += 16) {
      for (int i = lane(); i < 256; i += 32) {
        int r = i / 16, c = i % 16;
        temp.a[i] =
            (row + r < m && off + c < k) ? roundbf(float(lhs.at(group, row + r, off + c))) : roundbf(0);
        temp.b[i] =
            (off + r < k && col + c < n) ? roundbf(float(rhs.at(group, off + r, col + c))) : roundbf(0);
      }
      __syncwarp();
      wm::fragment<wm::matrix_a, 16, 16, 16, bf, wm::row_major> a;
      wm::fragment<wm::matrix_b, 16, 16, 16, bf, wm::row_major> b;
      wm::load_matrix_sync(a, temp.a, 16);
      wm::load_matrix_sync(b, temp.b, 16);
      wm::mma_sync(out, a, b, out);
      __syncwarp();
    }
    wm::store_matrix_sync(temp.c, out, 16, wm::mem_row_major);
    __syncwarp();
    for (int i = lane(); i < 256; i += 32) {
      int r = row + i / 16, c = col + i % 16;
      if (r < m && c < n)
        dst.at(group, r, c) = temp.c[i] * scale;
    }
    __syncwarp();
  }
}
__device__ void probability_transform(float* probs, const float* dp, bf* ds, int rows) {
  for (int row = warp(); row < rows; row += warps()) {
    int off = row * S;
    if (!dp) {
      float maximum = -INFINITY;
      for (int i = lane(); i < S; i += 32)
        maximum = fmaxf(maximum, probs[off + i]);
      maximum = warp_max(maximum);
      float total = 0.f, numerator[3];
      for (int i = lane(); i < S; i += 32) {
        float x = expf(probs[off + i] - maximum);
        total += x;
        numerator[i / 32] = x;
      }
      float inv = 1.f / warp_sum(total);
      for (int i = lane(); i < S; i += 32)
        probs[off + i] = numerator[i / 32] * inv;
    } else {
      float dot = 0.f;
      for (int i = lane(); i < S; i += 32)
        dot += dp[off + i] * probs[off + i];
      dot = warp_sum(dot);
      for (int i = lane(); i < S; i += 32)
        ds[off + i] = roundbf(probs[off + i] * (dp[off + i] - dot) * rsqrtf(float(D)));
    }
  }
}

__device__ void swiglu_fwd(Tape a, int n) {
  for (int i = tid(); i < n * F; i += threads()) {
    int j = (i / F) * 2 * F + i % F;
    float x = a.gu[j];
    bf sig = roundbf(1.f / (1.f + expf(-x)));
    a.swi[i] = (a.gu[j] * sig) * a.gu[j + F];
  }
}
__device__ void swiglu_bwd(Tape a, Scratch g, int n) {
  for (int i = tid(); i < n * F; i += threads()) {
    int j = (i / F) * 2 * F + i % F;
    bf x = a.gu[j], sig = roundbf(1.f / (1.f + expf(-float(x))));
    bf gate = x * sig, dy = g.swi[i] * a.gu[j + F];
    g.gu[j] = dy * (sig + (x * sig) * (roundbf(1) - sig));
    g.gu[j + F] = g.swi[i] * gate;
  }
}

struct Args {
  int batch, layers;
  bf *x, *w, *cs, *out, *tape, *dout, *dx, *dw, *dcs, *scratch;
  float *ab, *qkab, *probs, *dab, *dqkab, *invs;
};
template <bool Backward>
__global__ void __launch_bounds__(T, 4) persistent(Args p) {
  cg::grid_group grid = cg::this_grid();
  __shared__ WarpTiles tiles[T / 32];
  __shared__ float reduce[2 * T];
  const int n = p.batch * S;
  if (!Backward) {
    for (int i = tid(); i < n * C; i += threads())
      p.tape[i] = p.x[i];
    grid.sync();
  } else {
    for (int i = tid(); i < n * C; i += threads())
      p.scratch[i] = p.dout[i];
    grid.sync();
  }
  for (int iter = 0; iter < p.layers; ++iter) {
    int l = Backward ? p.layers - 1 - iter : iter;
    Tape a(p.tape + int64_t(l) * n * TapeWidth, n);
    Weights w(p.w + l * WeightCount);
    const float *ab = p.ab + l * 4 * C, *qab = p.qkab + l * 4 * D;
    bf* cs = p.cs + l * S * C;
    float* probs = p.probs + int64_t(l) * n * H * S;
    if constexpr (!Backward) {
      norm_fwd(a.x, ab, a.norm1, n);
      grid.sync();
      gemm(a.norm1, w.qkv, a.raw, n, 3 * C, C, tiles);
      grid.sync();
      rotate_fwd(a, qab, cs, n);
      grid.sync();
      board_product(positions(a.rot, 3 * C), positions(a.rot + C, 3 * C).transpose(), scores(probs), S, S, D,
                    p.batch, tiles, rsqrtf(float(D)));
      grid.sync();
      probability_transform(probs, nullptr, nullptr, n * H);
      grid.sync();
      board_product(scores(probs), positions(a.rot + 2 * C, 3 * C), positions(a.attention, C), S, D, S,
                    p.batch, tiles);
      grid.sync();
      gemm(a.attention, w.out, a.mid, n, C, C, tiles, a.x);
      grid.sync();
      norm_fwd(a.mid, ab + 2 * C, a.norm2, n);
      grid.sync();
      gemm(a.norm2, w.gu, a.gu, n, 2 * F, C, tiles);
      grid.sync();
      swiglu_fwd(a, n);
      grid.sync();
      bf* dest = (l + 1 == p.layers) ? p.out : p.tape + int64_t(l + 1) * n * TapeWidth;
      gemm(a.swi, w.down, dest, n, C, F, tiles, a.mid);
      grid.sync();
    } else {
      Scratch g(p.scratch, n);
      Weights dw(p.dw + l * WeightCount);
      float *dab = p.dab + l * 4 * C, *dqab = p.dqkab + l * 4 * D;
      gemm<false, true>(g.upstream, w.down, g.swi, n, F, C, tiles);
      weight_gradient(a.swi, g.upstream, dw.down, F, C, n, g.gu, size_t(n) * 2 * F, tiles);
      grid.sync();
      swiglu_bwd(a, g, n);
      grid.sync();
      gemm<false, true>(g.gu, w.gu, g.norm, n, C, 2 * F, tiles);
      weight_gradient(a.norm2, g.gu, dw.gu, C, 2 * F, n, g.raw, size_t(n) * 3 * C, tiles);
      grid.sync();
      norm_bwd(a.mid, g.norm, ab + 2 * C, g.upstream, g.mid, p.invs, n);
      grid.sync();
      norm_parameters<false>(a.mid, g.norm, p.invs, dab + 2 * C, n, reduce, reinterpret_cast<float*>(g.swi));
      grid.sync();
      gemm<false, true>(g.mid, w.out, g.attention, n, C, C, tiles);
      weight_gradient(a.attention, g.mid, dw.out, C, C, n, g.raw, size_t(n) * 3 * C, tiles);
      grid.sync();
      float* dp = reinterpret_cast<float*>(g.gu);
      board_product(positions(g.attention, C), positions(a.rot + 2 * C, 3 * C).transpose(), scores(dp), S, S,
                    D, p.batch, tiles);
      grid.sync();
      probability_transform(probs, dp, g.ds, n * H);
      grid.sync();
      board_product(scores(g.ds), positions(a.rot + C, 3 * C), positions(g.rot, 3 * C), S, D, S, p.batch,
                    tiles);
      board_product(scores(g.ds).transpose(), positions(a.rot, 3 * C), positions(g.rot + C, 3 * C), S, D, S,
                    p.batch, tiles);
      board_product(scores(probs).transpose(), positions(g.attention, C), positions(g.rot + 2 * C, 3 * C), S,
                    D, S, p.batch, tiles);
      grid.sync();
      rotate_bwd(a, g, qab, cs, p.invs, n);
      grid.sync();
      norm_parameters<true>(a.raw, g.rot, p.invs, dqab, n, reduce, reinterpret_cast<float*>(g.swi));
      trig_parameters(g.dtrig, p.dcs + l * S * C, p.batch);
      grid.sync();
      gemm<false, true>(g.raw, w.qkv, g.norm, n, C, 3 * C, tiles);
      weight_gradient(a.norm1, g.raw, dw.qkv, C, 3 * C, n, g.gu, size_t(n) * 2 * F, tiles);
      grid.sync();
      norm_bwd(a.x, g.norm, ab, g.mid, l ? g.upstream : p.dx, p.invs, n);
      grid.sync();
      norm_parameters<false>(a.x, g.norm, p.invs, dab, n, reduce, reinterpret_cast<float*>(g.swi));
      grid.sync();
    }
  }
}
}  // namespace kata_train
namespace ffi = xla::ffi;
namespace {
using namespace kata_train;
using Buf = ffi::AnyBuffer;
using Out = ffi::Result<Buf>;
template <class X>
X* ptr(const Buf& b) {
  return static_cast<X*>(b.untyped_data());
}

bool valid(const Buf& buf, ffi::DataType t, std::initializer_list<int64_t> shape) {
  auto dims = buf.dimensions();
  return buf.element_type() == t && dims.size() == shape.size() &&
         std::equal(dims.begin(), dims.end(), shape.begin());
}

template <bool Backward>
ffi::Error launch(cudaStream_t stream, Args& a) {
  int dev, sm, cooperative, active;
  cudaError_t err = cudaGetDevice(&dev);
  if (err == cudaSuccess)
    err = cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev);
  if (err == cudaSuccess)
    err = cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, dev);
  if (err == cudaSuccess && !cooperative)
    return ffi::Error::InvalidArgument("device lacks cooperative grid launch");
  if (err == cudaSuccess)
    err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, persistent<Backward>, T, 0);
  void* args[] = {&a};
  if (err == cudaSuccess)
    err = cudaLaunchCooperativeKernel((void*)persistent<Backward>, sm * active, T, args, 0, stream);
  return err == cudaSuccess ? ffi::Error::Success() : ffi::Error::Internal(cudaGetErrorString(err));
}
constexpr auto BF = ffi::DataType::BF16, FP = ffi::DataType::F32;
bool inputs(Args& a, Buf x, Buf w, Buf ab, Buf qab, Buf cs) {
  if (x.dimensions().size() != 3 || w.dimensions().size() != 2)
    return false;
  int64_t b = x.dimensions()[0], l = w.dimensions()[0];
  if (b < 1 || b > 8192 || l < 1 || l > 4 || !valid(x, BF, {b, S, C}) || !valid(w, BF, {l, WeightCount}) ||
      !valid(ab, FP, {l, 4, C}) || !valid(qab, FP, {l, 4, D}) || !valid(cs, BF, {l, S, H, D / 2, 2}))
    return false;
  a.batch = b;
  a.layers = l;
  a.x = ptr<bf>(x);
  a.w = ptr<bf>(w);
  a.ab = ptr<float>(ab);
  a.qkab = ptr<float>(qab);
  a.cs = ptr<bf>(cs);
  return true;
}
ffi::Error forward(cudaStream_t stream, Buf x, Buf w, Buf ab, Buf qab, Buf cs, Out y, Out tape, Out probs) {
  Args a{};
  if (!inputs(a, x, w, ab, qab, cs))
    return ffi::Error::InvalidArgument("invalid persistent trunk inputs");
  if (!valid(*y, BF, {a.batch, S, C}) || !valid(*tape, BF, {a.layers, a.batch, S, TapeWidth}) ||
      !valid(*probs, FP, {a.layers, a.batch, S, H, S}))
    return ffi::Error::InvalidArgument("invalid forward outputs");
  a.out = ptr<bf>(*y);
  a.tape = ptr<bf>(*tape);
  a.probs = ptr<float>(*probs);
  return launch<false>(stream, a);
}
ffi::Error backward(cudaStream_t stream, Buf x, Buf w, Buf ab, Buf qab, Buf cs, Buf tape, Buf probs, Buf dout,
                    Out dx, Out dw, Out dab, Out dqab, Out dcs, Out scratch, Out invs) {
  Args a{};
  if (!inputs(a, x, w, ab, qab, cs))
    return ffi::Error::InvalidArgument("invalid persistent trunk inputs");
  if (!valid(tape, BF, {a.layers, a.batch, S, TapeWidth}) ||
      !valid(probs, FP, {a.layers, a.batch, S, H, S}) || !valid(dout, BF, {a.batch, S, C}) ||
      !valid(*dx, BF, {a.batch, S, C}) || !valid(*dw, BF, {a.layers, WeightCount}) ||
      !valid(*dab, FP, {a.layers, 4, C}) || !valid(*dqab, FP, {a.layers, 4, D}) ||
      !valid(*dcs, BF, {a.layers, S, H, D / 2, 2}) || !valid(*scratch, BF, {a.batch, S, ScratchWidth}) ||
      !valid(*invs, FP, {a.batch, S, H, 2}))
    return ffi::Error::InvalidArgument("invalid backward operands or outputs");
  a.tape = ptr<bf>(tape);
  a.probs = ptr<float>(probs);
  a.dout = ptr<bf>(dout);
  a.dx = ptr<bf>(*dx);
  a.dw = ptr<bf>(*dw);
  a.dab = ptr<float>(*dab);
  a.dqkab = ptr<float>(*dqab);
  a.dcs = ptr<bf>(*dcs);
  a.scratch = ptr<bf>(*scratch);
  a.invs = ptr<float>(*invs);
  return launch<true>(stream, a);
}
}  // namespace
XLA_FFI_DEFINE_HANDLER_SYMBOL(ScacchiPersistentTrunkForward, forward,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<Buf>()
                                  .Arg<Buf>()
                                  .Arg<Buf>()
                                  .Arg<Buf>()
                                  .Arg<Buf>()
                                  .Ret<Buf>()
                                  .Ret<Buf>()
                                  .Ret<Buf>());
XLA_FFI_DEFINE_HANDLER_SYMBOL(ScacchiPersistentTrunkBackward, backward,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<Buf>()
                                  .Arg<Buf>()
                                  .Arg<Buf>()
                                  .Arg<Buf>()
                                  .Arg<Buf>()
                                  .Arg<Buf>()
                                  .Arg<Buf>()
                                  .Arg<Buf>()
                                  .Ret<Buf>()
                                  .Ret<Buf>()
                                  .Ret<Buf>()
                                  .Ret<Buf>()
                                  .Ret<Buf>()
                                  .Ret<Buf>()
                                  .Ret<Buf>());
