// What would one fused kernel per direction for the whole attention sublayer cost? Three probes:
//
//   split     the INT8/FP8 attention core's forward in two: Q/K/V preparation only, and the head loop
//             only (scores, softmax, value product), to see which part carries the instructions.
//   warps     the head loop with 1, 2 and 3 CTAs of six warps per SM: what more warps per SM buy.
//   skeleton  the memory movements of a fused kernel with no arithmetic at all: per board, the BF16
//             inputs from global memory, every weight block from the L2 cache, the BF16 outputs and
//             (backward) the weight-gradient operands. This is the floor that memory alone sets.
//
//   nvcc -O3 -std=c++17 -gencode=arch=compute_120a,code=sm_120a -I scacchi/native_binned \
//        scripts/sm120_constraints/attention_fusion_probe.cu -o attention_fusion_probe
//   ./attention_fusion_probe <split|warps|skeleton> [boards] [reps]       (KATA_COLD=1 flushes the L2 cache first)
#include "kata_fused.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace scacchi_kata_fused;

__global__ void flush_kernel(uint32_t* buf, size_t words) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < words; i += (size_t)gridDim.x * blockDim.x) buf[i] += 1u;
}

// ---- split: preparation only -------------------------------------------------------------------
__global__ void __launch_bounds__(AT_THREADS, 1) prep_only_kernel(AttnFwd p) {
  extern __shared__ __align__(128) char smem[];
  float* AFF = reinterpret_cast<float*>(smem + AT_AFF);
  const int tid = threadIdx.x;
  for (int i = tid; i < AT_COMMON / 4; i += AT_THREADS) reinterpret_cast<uint32_t*>(smem)[i] = 0u;
  __syncthreads();
  if (tid < 4 * AT_D) AFF[tid] = p.affine[tid];
  for (int b = blockIdx.x; b < p.B; b += gridDim.x) {
    const __nv_bfloat16* board = p.qkv + (size_t)b * p.S * (AT_TOKEN / 2);
    __syncthreads();
    attn_qk_rows<true>(board, p.trig, smem, p.S, p.eps,
                       [](bool, int, int, int, int, const float*, const float*, const float*, const float*, float) {});
    attn_v_rows(board, smem, p.S);
  }
  __syncthreads();
  if (tid < 64) reinterpret_cast<int8_t*>(p.out)[blockIdx.x * 64 + tid] = smem[AT_QT + tid * 37] ^ smem[AT_VT + tid * 41];
}

// ---- split / warps: the head loop only, N CTAs per SM, two resident heads ----------------------
constexpr int HP_Q = 0;
constexpr int HP_K = HP_Q + 2 * AT_TILE;
constexpr int HP_V = HP_K + 2 * AT_TILE;
constexpr int HP_P = HP_V + 2 * AT_TILE;
constexpr int HP_SQ = HP_P + AT_ROWS * AT_ROWS;
constexpr int HP_SK = HP_SQ + 2 * AT_ROWS * 4;
constexpr int HP_SMEM = HP_SK + 2 * AT_ROWS * 4;

template <int N>
__global__ void __launch_bounds__(AT_THREADS, N) heads_kernel(const int8_t* tiles, float* sink, int B, int S) {
  extern __shared__ __align__(128) char smem[];
  int8_t* PT = reinterpret_cast<int8_t*>(smem + HP_P);
  float* SQ = reinterpret_cast<float*>(smem + HP_SQ);
  float* SK = reinterpret_cast<float*>(smem + HP_SK);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gq = lane >> 2, tq = lane & 3;
  const int r0 = warp * 16 + gq, r1 = r0 + 8;
  for (int i = tid; i < HP_P; i += AT_THREADS) smem[i] = tiles[i];   // Q, K (INT8) and V (E4M3) of two heads
  for (int i = tid; i < 2 * AT_ROWS; i += AT_THREADS) SQ[i] = SK[i] = 0.02f;
  __syncthreads();
  float check = 0.f;
  for (int b = blockIdx.x; b < B; b += gridDim.x) {
    for (int h = 0; h < AT_H; ++h) {
      const int hr = h & 1;
      float pr[12][4];
      attn_scores_softmax(reinterpret_cast<int8_t*>(smem + HP_Q + hr * AT_TILE), reinterpret_cast<int8_t*>(smem + HP_K + hr * AT_TILE),
                          SQ + hr * AT_ROWS, SK + hr * AT_ROWS, S, pr);
#pragma unroll
      for (int nj = 0; nj < 12; ++nj) {
        const int key = nj * 8 + 2 * tq;
        *reinterpret_cast<uint16_t*>(at<AT_ROWS>(PT, r0, key)) = pack_e4m3x2(pr[nj][0] * 256.0f, pr[nj][1] * 256.0f);
        *reinterpret_cast<uint16_t*>(at<AT_ROWS>(PT, r1, key)) = pack_e4m3x2(pr[nj][2] * 256.0f, pr[nj][3] * 256.0f);
      }
      __syncwarp();
      const int8_t* VT = reinterpret_cast<const int8_t*>(smem + HP_V + hr * AT_TILE);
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
      for (int cb = 0; cb < 2; ++cb)
#pragma unroll
        for (int second = 0; second < 2; ++second) {
          float v[4];
          attn_quad(oa, cb, second, 1.0f / 256.0f, v);
          check += (float)(bf16x2_bits(v[0], v[1]) & 0xff) + (float)(bf16x2_bits(v[2], v[3]) & 0xff);  // the BF16 conversions of the output
        }
    }
  }
  sink[(size_t)blockIdx.x * AT_THREADS + tid] = check;
}

// ---- skeleton: only the memory movements of a fused sublayer kernel ----------------------------
struct Skeleton {
  const char* in;      // [inputs][boards][81][384 B] BF16 tensors read per board (x; and dy in the backward)
  const char* w;       // [blocks][12288 B] weight blocks, read from the L2 cache for every board
  char* out;           // [boards][81][384 B] BF16 result
  char* ops;           // weight-gradient operands written per board (backward), a region the size of one chunk
  int B;
  int inputs;
  int blocks;
  int op_lines;        // 128-byte lines of operands per board
  int op_boards;       // boards the operand region holds
};
constexpr int SK_THREADS = 384;                 // 12 warps: six row warps x two column warps
constexpr int SK_BOARD = 81 * 384;              // bytes of one BF16 board tensor: 243 lines
constexpr int SK_WBLOCK = 64 * 192;             // one weight block
constexpr int SK_SMEM = 2 * SK_BOARD + 2 * SK_WBLOCK;

__global__ void __launch_bounds__(SK_THREADS, 1) skeleton_kernel(Skeleton p) {
  extern __shared__ __align__(128) char smem[];
  char* IN = smem;
  char* W = smem + 2 * SK_BOARD;
  const int tid = threadIdx.x;
  uint32_t check = 0;
  for (int b = blockIdx.x; b < p.B; b += gridDim.x) {
    __syncthreads();   // the previous board has been copied out
#pragma unroll 1
    for (int t = 0; t < p.inputs; ++t)
      for (int i = tid; i < SK_BOARD / 16; i += SK_THREADS)
        cp_async16(IN + t * SK_BOARD + i * 16, p.in + ((size_t)t * p.B + b) * SK_BOARD + i * 16);
    for (int i = tid; i < SK_WBLOCK / 16; i += SK_THREADS) cp_async16(W + i * 16, p.w + i * 16);
    cp_async_commit();
    for (int blk = 0; blk < p.blocks; ++blk) {
      const int stage = blk & 1;
      if (blk + 1 < p.blocks)
        for (int i = tid; i < SK_WBLOCK / 16; i += SK_THREADS)
          cp_async16(W + (stage ^ 1) * SK_WBLOCK + i * 16, p.w + (size_t)(blk + 1) * SK_WBLOCK + i * 16);
      cp_async_commit();
      cp_async_wait<1>();
      __syncthreads();
      check += *reinterpret_cast<const uint32_t*>(W + stage * SK_WBLOCK + (tid % (SK_WBLOCK / 4)) * 4);
      __syncthreads();   // as the product of this block would end
    }
    cp_async_wait<0>();
    __syncthreads();
    for (int i = tid; i < SK_BOARD / 16; i += SK_THREADS)
      *reinterpret_cast<uint4*>(p.out + (size_t)b * SK_BOARD + i * 16) = *reinterpret_cast<const uint4*>(IN + i * 16);
    char* ops = p.ops + (size_t)(b % p.op_boards) * p.op_lines * 128;
    for (int i = tid; i < p.op_lines * 8; i += SK_THREADS)
      *reinterpret_cast<uint4*>(ops + (size_t)i * 16) = *reinterpret_cast<const uint4*>(IN + (i % (SK_BOARD / 16)) * 16);
  }
  if (tid == 0) *reinterpret_cast<uint32_t*>(p.out) ^= check & 1u;
}

template <class Tp>
static Tp* dev(size_t count, int kind) {
  Tp* p = nullptr;
  cudaMalloc(&p, count * sizeof(Tp));
  std::vector<Tp> host(count);
  if (kind == 1) for (auto& v : host) v = static_cast<Tp>(rand() % 255 - 127);
  if (kind == 2) for (auto& v : host) v = static_cast<Tp>(rand() % 120);   // valid E4M3 codes below the NaN pattern
  cudaMemcpy(p, host.data(), count * sizeof(Tp), cudaMemcpyHostToDevice);
  return p;
}
static __nv_bfloat16* dev_bf16(size_t count) {
  __nv_bfloat16* p = nullptr;
  cudaMalloc(&p, count * 2);
  std::vector<uint16_t> host(count);
  for (auto& v : host) {
    const float f = (rand() % 2001 - 1000) / 500.0f;
    uint32_t bits; memcpy(&bits, &f, 4);
    v = static_cast<uint16_t>(bits >> 16);
  }
  cudaMemcpy(p, host.data(), count * 2, cudaMemcpyHostToDevice);
  return p;
}

template <class Fn>
static double time_us(Fn launch, int reps) {
  static const bool cold = getenv("KATA_COLD") != nullptr && atoi(getenv("KATA_COLD")) != 0;
  static uint32_t* scratch = nullptr;
  const size_t words = (size_t)192 << 18;
  if (cold && scratch == nullptr) scratch = dev<uint32_t>(words, 0);
  double total_ms = 0;
  cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
  for (int r = -3; r < reps; ++r) {
    if (cold) flush_kernel<<<4096, 256>>>(scratch, words);
    cudaEventRecord(s);
    launch();
    cudaEventRecord(e); cudaEventSynchronize(e);
    float ms = 0; cudaEventElapsedTime(&ms, s, e);
    if (r >= 0) total_ms += ms;
  }
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) printf("CUDA error: %s\n", cudaGetErrorString(err));
  return total_ms * 1e3 / reps;
}

template <int N>
static double run_heads(const int8_t* tiles, float* sink, int boards, int reps) {
  cudaFuncSetAttribute(heads_kernel<N>, cudaFuncAttributeMaxDynamicSharedMemorySize, HP_SMEM);
  return time_us([&] { heads_kernel<N><<<N * sm_count(), AT_THREADS, HP_SMEM>>>(tiles, sink, boards, 81); }, reps);
}

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "split";
  const int boards = argc > 2 ? atoi(argv[2]) : 1024;
  const int reps = argc > 3 ? atoi(argv[3]) : 30;
  const int M = boards * 81;
  if (mode == "split" || mode == "warps" || mode == "heads1" || mode == "heads2" || mode == "heads3") {
    std::vector<int8_t> host(HP_P);
    for (int i = 0; i < HP_P; ++i) host[i] = i < HP_V ? (int8_t)(rand() % 255 - 127) : (int8_t)(rand() % 120);
    int8_t* tiles = nullptr; cudaMalloc(&tiles, HP_P); cudaMemcpy(tiles, host.data(), HP_P, cudaMemcpyHostToDevice);
    float* sink = dev<float>((size_t)3 * sm_count() * AT_THREADS, 0);
    if (mode == "split") {
      AttnFwd f{};
      f.qkv = dev_bf16((size_t)M * 576);
      std::vector<float> aff(4 * 32), trig(81 * 6 * 32);
      for (int i = 0; i < 4 * 32; ++i) aff[i] = (i / 32) % 2 == 0 ? 1.5f + 0.01f * (i % 7) : 0.05f * ((i % 5) - 2);
      for (int i = 0; i < 81 * 6 * 16; ++i) { const float a = 0.37f * i; trig[2 * i] = cosf(a); trig[2 * i + 1] = sinf(a); }
      float* daff = nullptr; cudaMalloc(&daff, aff.size() * 4); cudaMemcpy(daff, aff.data(), aff.size() * 4, cudaMemcpyHostToDevice);
      float* dtrig = nullptr; cudaMalloc(&dtrig, trig.size() * 4); cudaMemcpy(dtrig, trig.data(), trig.size() * 4, cudaMemcpyHostToDevice);
      f.affine = daff; f.trig = dtrig;
      f.out = dev<__nv_bfloat16>((size_t)M * 192, 0);
      f.B = boards; f.S = 81; f.eps = 1e-5f;
      cudaFuncSetAttribute(prep_only_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, AT_COMMON);
      printf("preparation only (Q/K norm, rotation, INT8; V to E4M3)  %7.1f us\n",
             time_us([&] { prep_only_kernel<<<sm_count(), AT_THREADS, AT_COMMON>>>(f); }, reps));
      printf("head loop only (scores, softmax, value product)        %7.1f us\n", run_heads<1>(tiles, sink, boards, reps));
      printf("whole forward core                                     %7.1f us\n", time_us([&] { launch_attn_fwd(f, 0); }, reps));
    } else if (mode != "warps") {   // one variant, for the profiler
      const double us = mode == "heads1" ? run_heads<1>(tiles, sink, boards, reps)
                        : mode == "heads2" ? run_heads<2>(tiles, sink, boards, reps) : run_heads<3>(tiles, sink, boards, reps);
      printf("%s  %7.1f us\n", mode.c_str(), us);
    } else {
      printf("head loop, 1 CTA  per SM ( 6 warps)  %7.1f us\n", run_heads<1>(tiles, sink, boards, reps));
      printf("head loop, 2 CTAs per SM (12 warps)  %7.1f us\n", run_heads<2>(tiles, sink, boards, reps));
      printf("head loop, 3 CTAs per SM (18 warps)  %7.1f us\n", run_heads<3>(tiles, sink, boards, reps));
    }
  }
  if (mode == "skeleton") {
    cudaFuncSetAttribute(skeleton_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SK_SMEM);
    const int op_boards = 2 * sm_count() * 128 / 81;   // the size of one weight-gradient chunk
    Skeleton p{};
    p.in = reinterpret_cast<const char*>(dev_bf16((size_t)2 * M * 192));
    p.w = reinterpret_cast<const char*>(dev<int8_t>((size_t)144 * SK_WBLOCK, 1));
    p.out = reinterpret_cast<char*>(dev<__nv_bfloat16>((size_t)M * 192, 0));
    p.ops = reinterpret_cast<char*>(dev<int8_t>((size_t)op_boards * 1024 * 128, 0));
    p.B = boards; p.op_boards = op_boards;
    auto run = [&](const char* name, int inputs, int blocks, int op_lines) {
      p.inputs = inputs; p.blocks = blocks; p.op_lines = op_lines;
      const double us = time_us([&] { skeleton_kernel<<<sm_count(), SK_THREADS, SK_SMEM>>>(p); }, reps);
      printf("%-58s %7.1f us\n", name, us);
    };
    run("forward: x in, 12 weight blocks, y out", 1, 12, 0);
    run("forward without weights", 1, 1, 0);
    run("backward: x and dy in, 21 weight blocks, dx and operands out", 2, 21, 1024);
    run("backward without operands", 2, 21, 0);
    run("backward without weights", 2, 1, 1024);
    // A whole board-resident inference trunk: 4 layers x 36 weight blocks, read once per board.
    run("inference trunk: x in, 144 weight blocks, y out", 1, 144, 0);
    run("inference trunk without weights", 1, 1, 0);
  }
  return 0;
}
