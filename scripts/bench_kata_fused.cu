// Standalone timing driver for the fused INT8 training kernels (also the target for Nsight Compute).
//   nvcc -O3 -std=c++17 -gencode=arch=compute_120a,code=sm_120a -I scacchi/native_binned scripts/bench_kata_fused.cu -o bench_kata_fused
//   ./bench_kata_fused ffn_fwd [boards] [reps]
#include "kata_fused.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifndef DW_WA
#define DW_WA 2  // matches DW_ATTN in kata_fused_ffi.cu
#endif
using namespace scacchi_kata_fused;

template <class Tp>
static Tp* dev(size_t count, int kind) {  // kind 0: zeros, 1: random int8, 2: small floats, 3: bf16 noise
  Tp* p = nullptr;
  cudaMalloc(&p, count * sizeof(Tp));
  std::vector<Tp> host(count);
  if (kind == 1) for (auto& v : host) v = static_cast<Tp>(rand() % 255 - 127);
  if (kind == 2) for (auto& v : host) v = static_cast<Tp>(0.005f + 0.01f * (rand() % 100) / 100.0f);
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

// With KATA_COLD=1 every timed launch starts with nothing in the L2 cache: a kernel first streams
// through a buffer twice the size of the cache. In a training graph the inputs of a kernel are
// usually between this and the warm case (the same buffers reused back to back).
__global__ void flush_kernel(uint32_t* buf, size_t words) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < words; i += (size_t)gridDim.x * blockDim.x) buf[i] += 1u;
}

template <class Fn>
static double time_us(Fn launch, int reps) {
  static const bool cold = getenv("KATA_COLD") != nullptr && atoi(getenv("KATA_COLD")) != 0;
  static uint32_t* scratch = nullptr;
  const size_t words = (size_t)192 << 18;  // 192 MB
  if (cold && scratch == nullptr) scratch = dev<uint32_t>(words, 0);
  auto flush = [&] { if (cold) flush_kernel<<<4096, 256>>>(scratch, words); };
  for (int i = 0; i < 3; ++i) { flush(); launch(); }
  cudaDeviceSynchronize();
  cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
  double total_ms = 0;
  if (!cold) {
    cudaEventRecord(s);
    for (int r = 0; r < reps; ++r) launch();
    cudaEventRecord(e); cudaEventSynchronize(e);
    float ms = 0; cudaEventElapsedTime(&ms, s, e);
    total_ms = ms;
  } else {
    for (int r = 0; r < reps; ++r) {
      flush();
      cudaEventRecord(s);
      launch();
      cudaEventRecord(e); cudaEventSynchronize(e);
      float ms = 0; cudaEventElapsedTime(&ms, s, e);
      total_ms += ms;
    }
  }
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) printf("CUDA error: %s\n", cudaGetErrorString(err));
  return total_ms * 1e3 / reps;
}

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "ffn_fwd";
  const int boards = argc > 2 ? atoi(argv[2]) : 1024;
  const int reps = argc > 3 ? atoi(argv[3]) : 50;
  const int M = boards * 81, F = 512;
  if (mode == "ffn_fwd") {
    FfnFwd p{};
    p.x = dev_bf16((size_t)M * C);
    p.gamma = dev<float>(C, 2); p.beta = dev<float>(C, 2);
    p.wgu = dev<int8_t>((size_t)2 * F * C, 1); p.sgu = dev<float>(2 * F, 2);
    p.wd = dev<int8_t>((size_t)C * F, 1); p.sd = dev<float>(C, 2);
    p.y = dev_bf16((size_t)M * C); p.xnq = dev<int8_t>((size_t)((M + T - 1) / T) * T * C, 0);
    p.sx = dev<float>(M, 0); p.rstd = dev<float>(M, 0); p.gu = dev<uint8_t>((size_t)M * 2 * F, 0);
    p.M = M; p.F = F; p.eps = 1e-5f;
    const double us = time_us([&] { launch_ffn_fwd(p, 0); }, reps);
    const double ops = 2.0 * M * C * (2.0 * F) + 2.0 * M * F * C;
    printf("ffn_fwd  boards=%d  %.1f us  %.1f TOPS (gate/up + down)\n", boards, us, ops / us / 1e6);
  }
  if (mode == "ffn_bwd" || mode == "bwd_only" || mode == "dw_gu" || mode == "dw_d") {
    const int mult = argc > 4 ? atoi(argv[4]) : 1;  // weight-gradient chunk, in multiples of the SM count
    const int n_tiles = (M + T - 1) / T, chunk = n_tiles < sm_count() * mult ? n_tiles : sm_count() * mult;
    const int groups = F / GRP;
    FfnBwd p{};
    p.dy = dev_bf16((size_t)M * C);
    p.sx = dev<float>(M, 2);
    p.gu = dev<uint8_t>((size_t)M * 2 * F, 0);
    p.wdt = dev<int8_t>((size_t)F * C, 1); p.swdt = dev<float>(F, 2);
    p.wgt = dev<int8_t>((size_t)C * 2 * F, 1); p.swgt = dev<float>(C, 2);
    p.dxn = dev_bf16((size_t)M * C);
    p.dyq = dev<int8_t>((size_t)chunk * T * C, 1);
    p.spq = dev<int8_t>((size_t)chunk * T * 2 * F, 1);
    p.ts = dev<float>(chunk * 2 * groups, 2);
    p.dgq = dev<int8_t>((size_t)chunk * T * 2 * F, 1);
    p.tg = dev<float>(chunk * groups, 2);
    p.M = M; p.F = F; p.seed = dev<uint32_t>(1, 0); p.stochastic = 1;
    const int8_t* xnq = dev<int8_t>((size_t)n_tiles * T * C, 1);
    float* dwgu = dev<float>((size_t)2 * F * C, 0);
    float* dwd = dev<float>((size_t)2 * F * C, 0);
    const size_t part = (size_t)C * dw_splits(2 * F, 4, chunk) * 2 * F;
    float* partial = dev<float>(part, 0);
    auto run = [&](bool do_bwd, bool do_gu, bool do_d) {
      for (int tile0 = 0; tile0 < n_tiles; tile0 += chunk) {
        const int nt = std::min(chunk, n_tiles - tile0);
        p.tile0 = tile0; p.n_tiles = nt;
        if (do_bwd) launch_ffn_bwd(p, 0);
        DwGemm d{};
        d.n_tiles = nt; d.partial = partial;
        d.P = p.dgq; d.Q = xnq + (size_t)tile0 * T * C; d.tscale = p.tg; d.NP = 2 * F; d.GP = 128;
        if (do_gu) launch_dw<4>(d, dwgu, tile0 > 0, 0);
        d.P = p.spq; d.Q = p.dyq; d.tscale = p.ts; d.NP = 2 * F; d.GP = GRP;
        if (do_d) launch_dw<4>(d, dwd, tile0 > 0, 0);
      }
    };
    const double ops_bwd = 2.0 * M * C * F + 2.0 * M * (2.0 * F) * C, ops_gu = 2.0 * M * (2.0 * F) * C, ops_d = 2.0 * M * F * C;
    if (mode == "ffn_bwd") {
      const double us = time_us([&] { run(true, true, true); }, reps);
      printf("ffn_bwd (all)  boards=%d  %.1f us  %.1f TOPS (dS, dx, both weight gradients)\n", boards, us, (ops_bwd + ops_gu + ops_d) / us / 1e6);
    }
    if (mode == "ffn_bwd" || mode == "bwd_only") {
      const double us = time_us([&] { run(true, false, false); }, reps);
      printf("  token-local kernel   %.1f us  %.1f TOPS\n", us, ops_bwd / us / 1e6);
    }
    if (mode == "ffn_bwd" || mode == "dw_gu") {
      const double us = time_us([&] { run(false, true, false); }, reps);
      printf("  dW gate/up           %.1f us  %.1f TOPS\n", us, ops_gu / us / 1e6);
    }
    if (mode == "ffn_bwd" || mode == "dw_d") {
      const double us = time_us([&] { run(false, false, true); }, reps);
      printf("  dW down              %.1f us  %.1f TOPS\n", us, ops_d / us / 1e6);
    }
  }
  if (mode.rfind("proj", 0) == 0) {
    // Attention projections: proj (all), proj_qkv_fwd, proj_out_fwd, proj_out_bwd, proj_out_dw, proj_qkv_bwd, proj_qkv_dw.
    const int mult = argc > 4 ? atoi(argv[4]) : 1;  // weight-gradient chunk, in multiples of the SM count
    const int n_tiles = (M + T - 1) / T, chunk = n_tiles < sm_count() * mult ? n_tiles : sm_count() * mult;
    QkvFwd qf{};
    qf.x = dev_bf16((size_t)M * C);
    qf.gamma = dev<float>(C, 2); qf.beta = dev<float>(C, 2);
    qf.w = dev<int8_t>((size_t)QKV * C, 1); qf.sw = dev<float>(QKV, 2);
    qf.qkv = dev_bf16((size_t)M * QKV);
    qf.xnq = dev<int8_t>((size_t)n_tiles * T * C, 0);
    qf.sx = dev<float>(M, 2); qf.rstd = dev<float>(M, 0);
    qf.M = M; qf.eps = 1e-5f;
    OutFwd of{};
    of.att = dev_bf16((size_t)M * C); of.x = qf.x;
    of.w = dev<int8_t>((size_t)C * C, 1); of.sw = dev<float>(C, 2);
    of.y = dev_bf16((size_t)M * C); of.M = M;
    OutBwd ob{};
    ob.dy = dev_bf16((size_t)M * C); ob.att = of.att;
    ob.wt = of.w; ob.swt = of.sw;
    ob.datt = dev_bf16((size_t)M * C);
    ob.dyq = dev<int8_t>((size_t)chunk * T * C, 1); ob.atq = dev<int8_t>((size_t)chunk * T * 2 * C, 1);
    ob.ts = dev<float>(2 * chunk, 2);
    ob.M = M; ob.seed = dev<uint32_t>(1, 0); ob.stochastic = 1;
    QkvBwd qb{};
    qb.dqkv = dev_bf16((size_t)M * QKV); qb.sx = dev<float>(M, 2);
    qb.wt = qf.w; qb.swt = of.sw;
    qb.dxn = dev_bf16((size_t)M * C);
    qb.dqq = dev<int8_t>((size_t)chunk * T * QKV, 1); qb.tq = dev<float>(chunk * QBLOCKS, 2);
    qb.M = M; qb.seed = ob.seed; qb.stochastic = 1;
    const int8_t* xnq = dev<int8_t>((size_t)n_tiles * T * C, 1);
    float* dwo = dev<float>((size_t)2 * C * C, 0);
    float* dwq = dev<float>((size_t)QKV * C, 0);
    constexpr int WA = DW_WA;
    float* partial = dev<float>((size_t)C * std::max((size_t)dw_splits(QKV, WA, chunk) * QKV, (size_t)dw_splits(2 * C, WA, chunk) * 2 * C), 0);
    auto out_bwd = [&](bool token, bool dw) {
      for (int tile0 = 0; tile0 < n_tiles; tile0 += chunk) {
        ob.tile0 = tile0; ob.n_tiles = std::min(chunk, n_tiles - tile0);
        if (token) launch_out_bwd(ob, 0);
        DwGemm d{};
        d.n_tiles = ob.n_tiles; d.partial = partial; d.P = ob.atq; d.Q = ob.dyq; d.tscale = ob.ts; d.NP = 2 * C; d.GP = C;
        if (dw) launch_dw<WA>(d, dwo, tile0 > 0, 0);
      }
    };
    auto qkv_bwd = [&](bool token, bool dw) {
      for (int tile0 = 0; tile0 < n_tiles; tile0 += chunk) {
        qb.tile0 = tile0; qb.n_tiles = std::min(chunk, n_tiles - tile0);
        if (token) launch_qkv_bwd(qb, 0);
        DwGemm d{};
        d.n_tiles = qb.n_tiles; d.partial = partial; d.P = qb.dqq; d.Q = xnq + (size_t)tile0 * T * C; d.tscale = qb.tq;
        d.NP = QKV; d.GP = QBLK;
        if (dw) launch_dw<WA>(d, dwq, tile0 > 0, 0);
      }
    };
    const bool all = mode == "proj";
    double total = 0;
    auto report = [&](const char* name, double us) { printf("  %-22s %7.1f us\n", name, us); total += us; };
    if (all || mode == "proj_qkv_fwd") report("qkv forward", time_us([&] { launch_qkv_fwd(qf, 0); }, reps));
    if (all || mode == "proj_out_fwd") report("out forward", time_us([&] { launch_out_fwd(of, 0); }, reps));
    if (all || mode == "proj_out_bwd") report("out backward (tokens)", time_us([&] { out_bwd(true, false); }, reps));
    if (all || mode == "proj_out_dw") report("out weight gradient", time_us([&] { out_bwd(false, true); }, reps));
    if (all || mode == "proj_qkv_bwd") report("qkv backward (tokens)", time_us([&] { qkv_bwd(true, false); }, reps));
    if (all || mode == "proj_qkv_dw") report("qkv weight gradient", time_us([&] { qkv_bwd(false, true); }, reps));
    if (all) printf("  %-22s %7.1f us  (boards=%d)\n", "projections total", total, boards);
  }
  if (mode == "attn_fwd" || mode == "attn_bwd") {
    const int S = 81;
    AttnFwd f{};
    f.qkv = dev_bf16((size_t)M * 576);
    std::vector<float> aff(4 * 32), trig(S * 6 * 32);
    for (int i = 0; i < 4 * 32; ++i) aff[i] = (i / 32) % 2 == 0 ? 1.5f + 0.01f * (i % 7) : 0.05f * ((i % 5) - 2);
    for (int i = 0; i < S * 6 * 16; ++i) { const float a = 0.37f * i; trig[2 * i] = cosf(a); trig[2 * i + 1] = sinf(a); }
    float* daff = nullptr; cudaMalloc(&daff, aff.size() * 4); cudaMemcpy(daff, aff.data(), aff.size() * 4, cudaMemcpyHostToDevice);
    float* dtrig = nullptr; cudaMalloc(&dtrig, trig.size() * 4); cudaMemcpy(dtrig, trig.data(), trig.size() * 4, cudaMemcpyHostToDevice);
    f.affine = daff; f.trig = dtrig;
    f.out = dev<__nv_bfloat16>((size_t)M * 192, 0);
    f.B = boards; f.S = S; f.eps = 1e-5f;
    if (mode == "attn_fwd") {
      const double us = time_us([&] { launch_attn_fwd(f, 0); }, reps);
      printf("attn_fwd  boards=%d  %.1f us\n", boards, us);
    } else {
      AttnBwd b{};
      b.qkv = f.qkv; b.affine = daff; b.trig = dtrig;
      b.dout = dev_bf16((size_t)M * 192);
      b.dqkv = dev<__nv_bfloat16>((size_t)M * 576, 0);
      b.dparams = dev<float>((size_t)sm_count() * AT_THREADS * 32, 0);
      uint32_t* seed = dev<uint32_t>(1, 0);
      b.seed = seed; b.B = boards; b.S = S; b.W = 9; b.eps = 1e-5f; b.stochastic = 1;
      const double us = time_us([&] { launch_attn_bwd(b, 0); }, reps);
      printf("attn_bwd  boards=%d  %.1f us\n", boards, us);
    }
  }
  return 0;
}
