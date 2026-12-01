// Standalone timing driver for the board-resident inference network (also the target for Nsight Compute).
//   nvcc -O3 -std=c++17 -gencode=arch=compute_120a,code=sm_120a -I scacchi/native_binned scripts/bench_kata_infer.cu -o bench_kata_infer
//   ./bench_kata_infer [boards] [reps] [attention 0|1] [weight misalignment in bytes] [stem 0|1] [heads 0|1]
#include "kata_fused_infer.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace scacchi_kata_fused;

template <class Tp>
static Tp* to_device(const std::vector<Tp>& host, size_t extra = 0, size_t offset = 0) {
  char* d = nullptr;
  cudaMalloc(&d, host.size() * sizeof(Tp) + extra);
  cudaMemset(d, 0, host.size() * sizeof(Tp) + extra);
  cudaMemcpy(d + offset, host.data(), host.size() * sizeof(Tp), cudaMemcpyHostToDevice);
  return reinterpret_cast<Tp*>(d + offset);
}

int main(int argc, char** argv) {
  const int boards = argc > 1 ? atoi(argv[1]) : 2048;
  const int reps = argc > 2 ? atoi(argv[2]) : 30;
  const int attention = argc > 3 ? atoi(argv[3]) : 1;
  const int misalign = argc > 4 ? atoi(argv[4]) : 0;   // bytes the weight stream is shifted off a 128-byte boundary
  const int stem = argc > 5 ? atoi(argv[5]) : 1;
  const int heads = argc > 6 ? atoi(argv[6]) : 1;
  const int S = 81, L = 4, F = 512, planes = 17, K = 9, A = 82;
  const int per_layer = IN_ATT_BLOCKS + 3 * (F / GRP), blocks = 2 * IN_EDGE_BLOCKS + L * per_layer;
  NetFwd p{};
  {
    std::vector<uint16_t> x((size_t)boards * S * C);
    for (auto& v : x) { const float f = (rand() % 2001 - 1000) / 500.0f; uint32_t bits; memcpy(&bits, &f, 4); v = (uint16_t)(bits >> 16); }
    p.x = reinterpret_cast<const __nv_bfloat16*>(to_device(x));
    p.y = reinterpret_cast<__nv_bfloat16*>(to_device(std::vector<uint16_t>(x.size())));
    std::vector<uint8_t> obs((size_t)boards * S * planes);
    for (auto& v : obs) v = rand() % 5 == 0;
    p.obs = to_device(obs);
  }
  {  // weight stream: random codes, row scales in each block's tail
    std::vector<int8_t> host((size_t)blocks * IN_WBLK);
    for (int blk = 0; blk < blocks; ++blk) {
      int8_t* b = host.data() + (size_t)blk * IN_WBLK;
      for (int i = 0; i < GRP * C; ++i) b[i] = (int8_t)(rand() % 255 - 127);
      float scales[64];
      for (float& s : scales) s = 0.0005f + 0.001f * (rand() % 100) / 100.0f;
      memcpy(b + GRP * C, scales, 256);
    }
    p.w = to_device(host, 128, misalign);
  }
  {
    std::vector<float> tables((size_t)L * IN_TABLE, 0.01f);
    for (int l = 0; l < L; ++l) {
      float* t = tables.data() + (size_t)l * IN_TABLE;
      for (int i = 0; i < C; ++i) { t[i] = 1.0f + 0.01f * (i % 7); t[IN_ATT_TABLE + i] = 1.0f + 0.01f * (i % 5); }           // gammas
      for (int i = 0; i < 128; ++i) t[3 * C + i] = (i / 32) % 2 == 0 ? 1.5f + 0.01f * (i % 7) : 0.05f * ((i % 5) - 2);       // Q/K affine
    }
    p.tables = to_device(tables);
    std::vector<float> trig((size_t)L * S * 6 * 32);
    for (size_t i = 0; i < trig.size() / 2; ++i) { const float a = 0.37f * i; trig[2 * i] = cosf(a); trig[2 * i + 1] = sinf(a); }
    p.trig = to_device(trig);
    std::vector<float> aux(aux_floats(K));
    for (size_t i = 0; i < aux.size(); ++i) aux[i] = 0.02f * ((int)(i * 2654435761u % 101) - 50) / 50.0f;
    for (int i = 0; i < C; ++i) aux[AX_FINAL + i] = 1.0f;
    for (int g = 0; g < 3; ++g) for (int i = 0; i < HEAD_C; ++i) aux[AX_NORM_P + g * 2 * HEAD_C + i] = 1.0f;
    p.aux = to_device(aux);
  }
  p.logits = to_device(std::vector<float>((size_t)boards * A));
  p.value = to_device(std::vector<float>(boards));
  p.value_probs = to_device(std::vector<float>((size_t)boards * K));
  p.action_probs = to_device(std::vector<float>((size_t)boards * A * K));
  p.B = boards; p.S = S; p.W = 9; p.L = L; p.F = F; p.obs_ch = planes; p.A = A; p.K = K;
  p.eps = 1e-5f; p.qk_eps = 1e-5f; p.attention = attention; p.stem = stem; p.heads = heads; p.layers = L;
  for (int i = 0; i < 3; ++i) launch_net_fwd(p, 0);
  cudaDeviceSynchronize();
  cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
  cudaEventRecord(s);
  for (int r = 0; r < reps; ++r) launch_net_fwd(p, 0);
  cudaEventRecord(e); cudaEventSynchronize(e);
  float ms = 0; cudaEventElapsedTime(&ms, s, e);
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) printf("CUDA error: %s\n", cudaGetErrorString(err));
  printf("network (stem=%d heads=%d attention=%d)  boards=%d  %.1f us per call  %.3f us per board\n", stem, heads, attention, boards,
         ms * 1e3 / reps, ms * 1e3 / reps / boards);
  return 0;
}
