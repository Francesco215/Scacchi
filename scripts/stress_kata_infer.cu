// Determinism stress for the board-resident inference kernel: runs it repeatedly on a model written by
// scripts/dump_kata_net.py, with another kernel scribbling over every SM's shared memory between runs, and
// compares every output byte with the first run. A read of shared memory the kernel did not write, or a
// race between warps, shows up as a difference.
//   nvcc -O3 -std=c++17 -gencode=arch=compute_120a,code=sm_120a -I scacchi/native_binned scripts/stress_kata_infer.cu -o stress_kata_infer
//   ./stress_kata_infer <dump dir> <stem 0|1> <heads 0|1> <attention 0|1> <layers> [runs 30] [scribble 0|1] [boards]
// KATA_STRESS_OUT=<file> also writes the first run's outputs, to compare two builds of the kernel with cmp.
// Use models whose layers differ (a dump of a real or randomly initialized model): a driver that fills
// every layer's tables with the same values cannot see one layer's table overwriting another's.
#include "kata_fused_infer.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
using namespace scacchi_kata_fused;
template <class Tp> static std::vector<Tp> read_file(const std::string& path) {
  FILE* f = fopen(path.c_str(), "rb"); if (!f) { printf("missing %s\n", path.c_str()); exit(1); }
  fseek(f, 0, SEEK_END); const long n = ftell(f); fseek(f, 0, SEEK_SET);
  std::vector<Tp> v(n / sizeof(Tp)); if (fread(v.data(), sizeof(Tp), v.size(), f) != v.size()) exit(1); fclose(f); return v;
}
template <class Tp> static Tp* to_device(const std::vector<Tp>& host, int offset = 0) {
  char* d = nullptr; cudaMalloc(&d, host.size() * sizeof(Tp) + 4096); cudaMemcpy(d + offset, host.data(), host.size() * sizeof(Tp), cudaMemcpyHostToDevice);
  return reinterpret_cast<Tp*>(d + offset);
}
// Fills all of an SM's shared memory with a pattern that changes from run to run. The word written to
// `sink` only keeps the stores from being optimized away.
__global__ void scribble(unsigned seed, unsigned* sink) {
  extern __shared__ unsigned sm[];
  unsigned s = seed * 2654435761u + blockIdx.x * 40503u + threadIdx.x;
  for (int i = threadIdx.x; i < NET_FWD_SMEM / 4; i += blockDim.x) { s = s * 1664525u + 1013904223u; sm[i] = s; }
  __syncthreads();
  if (threadIdx.x == 0) sink[blockIdx.x] = sm[(blockIdx.x * 97 + 13) % (NET_FWD_SMEM / 4)];
}
static void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) { printf("%s failed: %s\n", what, cudaGetErrorString(e)); exit(2); }
}
int main(int argc, char** argv) {
  const std::string dir = argv[1];
  const int stem = atoi(argv[2]), heads = atoi(argv[3]), attention = atoi(argv[4]), layers = atoi(argv[5]);
  const int runs = argc > 6 ? atoi(argv[6]) : 30, pollute = argc > 7 ? atoi(argv[7]) : 1, use = argc > 8 ? atoi(argv[8]) : 0;
  int B, S, W, L, F, P, A, K; float eps, qk_eps;
  { FILE* f = fopen((dir + "/meta.txt").c_str(), "r"); if (fscanf(f, "%d %d %d %d %d %d %d %d %f %f", &B, &S, &W, &L, &F, &P, &A, &K, &eps, &qk_eps) != 10) exit(1); fclose(f); }
  if (use > 0 && use < B) B = use;
  NetFwd p{};
  auto obs = read_file<uint8_t>(dir + "/obs.bin");
  auto x = read_file<uint16_t>(dir + "/x.bin");
  p.obs = to_device(obs);
  p.x = reinterpret_cast<const __nv_bfloat16*>(to_device(x));
  p.w = to_device(read_file<int8_t>(dir + "/w.bin"));
  p.tables = to_device(read_file<float>(dir + "/tables.bin"));
  p.trig = to_device(read_file<float>(dir + "/trig.bin"));
  p.aux = to_device(read_file<float>(dir + "/aux.bin"));
  const size_t ny = (size_t)B * S * C * 2, nl = (size_t)B * A * 4, nv = (size_t)B * 4, nvp = (size_t)B * K * 4, nap = (size_t)B * A * K * 4;
  const size_t total = ny + nl + nv + nvp + nap;
  char* out = nullptr; cudaMalloc(&out, total);
  p.y = reinterpret_cast<__nv_bfloat16*>(out);
  p.logits = reinterpret_cast<float*>(out + ny);
  p.value = reinterpret_cast<float*>(out + ny + nl);
  p.value_probs = reinterpret_cast<float*>(out + ny + nl + nv);
  p.action_probs = reinterpret_cast<float*>(out + ny + nl + nv + nvp);
  p.B = B; p.S = S; p.W = W; p.L = L; p.F = F; p.obs_ch = P; p.A = A; p.K = K; p.eps = eps; p.qk_eps = qk_eps;
  p.attention = attention; p.stem = stem; p.heads = heads; p.layers = layers;
  check(cudaFuncSetAttribute(scribble, cudaFuncAttributeMaxDynamicSharedMemorySize, NET_FWD_SMEM), "shared memory size");
  unsigned* sink = nullptr; cudaMalloc(&sink, 340 * sizeof(unsigned));
  std::vector<unsigned char> o0(total), o1(total);
  int bad_runs = 0; long bad_bytes = 0, nonfinite = 0;
  const char* names[5] = {"y", "logits", "value", "value_probs", "action_probs"};
  const size_t ends[5] = {ny, ny + nl, ny + nl + nv, ny + nl + nv + nvp, total};
  long per[5] = {0, 0, 0, 0, 0};
  for (int r = 0; r <= runs; ++r) {
    if (pollute) { scribble<<<340, 256, NET_FWD_SMEM>>>((unsigned)r * 7919u + 1u, sink); check(cudaDeviceSynchronize(), "scribble"); }
    check(cudaMemset(out, 0, total), "clearing the outputs");
    launch_net_fwd(p, 0);
    check(cudaDeviceSynchronize(), "the inference kernel");
    check(cudaMemcpy(r == 0 ? o0.data() : o1.data(), out, total, cudaMemcpyDeviceToHost), "reading the outputs");
    if (r == 0) {
      if (heads) for (size_t i = ny; i < total; i += 4) { float v; memcpy(&v, &o0[i], 4); if (!std::isfinite(v)) ++nonfinite; }
      if (const char* path = getenv("KATA_STRESS_OUT")) {  // the first run's outputs, to compare two builds of the kernel
        FILE* f = fopen(path, "wb"); fwrite(o0.data(), 1, total, f); fclose(f);
      }
      continue;
    }
    long nb = 0;
    for (size_t i = 0; i < total; ++i) if (o0[i] != o1[i]) { ++nb; for (int k = 0; k < 5; ++k) if (i < ends[k]) { ++per[k]; break; } }
    if (nb) { ++bad_runs; bad_bytes += nb; }
  }
  printf("%s boards %d cells %d stem %d heads %d attention %d layers %d pollute %d: %d of %d runs differ (%ld bytes), nonfinite %ld, err %d", dir.c_str(), B, S,
         stem, heads, attention, layers, pollute, bad_runs, runs, bad_bytes, nonfinite, (int)cudaGetLastError());
  if (bad_bytes) for (int k = 0; k < 5; ++k) printf(" %s=%ld", names[k], per[k]);
  printf("\n");
  return 0;
}
