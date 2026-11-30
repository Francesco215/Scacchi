// Ground-truth check of the s8 MMA fragment layout, ldmatrix / ldmatrix.trans, and the
// "transposed operand from a row-major tile" trick (ldmatrix.trans + byte permute) for dW.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void ldm(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void ldm_t(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void mma_s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Test 1+2: plain layout. A [16][32] s8 row-major, W [8][32] (n rows, k bytes). C[16][8] = A W^T.
__global__ void plain_kernel(const int8_t* A, const int8_t* W, int* C) {
  __shared__ __align__(16) int8_t sa[16][32];
  __shared__ __align__(16) int8_t sw[8][32];
  for (int i = threadIdx.x; i < 16 * 32; i += 32) sa[i / 32][i % 32] = A[i];
  for (int i = threadIdx.x; i < 8 * 32; i += 32) sw[i / 32][i % 32] = W[i];
  __syncwarp();
  const int lane = threadIdx.x;
  uint32_t a[4], b[4];
  // A: lanes 0-15 -> rows 0-15 bytes [0,16); lanes 16-31 -> rows 0-15 bytes [16,32)
  ldm(a, smem_u32(&sa[lane & 15][(lane >> 4) * 16]));
  // B: lanes 0-7 -> rows 0-7 bytes [0,16); lanes 8-15 -> rows 0-7 bytes [16,32)
  ldm(b, smem_u32(&sw[lane & 7][((lane >> 3) & 1) * 16]));
  int d[4] = {0, 0, 0, 0};
  mma_s8(d, a, b[0], b[1]);
  const int g = lane >> 2, t = lane & 3;
  C[g * 8 + 2 * t] = d[0];
  C[g * 8 + 2 * t + 1] = d[1];
  C[(g + 8) * 8 + 2 * t] = d[2];
  C[(g + 8) * 8 + 2 * t + 1] = d[3];
}

// Test 3: raw dump of ldmatrix.trans registers. Rows: lane l supplies row (l & 7) of matrix (l >> 3).
__global__ void trans_dump_kernel(uint32_t* out) {
  __shared__ __align__(16) uint8_t s[32][16];
  for (int i = threadIdx.x; i < 32 * 16; i += 32) s[i / 16][i % 16] = (uint8_t)(((i / 16) << 4) | (i % 16));  // hi nibble... row*16+col (row<16 unique in low matrices)
  __syncwarp();
  // encode (matrix m, row r, byte c) as value = m*64 + r*8... too big for a byte; use two passes via arg instead
  uint32_t r[4];
  const int lane = threadIdx.x;
  ldm_t(r, smem_u32(&s[lane][0]));  // matrix j = lane>>3 gets rows 8j..8j+7
  for (int j = 0; j < 4; ++j) out[lane * 4 + j] = r[j];
}

// Test 4: dW tile from row-major tiles. dY [32 tokens][16 ch], X [32 tokens][16 ch].
// C[n][k] = sum_m dY[m][n] * X[m][k], n in 0..15, k in 0..15.
__global__ void dw_kernel(const int8_t* dY, const int8_t* X, int* C) {
  __shared__ __align__(16) int8_t sy[32][16];
  __shared__ __align__(16) int8_t sx[32][16];
  for (int i = threadIdx.x; i < 32 * 16; i += 32) { sy[i / 16][i % 16] = dY[i]; sx[i / 16][i % 16] = X[i]; }
  __syncwarp();
  const int lane = threadIdx.x;
  const int j = lane >> 3, r = lane & 7;
  // matrix j, row r  <->  token 16*(j>>1) + 4*(r>>1) + (r&1) + 2*(j&1)
  const int tok = 16 * (j >> 1) + 4 * (r >> 1) + (r & 1) + 2 * (j & 1);
  uint32_t ry[4], rx[4];
  ldm_t(ry, smem_u32(&sy[tok][0]));
  ldm_t(rx, smem_u32(&sx[tok][0]));
  uint32_t a[4];
  a[0] = __byte_perm(ry[0], ry[1], 0x6420);  // even channel, tokens 4t..4t+3
  a[1] = __byte_perm(ry[0], ry[1], 0x7531);  // odd channel
  a[2] = __byte_perm(ry[2], ry[3], 0x6420);
  a[3] = __byte_perm(ry[2], ry[3], 0x7531);
  const uint32_t be0 = __byte_perm(rx[0], rx[1], 0x6420), be1 = __byte_perm(rx[2], rx[3], 0x6420);
  const uint32_t bo0 = __byte_perm(rx[0], rx[1], 0x7531), bo1 = __byte_perm(rx[2], rx[3], 0x7531);
  int de[4] = {0, 0, 0, 0}, dod[4] = {0, 0, 0, 0};
  mma_s8(de, a, be0, be1);
  mma_s8(dod, a, bo0, bo1);
  const int g = lane >> 2, t = lane & 3;
  // MMA row g -> dY channel 2g, row g+8 -> channel 2g+1. Even tile col c -> X channel 2c; odd tile col c -> 2c+1.
  C[(2 * g) * 16 + 2 * (2 * t)] = de[0];
  C[(2 * g) * 16 + 2 * (2 * t + 1)] = de[1];
  C[(2 * g + 1) * 16 + 2 * (2 * t)] = de[2];
  C[(2 * g + 1) * 16 + 2 * (2 * t + 1)] = de[3];
  C[(2 * g) * 16 + 2 * (2 * t) + 1] = dod[0];
  C[(2 * g) * 16 + 2 * (2 * t + 1) + 1] = dod[1];
  C[(2 * g + 1) * 16 + 2 * (2 * t) + 1] = dod[2];
  C[(2 * g + 1) * 16 + 2 * (2 * t + 1) + 1] = dod[3];
}

int main() {
  srand(7);
  // ---- plain
  std::vector<int8_t> A(16 * 32), W(8 * 32);
  for (auto& v : A) v = (int8_t)(rand() % 255 - 127);
  for (auto& v : W) v = (int8_t)(rand() % 255 - 127);
  int8_t *dA, *dW; int* dC;
  cudaMalloc(&dA, A.size()); cudaMalloc(&dW, W.size()); cudaMalloc(&dC, 16 * 16 * sizeof(int));
  cudaMemcpy(dA, A.data(), A.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice);
  plain_kernel<<<1, 32>>>(dA, dW, dC);
  std::vector<int> C(16 * 16);
  cudaMemcpy(C.data(), dC, 16 * 8 * sizeof(int), cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int i = 0; i < 16; ++i) for (int n = 0; n < 8; ++n) {
    int ref = 0; for (int k = 0; k < 32; ++k) ref += (int)A[i * 32 + k] * (int)W[n * 32 + k];
    bad += (ref != C[i * 8 + n]);
  }
  printf("plain m16n8k32 s8 (ldmatrix A rows / W rows): %s (%d mismatches)\n", bad ? "FAIL" : "OK", bad);

  // ---- trans dump
  uint32_t* dO; cudaMalloc(&dO, 32 * 4 * sizeof(uint32_t));
  trans_dump_kernel<<<1, 32>>>(dO);
  std::vector<uint32_t> O(32 * 4);
  cudaMemcpy(O.data(), dO, O.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost);
  // source byte value at smem row R (0..31), col c: ((R<<4)|c) & 0xff  -> row within matrix low 4 bits lost for R>=16; compare mod 16
  int tbad = 0;
  for (int lane = 0; lane < 32; ++lane) for (int j = 0; j < 4; ++j) {
    const int g = lane >> 2, t = lane & 3;
    const uint32_t v = O[lane * 4 + j];
    const int exp_rows[4] = {8 * j + 2 * t, 8 * j + 2 * t, 8 * j + 2 * t + 1, 8 * j + 2 * t + 1};
    const int exp_cols[4] = {2 * g, 2 * g + 1, 2 * g, 2 * g + 1};
    for (int b = 0; b < 4; ++b) {
      const uint8_t got = (v >> (8 * b)) & 0xff;
      const uint8_t exp = (uint8_t)(((exp_rows[b]) << 4) | exp_cols[b]);
      tbad += (got != exp);
    }
  }
  printf("ldmatrix.trans layout (reg j = [row 8j+2t][2g,2g+1], [row 8j+2t+1][2g,2g+1]): %s (%d mismatches)\n", tbad ? "FAIL" : "OK", tbad);
  if (tbad) { for (int lane = 0; lane < 8; ++lane) printf("  lane %d: %08x %08x %08x %08x\n", lane, O[lane*4], O[lane*4+1], O[lane*4+2], O[lane*4+3]); }

  // ---- dW from row-major tiles
  std::vector<int8_t> Y(32 * 16), X(32 * 16);
  for (auto& v : Y) v = (int8_t)(rand() % 255 - 127);
  for (auto& v : X) v = (int8_t)(rand() % 255 - 127);
  int8_t *dYp, *dXp; cudaMalloc(&dYp, Y.size()); cudaMalloc(&dXp, X.size());
  cudaMemcpy(dYp, Y.data(), Y.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(dXp, X.data(), X.size(), cudaMemcpyHostToDevice);
  dw_kernel<<<1, 32>>>(dYp, dXp, dC);
  cudaMemcpy(C.data(), dC, 16 * 16 * sizeof(int), cudaMemcpyDeviceToHost);
  int dbad = 0;
  for (int n = 0; n < 16; ++n) for (int k = 0; k < 16; ++k) {
    int ref = 0; for (int m = 0; m < 32; ++m) ref += (int)Y[m * 16 + n] * (int)X[m * 16 + k];
    dbad += (ref != C[n * 16 + k]);
  }
  printf("dW[n][k] = sum_m dY[m][n] X[m][k] via ldmatrix.trans + byte_perm: %s (%d mismatches of 256)\n", dbad ? "FAIL" : "OK", dbad);
  cudaError_t e = cudaDeviceSynchronize();
  printf("cuda status: %s\n", cudaGetErrorString(e));
  return bad + tbad + dbad;
}
