// Blackwell SM 12.0a (RTX 5090 / GeForce Blackwell) low-precision block-scaled
// Tensor Core PTX primitives: NVFP4 (e2m1 x ue4m3, 1x16), MXFP8 (e4m3 x ue8m0, 1x32),
// Four-Over-Six (4/6) adaptive NVFP4 activation quantization, and unbiased FP32->E4M3
// stochastic rounding (for end-to-end 4-bit forward + MXFP8 backward training).

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace scacchi_sm120 {

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
  const int bytes = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr) : "memory");
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 32-byte row XOR swizzle (0 bank conflicts for ldmatrix.m8n8.x4 on 16x32B tiles!).
__device__ __forceinline__ int swz32(int row, int chunk16) {
  return row * 32 + ((chunk16 ^ ((row >> 2) & 1)) << 4);
}

// 64-byte row XOR swizzle (0 bank conflicts for ldmatrix.m8n8.x4 on 16x64B tiles!).
__device__ __forceinline__ int swz64(int row, int chunk16) {
  return row * 64 + ((chunk16 ^ ((row >> 1) & 3)) << 4);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}

__device__ __forceinline__ float tanh_approx(float x) {
  float y;
  asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float silu_f32(float x) {
  return x * fmaf(0.5f, tanh_approx(0.5f * x), 0.5f);
}

// ---- Hardware FP8 (E4M3) & UE8M0 & FP4 (E2M1) conversion helpers ----

__device__ __forceinline__ uint16_t pack_e4m3x2(float lo, float hi) {
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(out) : "f"(hi), "f"(lo));
  return out;
}

__device__ __forceinline__ uint8_t cvt_e4m3(float v) {
  return static_cast<uint8_t>(pack_e4m3x2(v, 0.f) & 0xffu);
}

__device__ __forceinline__ uint32_t pack_e4m3x4(float a, float b, float c, float d) {
  return (uint32_t)pack_e4m3x2(a, b) | ((uint32_t)pack_e4m3x2(c, d) << 16);
}

// Convert positive E4M3 (0x00..0x7e) to FP32 using hardware cvt.rn.f16x2.e4m3x2.
__device__ __forceinline__ float ue4m3_to_f32(uint8_t u) {
  uint32_t h2;
  uint16_t u16 = (uint16_t)u;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(u16));
  __half2 hh = *reinterpret_cast<const __half2*>(&h2);
  return __low2float(hh);
}

__device__ __forceinline__ uint8_t cvt_ue8m0_rp(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  uint16_t out;
  asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;\n" : "=h"(out) : "f"(0.f), "f"(v));
  return static_cast<uint8_t>(out & 0xffu);
#else
  uint32_t bits = __float_as_uint(fmaxf(v, 1e-30f));
  uint32_t exp = ((bits + 0x007fffffu) >> 23) & 0xffu;
  return static_cast<uint8_t>(min(254u, exp));
#endif
}

__device__ __forceinline__ float ue8m0_to_inv_f32(uint8_t e) {
  // Value is 2^(e - 127), so inverse is 2^(127 - e) = 2^(254 - e - 127).
  // Clamp e to [1, 253] so 254 - e stays in normal FP32 range [1, 253].
  uint32_t inv_exp = (e >= 254u) ? 1u : (e == 0u ? 254u : (254u - (uint32_t)e));
  return __uint_as_float(inv_exp << 23);
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
  uint32_t exp = (e == 0u) ? 1u : ((e >= 254u) ? 254u : (uint32_t)e);
  return __uint_as_float(exp << 23);
}

__device__ __forceinline__ uint8_t pack_e2m1x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  uint16_t out;
  asm("{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, %1, %2; cvt.u16.u8 %0, tmp; }"
      : "=h"(out) : "f"(hi), "f"(lo));
  return static_cast<uint8_t>(out);
#else
  auto q1 = [](float x) -> uint8_t {
    uint8_t s = (x < 0.f) ? 8u : 0u;
    float a = fabsf(x);
    uint8_t m = (a < 0.25f) ? 0u : (a < 0.75f) ? 1u : (a < 1.25f) ? 2u : (a < 1.75f) ? 3u
              : (a < 2.5f) ? 4u : (a < 3.5f) ? 5u : (a < 5.0f) ? 6u : 7u;
    return s | m;
  };
  return q1(lo) | (q1(hi) << 4);
#endif
}

__device__ __forceinline__ uint32_t pack_e2m1x8(
    float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7) {
  return (uint32_t)pack_e2m1x2(a0, a1)
       | ((uint32_t)pack_e2m1x2(a2, a3) << 8)
       | ((uint32_t)pack_e2m1x2(a4, a5) << 16)
       | ((uint32_t)pack_e2m1x2(a6, a7) << 24);
}

// Fast decode of single 4-bit E2M1 nibble to float (for 4/6 MSE comparison & NVFP4 dequant).
__device__ __forceinline__ float e2m1_nibble_to_f32(uint32_t nib) {
  static constexpr float LUT[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  float mag = LUT[nib & 7u];
  return (nib & 8u) ? -mag : mag;
}

// Fast decode of 2 packed E2M1 nibbles (1 byte) to float2.
__device__ __forceinline__ float2 e2m1x2_to_f32(uint8_t byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  uint32_t h2;
  uint16_t b16 = (uint16_t)byte;
  asm("{ .reg .b8 tmp; cvt.u8.u16 tmp, %1; cvt.rn.f16x2.e2m1x2 %0, tmp; }" : "=r"(h2) : "h"(b16));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
  return make_float2(e2m1_nibble_to_f32(byte & 0xfu), e2m1_nibble_to_f32((byte >> 4) & 0xfu));
#endif
}

// ---- SM 12.0a Block-Scaled Tensor Core MMA Instructions ----

// NVFP4: m16n8k64, scale_vec::4X (16-elem blocks), ue4m3 scales, FP32 accum -> 2,019 TFLOPS on RTX 5090!
// tid_b in {0, 1, 2, 3} selects which lane in each quad holds SFB for this n8 tile (1 reg for 32 cols!).
__device__ __forceinline__ void mma_nvfp4(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb, uint16_t tid_b = 0, uint16_t tid_a = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  const uint16_t bid0 = 0;
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
      "%10, {%11, %12}, %13, {%11, %14};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b0), "r"(b1),
        "r"(sfa), "h"(bid0), "h"(tid_a),
        "r"(sfb), "h"(tid_b));
#else
  (void)d; (void)a; (void)b0; (void)b1; (void)sfa; (void)sfb; (void)tid_b; (void)tid_a;
#endif
}

// MXFP8: m16n8k32, scale_vec::1X (32-elem blocks), ue8m0 scales, FP32 accum -> 1,006 TFLOPS on RTX 5090!
// (2x faster than legacy mma.f32.e4m3.e4m3.f32 which is 508 TFLOPS on GeForce SM 120!)
__device__ __forceinline__ void mma_mxfp8(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb, uint16_t bid_a = 0, uint16_t bid_b = 0,
    uint16_t tid_a = 0, uint16_t tid_b = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
      "%10, {%11, %12}, %13, {%14, %15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b0), "r"(b1),
        "r"(sfa), "h"(bid_a), "h"(tid_a),
        "r"(sfb), "h"(bid_b), "h"(tid_b));
#else
  (void)d; (void)a; (void)b0; (void)b1; (void)sfa; (void)sfb; (void)bid_a; (void)bid_b; (void)tid_a; (void)tid_b;
#endif
}

// Full-rate 1,006 TFLOPS unscaled FP8 (e4m3 x e4m3 -> f32) via MXFP8 with unit scale 0x7f7f7f7f!
__device__ __forceinline__ void mma_fp8_fast(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  const uint32_t one_sf = 0x7f7f7f7fu;
  const uint16_t z = 0;
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
      "%10, {%11, %11}, %10, {%11, %11};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b0), "r"(b1),
        "r"(one_sf), "h"(z));
#else
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

// Stochastic FP32 -> E4M3 rounding. Normal values in range use exact mantissa
// dithering. Subnormal rounding probabilities have 32-bit resolution.
__device__ __forceinline__ uint32_t hash_rng(uint32_t a, uint32_t b, uint32_t seed) {
  uint32_t x = (a * 0x9e3779b1u) ^ (b * 0x85ebca77u) ^ (seed * 0xc2b2ae3du);
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

__device__ __forceinline__ uint8_t cvt_e4m3_sr(float v, uint32_t rbits) {
  const float av = fabsf(v);
  if (isnan(v)) return 0x7fu;
  if (av >= 448.0f) return (v < 0.f) ? 0xfeu : 0x7eu;
  float rounded;
  if (av >= 0.015625f) {
    // Normal E4M3: 3 mantissa bits -> add 20-bit uniform jitter to FP32 bits [19..0], truncate!
    uint32_t u = __float_as_uint(av);
    u = (u + (rbits & 0x000fffffu)) & 0xfff00000u;
    rounded = __uint_as_float(u);
    if (rounded > 448.0f) rounded = 448.0f;
  } else {
    // Subnormal E4M3: step = 2^-9 = 1/512.
    const float scaled = av * 512.f;
    const float lower = floorf(scaled);
    const uint32_t threshold = __float2uint_rn((scaled - lower) * 0x1p32f);
    rounded = (lower + (rbits < threshold)) * 0x1p-9f;
  }
  return cvt_e4m3((v < 0.f) ? -rounded : rounded);
}

// ---- Four Over Six (4/6) Adaptive NVFP4 Block-16 Quantization (in 4-lane quad!) ----
// A 4-lane quad (lane & 3 == 0..3) holds 4 floats per lane = 16 consecutive elements:
//   lane t holds elements (t*2, t*2+1) and (8 + t*2, 8 + t*2+1) [MMA C-layout!],
//   OR contiguous elements (t*4 .. t*4+3) [linear layout!].
// `inv_outer` maps raw values into scaled range where max block scale fits in ue4m3 (<= 448).
// Returns packed 2 bytes for this lane's 4 elements (`p_lo`, `p_hi`) and the chosen ue4m3 scale `out_sf`.
template <bool FOUR_OVER_SIX>
__device__ __forceinline__ void quant_quad16_nvfp4_mma(
    float v0, float v1, float v2, float v3,
    float inv_outer, uint8_t& out_sf, uint8_t& out_b0, uint8_t& out_b1) {
  const float s0 = v0 * inv_outer, s1 = v1 * inv_outer;
  const float s2 = v2 * inv_outer, s3 = v3 * inv_outer;
  float am = fmaxf(fmaxf(fabsf(s0), fabsf(s1)), fmaxf(fabsf(s2), fabsf(s3)));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));

  // Candidate 6 (standard NVFP4)
  const uint8_t sf6_u8 = cvt_e4m3(fmaxf(am * (1.0f / 6.0f), 1.0f / 512.0f));
  const float sf6 = ue4m3_to_f32(sf6_u8);
  const float isf6 = (am > 0.f && sf6 > 0.f) ? (1.0f / sf6) : 0.f;
  const uint8_t q6_0 = pack_e2m1x2(s0 * isf6, s1 * isf6);
  const uint8_t q6_1 = pack_e2m1x2(s2 * isf6, s3 * isf6);

  if constexpr (!FOUR_OVER_SIX) {
    out_sf = (am > 0.f) ? sf6_u8 : 0u;
    out_b0 = q6_0;
    out_b1 = q6_1;
  } else {
    // Candidate 4 (Four Over Six: Cook et al., 2025 / Thinking Machines 2026)
    const uint8_t sf4_u8 = cvt_e4m3(fmaxf(am * 0.25f, 1.0f / 512.0f));
    const float sf4 = ue4m3_to_f32(sf4_u8);
    const float isf4 = (am > 0.f && sf4 > 0.f) ? (1.0f / sf4) : 0.f;
    const uint8_t q4_0 = pack_e2m1x2(s0 * isf4, s1 * isf4);
    const uint8_t q4_1 = pack_e2m1x2(s2 * isf4, s3 * isf4);

    const float2 d6_0 = e2m1x2_to_f32(q6_0), d6_1 = e2m1x2_to_f32(q6_1);
    const float2 d4_0 = e2m1x2_to_f32(q4_0), d4_1 = e2m1x2_to_f32(q4_1);
    float e6 = (s0 - d6_0.x * sf6) * (s0 - d6_0.x * sf6)
             + (s1 - d6_0.y * sf6) * (s1 - d6_0.y * sf6)
             + (s2 - d6_1.x * sf6) * (s2 - d6_1.x * sf6)
             + (s3 - d6_1.y * sf6) * (s3 - d6_1.y * sf6);
    float e4 = (s0 - d4_0.x * sf4) * (s0 - d4_0.x * sf4)
             + (s1 - d4_0.y * sf4) * (s1 - d4_0.y * sf4)
             + (s2 - d4_1.x * sf4) * (s2 - d4_1.x * sf4)
             + (s3 - d4_1.y * sf4) * (s3 - d4_1.y * sf4);
    e6 += __shfl_xor_sync(0xffffffffu, e6, 1);
    e6 += __shfl_xor_sync(0xffffffffu, e6, 2);
    e4 += __shfl_xor_sync(0xffffffffu, e4, 1);
    e4 += __shfl_xor_sync(0xffffffffu, e4, 2);

    const bool use4 = (e4 < e6) && (am * 0.25f <= 448.0f);
    out_sf = (am > 0.f) ? (use4 ? sf4_u8 : sf6_u8) : 0u;
    out_b0 = use4 ? q4_0 : q6_0;
    out_b1 = use4 ? q4_1 : q6_1;
  }
}

// Linear 16-element NVFP4 quant across 8 consecutive lanes (2 floats/lane, e.g. warp RMSNorm on C=192!).
// Lanes (base .. base+7) hold 16 consecutive channels; returns 1 packed byte per lane + shared ue4m3 scale.
template <bool FOUR_OVER_SIX>
__device__ __forceinline__ void quant_oct16_nvfp4(
    float v0, float v1, float inv_outer, uint8_t& out_sf, uint8_t& out_b) {
  const float s0 = v0 * inv_outer, s1 = v1 * inv_outer;
  float am = fmaxf(fabsf(s0), fabsf(s1));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));

  const uint8_t sf6_u8 = cvt_e4m3(fmaxf(am * (1.0f / 6.0f), 1.0f / 512.0f));
  const float sf6 = ue4m3_to_f32(sf6_u8);
  const float isf6 = (am > 0.f && sf6 > 0.f) ? (1.0f / sf6) : 0.f;
  const uint8_t q6 = pack_e2m1x2(s0 * isf6, s1 * isf6);

  if constexpr (!FOUR_OVER_SIX) {
    out_sf = (am > 0.f) ? sf6_u8 : 0u;
    out_b = q6;
  } else {
    const uint8_t sf4_u8 = cvt_e4m3(fmaxf(am * 0.25f, 1.0f / 512.0f));
    const float sf4 = ue4m3_to_f32(sf4_u8);
    const float isf4 = (am > 0.f && sf4 > 0.f) ? (1.0f / sf4) : 0.f;
    const uint8_t q4 = pack_e2m1x2(s0 * isf4, s1 * isf4);

    const float2 d6 = e2m1x2_to_f32(q6), d4 = e2m1x2_to_f32(q4);
    float e6 = (s0 - d6.x * sf6) * (s0 - d6.x * sf6) + (s1 - d6.y * sf6) * (s1 - d6.y * sf6);
    float e4 = (s0 - d4.x * sf4) * (s0 - d4.x * sf4) + (s1 - d4.y * sf4) * (s1 - d4.y * sf4);
    e6 += __shfl_xor_sync(0xffffffffu, e6, 1);
    e6 += __shfl_xor_sync(0xffffffffu, e6, 2);
    e6 += __shfl_xor_sync(0xffffffffu, e6, 4);
    e4 += __shfl_xor_sync(0xffffffffu, e4, 1);
    e4 += __shfl_xor_sync(0xffffffffu, e4, 2);
    e4 += __shfl_xor_sync(0xffffffffu, e4, 4);

    const bool use4 = (e4 < e6) && (am * 0.25f <= 448.0f);
    out_sf = (am > 0.f) ? (use4 ? sf4_u8 : sf6_u8) : 0u;
    out_b = use4 ? q4 : q6;
  }
}

// Linear 32-element MXFP8 quant across 16 consecutive lanes (2 floats/lane, e.g. warp RMSNorm on C=192!).
__device__ __forceinline__ void quant_hex32_mxfp8(
    float v0, float v1, uint8_t& out_sf, uint16_t& out_b2) {
  float am = fmaxf(fabsf(v0), fabsf(v1));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
  const uint8_t sf = cvt_ue8m0_rp(fmaxf(am * (1.0f / 448.0f), 1e-30f));
  const float inv = (am > 0.f) ? ue8m0_to_inv_f32(sf) : 0.f;
  out_sf = (am > 0.f) ? sf : 0x7fu;
  out_b2 = pack_e4m3x2(v0 * inv, v1 * inv);
}

// MMA 32-element MXFP8 quant across 4-lane quad (8 floats/lane = 32 cols: nj=0..3!).
__device__ __forceinline__ void quant_quad32_mxfp8_mma(
    const float (&v)[8], uint8_t& out_sf, uint16_t (&out_b2)[4]) {
  float am = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
  const uint8_t sf = cvt_ue8m0_rp(fmaxf(am * (1.0f / 448.0f), 1e-30f));
  const float inv = (am > 0.f) ? ue8m0_to_inv_f32(sf) : 0.f;
  out_sf = (am > 0.f) ? sf : 0x7fu;
#pragma unroll
  for (int j = 0; j < 4; ++j) out_b2[j] = pack_e4m3x2(v[2 * j] * inv, v[2 * j + 1] * inv);
}

}  // namespace scacchi_sm120
