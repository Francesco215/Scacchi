// XLA FFI entry points for the Blackwell SM 12.0a NVFP4/MXFP8 KataTransformer kernel.

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "xla/ffi/api/ffi.h"

#include "cache_key.cuh"
#include "kata_tf_sm120.cuh"

namespace ffi = xla::ffi;

namespace {

using scacchi_kata_tf_sm120::KataTfSm120Params;
using scacchi_kata_tf_sm120::launch_kata_tf_sm120;
using scacchi_net::CacheKey;
using scacchi_net::CacheWrite;

template <typename T>
const T* cptr(const ffi::AnyBuffer& b) {
  return reinterpret_cast<const T*>(b.untyped_data());
}
template <typename T>
T* mptr(ffi::AnyBuffer& b) {
  return reinterpret_cast<T*>(b.untyped_data());
}

ffi::Error run_kata_tf_sm120_common(
    cudaStream_t stream,
    const ffi::AnyBuffer& obs,
    const int32_t* d_boards,
    const ffi::AnyBuffer& stem_w,
    const ffi::AnyBuffer& stem_b,
    const ffi::AnyBuffer& attn_norm_sb,
    const ffi::AnyBuffer& ffn_norm_sb,
    const ffi::AnyBuffer& qk_norm_sb,
    const ffi::AnyBuffer& rope_cs,
    const ffi::AnyBuffer& w_qkv_data,
    const ffi::AnyBuffer& w_qkv_sf,
    const ffi::AnyBuffer& w_qkv_outer,
    const ffi::AnyBuffer& w_out_data,
    const ffi::AnyBuffer& w_out_sf,
    const ffi::AnyBuffer& w_out_outer,
    const ffi::AnyBuffer& w_gu_data,
    const ffi::AnyBuffer& w_gu_sf,
    const ffi::AnyBuffer& w_gu_outer,
    const ffi::AnyBuffer& w_down_data,
    const ffi::AnyBuffer& w_down_sf,
    const ffi::AnyBuffer& w_down_outer,
    const ffi::AnyBuffer& qkv_fp8_scales,
    const ffi::AnyBuffer& final_norm_sb,
    const ffi::AnyBuffer& conv1pgv,
    const ffi::AnyBuffer& head_norm_sb,
    const ffi::AnyBuffer& linear_g_w,
    const ffi::AnyBuffer& pol_w,
    const ffi::AnyBuffer& pol_b,
    const ffi::AnyBuffer& q_w,
    const ffi::AnyBuffer& q_b,
    const ffi::AnyBuffer& pass_pol_w,
    const ffi::AnyBuffer& pass_pol_b,
    const ffi::AnyBuffer& pass_q_w,
    const ffi::AnyBuffer& pass_q_b,
    const ffi::AnyBuffer& val_l1_w,
    const ffi::AnyBuffer& val_l1_b,
    const ffi::AnyBuffer& val_out_w,
    const ffi::AnyBuffer& val_out_b,
    float* out_logits,
    float* out_vprobs,
    float* out_qprobs,
    int A,
    int K,
    int attn_prec,
    int ffn_prec,
    int last_mxfp8,
    int stem_in,
    const CacheWrite& cw,
    ffi::Result<ffi::AnyBuffer> sc_x,
    ffi::Result<ffi::AnyBuffer> sc_act_data,
    ffi::Result<ffi::AnyBuffer> sc_act_sf,
    ffi::Result<ffi::AnyBuffer> sc_qkv) {
  const auto od = obs.dimensions();
  if (od.size() != 4 || od[1] != od[2]) {
    return ffi::Error::InvalidArgument("SM120 expects square NHWC observations");
  }
  const int max_boards = static_cast<int>(od[0]);
  const int side = static_cast<int>(od[1]);
  const int in_ch = static_cast<int>(od[3]);
  const int cells = side * side;
  const int s_pad32 = (cells + 31) & ~31;
  const int stem_k_pad = static_cast<int>(stem_w.dimensions()[1]);
  const int canon_hex = (in_ch == 4 && stem_in == 3 && A == cells + 1) ? 1 : 0;
  const int L = static_cast<int>(w_out_outer.dimensions()[0]);
  const int FFN = static_cast<int>(w_gu_outer.dimensions()[1]) / 2;

  if (max_boards <= 0) return ffi::Error::Success();
  if (side < 3 || side > 11 || L < 1 || L > 16 || FFN < 64 || FFN > 768 || FFN % 64 != 0 ||
      (A != cells && A != cells + 1) || K < 1 || K > 16 || K != q_w.dimensions()[0] ||
      cells != rope_cs.dimensions()[2] || (!canon_hex && stem_in != in_ch + 1)) {
    return ffi::Error::InvalidArgument("SM120 observation, action count, or bins do not match the packed model");
  }

  KataTfSm120Params p{};
  p.obs = cptr<uint8_t>(obs);
  p.d_boards = d_boards;
  p.max_boards = max_boards;
  p.side = side;
  p.cells = cells;
  p.s_pad32 = s_pad32;
  p.in_ch = in_ch;
  p.stem_in = stem_in;
  p.stem_k_pad = stem_k_pad;
  p.canon_hex = canon_hex;
  p.A = A;
  p.K = K;
  p.L = L;
  p.FFN = FFN;
  p.attn_prec = attn_prec;
  p.ffn_prec = ffn_prec;
  p.last_mxfp8 = last_mxfp8;
  p.stem_w = cptr<__nv_bfloat16>(stem_w);
  p.stem_b = cptr<float>(stem_b);
  p.attn_norm_sb = cptr<float>(attn_norm_sb);
  p.ffn_norm_sb = cptr<float>(ffn_norm_sb);
  p.qk_norm_sb = cptr<float>(qk_norm_sb);
  p.rope_cs = cptr<float>(rope_cs);
  p.w_qkv_data = cptr<uint8_t>(w_qkv_data);
  p.w_qkv_sf = cptr<uint8_t>(w_qkv_sf);
  p.w_qkv_outer = cptr<float>(w_qkv_outer);
  p.w_out_data = cptr<uint8_t>(w_out_data);
  p.w_out_sf = cptr<uint8_t>(w_out_sf);
  p.w_out_outer = cptr<float>(w_out_outer);
  p.w_gu_data = cptr<uint8_t>(w_gu_data);
  p.w_gu_sf = cptr<uint8_t>(w_gu_sf);
  p.w_gu_outer = cptr<float>(w_gu_outer);
  p.w_down_data = cptr<uint8_t>(w_down_data);
  p.w_down_sf = cptr<uint8_t>(w_down_sf);
  p.w_down_outer = cptr<float>(w_down_outer);
  p.qkv_fp8_scales = cptr<float>(qkv_fp8_scales);

  p.heads.final_norm_sb = cptr<float>(final_norm_sb);
  p.heads.conv1pgv = cptr<__nv_bfloat16>(conv1pgv);
  p.heads.head_norm_sb = cptr<float>(head_norm_sb);
  p.heads.linear_g_w = cptr<float>(linear_g_w);
  p.heads.pol_w = cptr<float>(pol_w);
  p.heads.pol_b = cptr<float>(pol_b);
  p.heads.q_w = cptr<float>(q_w);
  p.heads.q_b = cptr<float>(q_b);
  p.heads.pass_pol_w = cptr<float>(pass_pol_w);
  p.heads.pass_pol_b = cptr<float>(pass_pol_b);
  p.heads.pass_q_w = cptr<float>(pass_q_w);
  p.heads.pass_q_b = cptr<float>(pass_q_b);
  p.heads.val_l1_w = cptr<float>(val_l1_w);
  p.heads.val_l1_b = cptr<float>(val_l1_b);
  p.heads.val_out_w = cptr<float>(val_out_w);
  p.heads.val_out_b = cptr<float>(val_out_b);

  p.logits = out_logits;
  p.vprobs = out_vprobs;
  p.qprobs = out_qprobs;
  p.cw = cw;

  p.sc_x = mptr<__nv_bfloat16>(*sc_x);
  p.sc_act_data = mptr<uint8_t>(*sc_act_data);
  p.sc_act_sf = mptr<uint8_t>(*sc_act_sf);
  p.sc_qkv = mptr<uint8_t>(*sc_qkv);

  const cudaError_t err = launch_kata_tf_sm120(p, stream);
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

ffi::Error kata_tf_sm120_network_entry(
    cudaStream_t stream,
    ffi::AnyBuffer obs,
    ffi::AnyBuffer stem_w, ffi::AnyBuffer stem_b,
    ffi::AnyBuffer attn_norm_sb, ffi::AnyBuffer ffn_norm_sb,
    ffi::AnyBuffer qk_norm_sb, ffi::AnyBuffer rope_cs,
    ffi::AnyBuffer w_qkv_data, ffi::AnyBuffer w_qkv_sf, ffi::AnyBuffer w_qkv_outer,
    ffi::AnyBuffer w_out_data, ffi::AnyBuffer w_out_sf, ffi::AnyBuffer w_out_outer,
    ffi::AnyBuffer w_gu_data, ffi::AnyBuffer w_gu_sf, ffi::AnyBuffer w_gu_outer,
    ffi::AnyBuffer w_down_data, ffi::AnyBuffer w_down_sf, ffi::AnyBuffer w_down_outer,
    ffi::AnyBuffer qkv_fp8_scales,
    ffi::AnyBuffer final_norm_sb, ffi::AnyBuffer conv1pgv, ffi::AnyBuffer head_norm_sb,
    ffi::AnyBuffer linear_g_w, ffi::AnyBuffer pol_w, ffi::AnyBuffer pol_b,
    ffi::AnyBuffer q_w, ffi::AnyBuffer q_b,
    ffi::AnyBuffer pass_pol_w, ffi::AnyBuffer pass_pol_b,
    ffi::AnyBuffer pass_q_w, ffi::AnyBuffer pass_q_b,
    ffi::AnyBuffer val_l1_w, ffi::AnyBuffer val_l1_b,
    ffi::AnyBuffer val_out_w, ffi::AnyBuffer val_out_b,
    ffi::Result<ffi::AnyBuffer> out_logits,
    ffi::Result<ffi::AnyBuffer> out_vprobs,
    ffi::Result<ffi::AnyBuffer> out_qprobs,
    ffi::Result<ffi::AnyBuffer> sc_x,
    ffi::Result<ffi::AnyBuffer> sc_act_data,
    ffi::Result<ffi::AnyBuffer> sc_act_sf,
    ffi::Result<ffi::AnyBuffer> sc_qkv,
    int64_t attn_prec,
    int64_t ffn_prec,
    int64_t last_mxfp8,
    int64_t stem_in) {
  const int A = static_cast<int>(out_logits->dimensions()[1]);
  const int K = static_cast<int>(out_vprobs->dimensions()[1]);
  CacheWrite cw{};
  return run_kata_tf_sm120_common(
      stream, obs, nullptr,
      stem_w, stem_b, attn_norm_sb, ffn_norm_sb, qk_norm_sb, rope_cs,
      w_qkv_data, w_qkv_sf, w_qkv_outer, w_out_data, w_out_sf, w_out_outer,
      w_gu_data, w_gu_sf, w_gu_outer, w_down_data, w_down_sf, w_down_outer,
      qkv_fp8_scales, final_norm_sb, conv1pgv, head_norm_sb, linear_g_w,
      pol_w, pol_b, q_w, q_b, pass_pol_w, pass_pol_b, pass_q_w, pass_q_b,
      val_l1_w, val_l1_b, val_out_w, val_out_b,
      mptr<float>(*out_logits), mptr<float>(*out_vprobs), mptr<float>(*out_qprobs),
      A, K, (int)attn_prec, (int)ffn_prec, (int)last_mxfp8, (int)stem_in,
      cw, sc_x, sc_act_data, sc_act_sf, sc_qkv);
}

ffi::Error kata_tf_sm120_compact_entry(
    cudaStream_t stream,
    ffi::AnyBuffer obs,
    ffi::AnyBuffer d_boards,
    ffi::AnyBuffer miss_keys,
    ffi::AnyBuffer stem_w, ffi::AnyBuffer stem_b,
    ffi::AnyBuffer attn_norm_sb, ffi::AnyBuffer ffn_norm_sb,
    ffi::AnyBuffer qk_norm_sb, ffi::AnyBuffer rope_cs,
    ffi::AnyBuffer w_qkv_data, ffi::AnyBuffer w_qkv_sf, ffi::AnyBuffer w_qkv_outer,
    ffi::AnyBuffer w_out_data, ffi::AnyBuffer w_out_sf, ffi::AnyBuffer w_out_outer,
    ffi::AnyBuffer w_gu_data, ffi::AnyBuffer w_gu_sf, ffi::AnyBuffer w_gu_outer,
    ffi::AnyBuffer w_down_data, ffi::AnyBuffer w_down_sf, ffi::AnyBuffer w_down_outer,
    ffi::AnyBuffer qkv_fp8_scales,
    ffi::AnyBuffer final_norm_sb, ffi::AnyBuffer conv1pgv, ffi::AnyBuffer head_norm_sb,
    ffi::AnyBuffer linear_g_w, ffi::AnyBuffer pol_w, ffi::AnyBuffer pol_b,
    ffi::AnyBuffer q_w, ffi::AnyBuffer q_b,
    ffi::AnyBuffer pass_pol_w, ffi::AnyBuffer pass_pol_b,
    ffi::AnyBuffer pass_q_w, ffi::AnyBuffer pass_q_b,
    ffi::AnyBuffer val_l1_w, ffi::AnyBuffer val_l1_b,
    ffi::AnyBuffer val_out_w, ffi::AnyBuffer val_out_b,
    ffi::AnyBuffer cache_keys_in,
    ffi::AnyBuffer cache_locks_in,
    ffi::AnyBuffer cache_v_in,
    ffi::AnyBuffer cache_q_in,
    ffi::AnyBuffer cache_wave_in,
    ffi::Result<ffi::AnyBuffer> out_vprobs,
    ffi::Result<ffi::AnyBuffer> out_qprobs,
    ffi::Result<ffi::AnyBuffer> cache_keys_out,
    ffi::Result<ffi::AnyBuffer> cache_locks_out,
    ffi::Result<ffi::AnyBuffer> cache_v_out,
    ffi::Result<ffi::AnyBuffer> cache_q_out,
    ffi::Result<ffi::AnyBuffer> sc_x,
    ffi::Result<ffi::AnyBuffer> sc_act_data,
    ffi::Result<ffi::AnyBuffer> sc_act_sf,
    ffi::Result<ffi::AnyBuffer> sc_qkv,
    int64_t use_cache,
    int64_t attn_prec,
    int64_t ffn_prec,
    int64_t last_mxfp8,
    int64_t stem_in) {
  (void)cache_keys_in; (void)cache_locks_in; (void)cache_v_in; (void)cache_q_in;
  const int A = static_cast<int>(out_qprobs->dimensions()[1]);
  const int K = static_cast<int>(out_vprobs->dimensions()[1]);
  CacheWrite cw{};
  if (use_cache) {
    cw.miss_keys = cptr<CacheKey>(miss_keys);
    cw.table_keys = mptr<CacheKey>(*cache_keys_out);
    cw.table_locks = mptr<uint32_t>(*cache_locks_out);
    cw.table_v = mptr<__nv_bfloat16>(*cache_v_out);
    cw.table_q = mptr<__nv_bfloat16>(*cache_q_out);
    cw.cache_wave = cptr<uint32_t>(cache_wave_in);
  }
  return run_kata_tf_sm120_common(
      stream, obs, cptr<int32_t>(d_boards),
      stem_w, stem_b, attn_norm_sb, ffn_norm_sb, qk_norm_sb, rope_cs,
      w_qkv_data, w_qkv_sf, w_qkv_outer, w_out_data, w_out_sf, w_out_outer,
      w_gu_data, w_gu_sf, w_gu_outer, w_down_data, w_down_sf, w_down_outer,
      qkv_fp8_scales, final_norm_sb, conv1pgv, head_norm_sb, linear_g_w,
      pol_w, pol_b, q_w, q_b, pass_pol_w, pass_pol_b, pass_q_w, pass_q_b,
      val_l1_w, val_l1_b, val_out_w, val_out_b,
      nullptr, mptr<float>(*out_vprobs), mptr<float>(*out_qprobs),
      A, K, (int)attn_prec, (int)ffn_prec, (int)last_mxfp8, (int)stem_in,
      cw, sc_x, sc_act_data, sc_act_sf, sc_qkv);
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    ScacchiKataTfSm120Network, kata_tf_sm120_network_entry,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::AnyBuffer>()  // obs
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()  // stem_w, stem_b
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()  // attn_norm_sb, ffn_norm_sb
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()  // qk_norm_sb, rope_cs
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()  // w_qkv_data, sf, outer
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()  // w_out_data, sf, outer
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()  // w_gu_data, sf, outer
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()  // w_down_data, sf, outer
        .Arg<ffi::AnyBuffer>()  // qkv_fp8_scales
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()  // final_norm_sb, conv1pgv, head_norm_sb
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()  // linear_g_w, pol_w, pol_b
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()  // q_w, q_b
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()  // pass_pol_w, pass_pol_b
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()  // pass_q_w, pass_q_b
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()  // val_l1_w, val_l1_b
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()  // val_out_w, val_out_b
        .Ret<ffi::AnyBuffer>()  // out_logits
        .Ret<ffi::AnyBuffer>()  // out_vprobs
        .Ret<ffi::AnyBuffer>()  // out_qprobs
        .Ret<ffi::AnyBuffer>()  // sc_x
        .Ret<ffi::AnyBuffer>()  // sc_act_data
        .Ret<ffi::AnyBuffer>()  // sc_act_sf
        .Ret<ffi::AnyBuffer>()  // sc_qkv
        .Attr<int64_t>("attn_prec")
        .Attr<int64_t>("ffn_prec")
        .Attr<int64_t>("last_mxfp8")
        .Attr<int64_t>("stem_in")
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    ScacchiKataTfSm120NetworkCompact, kata_tf_sm120_compact_entry,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::AnyBuffer>()  // obs
        .Arg<ffi::AnyBuffer>()  // d_boards
        .Arg<ffi::AnyBuffer>()  // miss_keys
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()  // stem_w, stem_b
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()  // attn_norm_sb, ffn_norm_sb
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()  // qk_norm_sb, rope_cs
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()  // w_qkv
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()  // w_out
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()  // w_gu
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()  // w_down
        .Arg<ffi::AnyBuffer>()  // qkv_fp8_scales
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()  // cache_keys_in
        .Arg<ffi::AnyBuffer>()  // cache_locks_in
        .Arg<ffi::AnyBuffer>()  // cache_v_in
        .Arg<ffi::AnyBuffer>()  // cache_q_in
        .Arg<ffi::AnyBuffer>()  // cache_wave_in
        .Ret<ffi::AnyBuffer>()  // out_vprobs
        .Ret<ffi::AnyBuffer>()  // out_qprobs
        .Ret<ffi::AnyBuffer>()  // cache_keys_out
        .Ret<ffi::AnyBuffer>()  // cache_locks_out
        .Ret<ffi::AnyBuffer>()  // cache_v_out
        .Ret<ffi::AnyBuffer>()  // cache_q_out
        .Ret<ffi::AnyBuffer>()  // sc_x
        .Ret<ffi::AnyBuffer>()  // sc_act_data
        .Ret<ffi::AnyBuffer>()  // sc_act_sf
        .Ret<ffi::AnyBuffer>()  // sc_qkv
        .Attr<int64_t>("use_cache")
        .Attr<int64_t>("attn_prec")
        .Attr<int64_t>("ffn_prec")
        .Attr<int64_t>("last_mxfp8")
        .Attr<int64_t>("stem_in")
);
