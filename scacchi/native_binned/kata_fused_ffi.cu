// XLA FFI entry points for the fused signed-INT8 KataTransformer training kernels.
#include <climits>

#include "kata_fused.cuh"
#include "kata_fused_infer.cuh"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
namespace kf = scacchi_kata_fused;

namespace {

ffi::Error status(cudaError_t error) {
  return error == cudaSuccess ? ffi::Error::Success() : ffi::Error::Internal(cudaGetErrorString(error));
}

ffi::Error ffn_fwd(cudaStream_t stream, ffi::BufferR2<ffi::BF16> x, ffi::BufferR1<ffi::F32> gamma,
                   ffi::BufferR1<ffi::F32> beta, ffi::BufferR2<ffi::S8> wgu, ffi::BufferR1<ffi::F32> sgu,
                   ffi::BufferR2<ffi::S8> wd, ffi::BufferR1<ffi::F32> sd, float eps,
                   ffi::Result<ffi::BufferR2<ffi::BF16>> y, ffi::Result<ffi::BufferR2<ffi::S8>> xnq,
                   ffi::Result<ffi::BufferR1<ffi::F32>> sx, ffi::Result<ffi::BufferR1<ffi::F32>> rstd,
                   ffi::Result<ffi::BufferR2<ffi::U8>> gu) {
  const auto xs = x.dimensions();
  const auto ws = wgu.dimensions();
  const int64_t rows = xs[0], hidden = ws[0] / 2;
  if (rows <= 0 || rows > INT_MAX / (4 * kf::C) || xs[1] != kf::C || ws[1] != kf::C || hidden <= 0 ||
      hidden % kf::GRP != 0 || gamma.element_count() != kf::C || beta.element_count() != kf::C ||
      sgu.element_count() != static_cast<size_t>(2 * hidden) || wd.dimensions()[0] != kf::C ||
      wd.dimensions()[1] != hidden || sd.element_count() != kf::C || y->dimensions()[0] != rows ||
      y->dimensions()[1] != kf::C || xnq->dimensions()[0] != (rows + kf::T - 1) / kf::T * kf::T || xnq->dimensions()[1] != kf::C ||
      sx->element_count() != static_cast<size_t>(rows) || rstd->element_count() != static_cast<size_t>(rows) ||
      gu->dimensions()[0] != rows || gu->dimensions()[1] != 2 * hidden)
    return ffi::Error::InvalidArgument("fused FFN forward: unexpected shapes");
  kf::FfnFwd p{};
  p.x = static_cast<const __nv_bfloat16*>(x.untyped_data());
  p.gamma = gamma.typed_data();
  p.beta = beta.typed_data();
  p.wgu = wgu.typed_data();
  p.sgu = sgu.typed_data();
  p.wd = wd.typed_data();
  p.sd = sd.typed_data();
  p.y = static_cast<__nv_bfloat16*>(y->untyped_data());
  p.xnq = xnq->typed_data();
  p.sx = sx->typed_data();
  p.rstd = rstd->typed_data();
  p.gu = gu->typed_data();
  p.M = static_cast<int>(rows);
  p.F = static_cast<int>(hidden);
  p.eps = eps;
  return status(kf::launch_ffn_fwd(p, stream));
}

// Backward of the FFN branch. dwd holds the down gradient as two halves, one per digit of S', to be added. Processes the batch in chunks of `chunk_tiles` tiles so the quantized
// operands of the two weight-gradient products stay in L2 between the kernel that writes them and
// the kernel that contracts them.
ffi::Error ffn_bwd(cudaStream_t stream, ffi::BufferR2<ffi::BF16> dy, ffi::BufferR1<ffi::F32> sx,
                   ffi::BufferR2<ffi::U8> gu, ffi::BufferR2<ffi::S8> xnq, ffi::BufferR2<ffi::S8> wdt,
                   ffi::BufferR1<ffi::F32> swdt, ffi::BufferR2<ffi::S8> wgt, ffi::BufferR1<ffi::F32> swgt,
                   ffi::BufferR0<ffi::U32> seed, int64_t chunk_tiles, int64_t stochastic,
                   ffi::Result<ffi::BufferR2<ffi::BF16>> dxn, ffi::Result<ffi::BufferR2<ffi::F32>> dwgu,
                   ffi::Result<ffi::BufferR2<ffi::F32>> dwd, ffi::Result<ffi::BufferR2<ffi::S8>> dyq,
                   ffi::Result<ffi::BufferR2<ffi::S8>> spq, ffi::Result<ffi::BufferR1<ffi::F32>> ts,
                   ffi::Result<ffi::BufferR2<ffi::S8>> dgq, ffi::Result<ffi::BufferR1<ffi::F32>> tg,
                   ffi::Result<ffi::BufferR1<ffi::F32>> partial) {
  const int64_t rows = dy.dimensions()[0], hidden = wdt.dimensions()[0];
  const int64_t n_tiles = (rows + kf::T - 1) / kf::T;
  const int64_t groups = hidden / kf::GRP;
  if (rows <= 0 || rows > INT_MAX / (4 * kf::C) || dy.dimensions()[1] != kf::C || hidden <= 0 || hidden % 128 != 0 ||
      chunk_tiles <= 0 || sx.element_count() != static_cast<size_t>(rows) || gu.dimensions()[0] != rows ||
      gu.dimensions()[1] != 2 * hidden || xnq.dimensions()[0] != n_tiles * kf::T || xnq.dimensions()[1] != kf::C ||
      wdt.dimensions()[1] != kf::C || swdt.element_count() != static_cast<size_t>(hidden) ||
      wgt.dimensions()[0] != kf::C || wgt.dimensions()[1] != 2 * hidden || swgt.element_count() != kf::C ||
      dxn->dimensions()[0] != rows || dxn->dimensions()[1] != kf::C || dwgu->dimensions()[0] != 2 * hidden ||
      dwgu->dimensions()[1] != kf::C || dwd->dimensions()[0] != 2 * hidden || dwd->dimensions()[1] != kf::C)
    return ffi::Error::InvalidArgument("fused FFN backward: unexpected shapes");
  const int64_t chunk = chunk_tiles < n_tiles ? chunk_tiles : n_tiles;
  const int64_t chunk_rows = chunk * kf::T;
  // Both weight gradients contract 2 * hidden channels: [gate | up], and the two digits of S'.
  const int splits = kf::dw_splits(static_cast<int>(2 * hidden), 4, static_cast<int>(chunk));
  const size_t need = static_cast<size_t>(kf::C) * static_cast<size_t>(splits) * 2 * hidden;
  if (dyq->dimensions()[0] < chunk_rows || dyq->dimensions()[1] != kf::C || spq->dimensions()[0] < chunk_rows ||
      spq->dimensions()[1] != 2 * hidden || dgq->dimensions()[0] < chunk_rows || dgq->dimensions()[1] != 2 * hidden ||
      ts->element_count() < static_cast<size_t>(chunk * 2 * groups) || tg->element_count() < static_cast<size_t>(chunk * groups) ||
      partial->element_count() < need)
    return ffi::Error::InvalidArgument("fused FFN backward: scratch buffers too small");

  kf::FfnBwd p{};
  p.dy = static_cast<const __nv_bfloat16*>(dy.untyped_data());
  p.sx = sx.typed_data();
  p.gu = gu.typed_data();
  p.wdt = wdt.typed_data();
  p.swdt = swdt.typed_data();
  p.wgt = wgt.typed_data();
  p.swgt = swgt.typed_data();
  p.dxn = static_cast<__nv_bfloat16*>(dxn->untyped_data());
  p.dyq = dyq->typed_data();
  p.spq = spq->typed_data();
  p.ts = ts->typed_data();
  p.dgq = dgq->typed_data();
  p.tg = tg->typed_data();
  p.M = static_cast<int>(rows);
  p.F = static_cast<int>(hidden);
  p.seed = seed.typed_data();
  p.stochastic = static_cast<int>(stochastic);
  for (int64_t tile0 = 0; tile0 < n_tiles; tile0 += chunk) {
    const int nt = static_cast<int>(n_tiles - tile0 < chunk ? n_tiles - tile0 : chunk);
    p.tile0 = static_cast<int>(tile0);
    p.n_tiles = nt;
    if (cudaError_t e = kf::launch_ffn_bwd(p, stream); e != cudaSuccess) return status(e);
    const int64_t first = tile0 * kf::T;
    kf::DwGemm d{};
    d.n_tiles = nt;
    d.partial = partial->typed_data();
    d.P = dgq->typed_data();
    d.Q = xnq.typed_data() + first * kf::C;
    d.tscale = tg->typed_data();
    d.NP = static_cast<int>(2 * hidden);
    d.GP = 128;
    if (cudaError_t e = kf::launch_dw<4>(d, dwgu->typed_data(), tile0 > 0, stream); e != cudaSuccess) return status(e);
    d.P = spq->typed_data();
    d.Q = dyq->typed_data();
    d.tscale = ts->typed_data();
    d.NP = static_cast<int>(2 * hidden);  // high digits, then low digits
    d.GP = kf::GRP;
    if (cudaError_t e = kf::launch_dw<4>(d, dwd->typed_data(), tile0 > 0, stream); e != cudaSuccess) return status(e);
  }
  return ffi::Error::Success();
}

constexpr int DW_ATTN = 2;  // 64 channels of the A operand per CTA: divides both 576 and 192

ffi::Error qkv_fwd(cudaStream_t stream, ffi::BufferR2<ffi::BF16> x, ffi::BufferR1<ffi::F32> gamma,
                   ffi::BufferR1<ffi::F32> beta, ffi::BufferR2<ffi::S8> w, ffi::BufferR1<ffi::F32> sw, float eps,
                   ffi::Result<ffi::BufferR2<ffi::BF16>> qkv, ffi::Result<ffi::BufferR2<ffi::S8>> xnq,
                   ffi::Result<ffi::BufferR1<ffi::F32>> sx, ffi::Result<ffi::BufferR1<ffi::F32>> rstd) {
  const int64_t rows = x.dimensions()[0];
  if (rows <= 0 || rows > INT_MAX / (4 * kf::QKV) || x.dimensions()[1] != kf::C || gamma.element_count() != kf::C ||
      beta.element_count() != kf::C || w.dimensions()[0] != kf::QKV || w.dimensions()[1] != kf::C ||
      sw.element_count() != kf::QKV || qkv->dimensions()[0] != rows || qkv->dimensions()[1] != kf::QKV ||
      xnq->dimensions()[0] != (rows + kf::T - 1) / kf::T * kf::T || xnq->dimensions()[1] != kf::C ||
      sx->element_count() != static_cast<size_t>(rows) || rstd->element_count() != static_cast<size_t>(rows))
    return ffi::Error::InvalidArgument("fused QKV projection forward: unexpected shapes");
  kf::QkvFwd p{};
  p.x = static_cast<const __nv_bfloat16*>(x.untyped_data());
  p.gamma = gamma.typed_data();
  p.beta = beta.typed_data();
  p.w = w.typed_data();
  p.sw = sw.typed_data();
  p.qkv = static_cast<__nv_bfloat16*>(qkv->untyped_data());
  p.xnq = xnq->typed_data();
  p.sx = sx->typed_data();
  p.rstd = rstd->typed_data();
  p.M = static_cast<int>(rows);
  p.eps = eps;
  return status(kf::launch_qkv_fwd(p, stream));
}

ffi::Error out_fwd(cudaStream_t stream, ffi::BufferR2<ffi::BF16> att, ffi::BufferR2<ffi::BF16> x,
                   ffi::BufferR2<ffi::S8> w, ffi::BufferR1<ffi::F32> sw, ffi::Result<ffi::BufferR2<ffi::BF16>> y) {
  const int64_t rows = x.dimensions()[0];
  if (rows <= 0 || rows > INT_MAX / (4 * kf::C) || x.dimensions()[1] != kf::C || att.dimensions()[0] != rows ||
      att.dimensions()[1] != kf::C || w.dimensions()[0] != kf::C || w.dimensions()[1] != kf::C ||
      sw.element_count() != kf::C || y->dimensions()[0] != rows || y->dimensions()[1] != kf::C)
    return ffi::Error::InvalidArgument("fused output projection forward: unexpected shapes");
  kf::OutFwd p{};
  p.att = static_cast<const __nv_bfloat16*>(att.untyped_data());
  p.x = static_cast<const __nv_bfloat16*>(x.untyped_data());
  p.w = w.typed_data();
  p.sw = sw.typed_data();
  p.y = static_cast<__nv_bfloat16*>(y->untyped_data());
  p.M = static_cast<int>(rows);
  return status(kf::launch_out_fwd(p, stream));
}

// Backward of the output projection: d attended and the Wout gradient [attended channel][output channel]
// as two halves, one per digit of the attended operand, to be added.
ffi::Error out_bwd(cudaStream_t stream, ffi::BufferR2<ffi::BF16> dy, ffi::BufferR2<ffi::BF16> att,
                   ffi::BufferR2<ffi::S8> wt, ffi::BufferR1<ffi::F32> swt, ffi::BufferR0<ffi::U32> seed,
                   int64_t chunk_tiles, int64_t stochastic, ffi::Result<ffi::BufferR2<ffi::BF16>> datt,
                   ffi::Result<ffi::BufferR2<ffi::F32>> dw, ffi::Result<ffi::BufferR2<ffi::S8>> dyq,
                   ffi::Result<ffi::BufferR2<ffi::S8>> atq, ffi::Result<ffi::BufferR1<ffi::F32>> ts,
                   ffi::Result<ffi::BufferR1<ffi::F32>> partial) {
  const int64_t rows = dy.dimensions()[0];
  const int64_t n_tiles = (rows + kf::T - 1) / kf::T;
  if (rows <= 0 || rows > INT_MAX / (4 * kf::C) || dy.dimensions()[1] != kf::C || att.dimensions()[0] != rows ||
      att.dimensions()[1] != kf::C || wt.dimensions()[0] != kf::C || wt.dimensions()[1] != kf::C ||
      swt.element_count() != kf::C || chunk_tiles <= 0 || datt->dimensions()[0] != rows || datt->dimensions()[1] != kf::C ||
      dw->dimensions()[0] != 2 * kf::C || dw->dimensions()[1] != kf::C)
    return ffi::Error::InvalidArgument("fused output projection backward: unexpected shapes");
  const int64_t chunk = chunk_tiles < n_tiles ? chunk_tiles : n_tiles;
  const int splits = kf::dw_splits(2 * kf::C, DW_ATTN, static_cast<int>(chunk));
  if (dyq->dimensions()[0] < chunk * kf::T || dyq->dimensions()[1] != kf::C || atq->dimensions()[0] < chunk * kf::T ||
      atq->dimensions()[1] != 2 * kf::C || ts->element_count() < static_cast<size_t>(2 * chunk) ||
      partial->element_count() < static_cast<size_t>(splits) * 2 * kf::C * kf::C)
    return ffi::Error::InvalidArgument("fused output projection backward: scratch buffers too small");
  kf::OutBwd p{};
  p.dy = static_cast<const __nv_bfloat16*>(dy.untyped_data());
  p.att = static_cast<const __nv_bfloat16*>(att.untyped_data());
  p.wt = wt.typed_data();
  p.swt = swt.typed_data();
  p.datt = static_cast<__nv_bfloat16*>(datt->untyped_data());
  p.dyq = dyq->typed_data();
  p.atq = atq->typed_data();
  p.ts = ts->typed_data();
  p.M = static_cast<int>(rows);
  p.seed = seed.typed_data();
  p.stochastic = static_cast<int>(stochastic);
  for (int64_t tile0 = 0; tile0 < n_tiles; tile0 += chunk) {
    const int nt = static_cast<int>(n_tiles - tile0 < chunk ? n_tiles - tile0 : chunk);
    p.tile0 = static_cast<int>(tile0);
    p.n_tiles = nt;
    if (cudaError_t e = kf::launch_out_bwd(p, stream); e != cudaSuccess) return status(e);
    kf::DwGemm d{};
    d.n_tiles = nt;
    d.partial = partial->typed_data();
    d.P = atq->typed_data();
    d.Q = dyq->typed_data();
    d.tscale = ts->typed_data();
    d.NP = 2 * kf::C;  // high digits, then low digits
    d.GP = kf::C;
    if (cudaError_t e = kf::launch_dw<DW_ATTN>(d, dw->typed_data(), tile0 > 0, stream); e != cudaSuccess) return status(e);
  }
  return ffi::Error::Success();
}

// Backward of the QKV projection: dxn and the Wqkv gradient [projected channel][input channel].
ffi::Error qkv_bwd(cudaStream_t stream, ffi::BufferR2<ffi::BF16> dqkv, ffi::BufferR1<ffi::F32> sx,
                   ffi::BufferR2<ffi::S8> xnq, ffi::BufferR2<ffi::S8> wt, ffi::BufferR1<ffi::F32> swt,
                   ffi::BufferR0<ffi::U32> seed, int64_t chunk_tiles, int64_t stochastic,
                   ffi::Result<ffi::BufferR2<ffi::BF16>> dxn, ffi::Result<ffi::BufferR2<ffi::F32>> dw,
                   ffi::Result<ffi::BufferR2<ffi::S8>> dqq, ffi::Result<ffi::BufferR1<ffi::F32>> tq,
                   ffi::Result<ffi::BufferR1<ffi::F32>> partial) {
  const int64_t rows = dqkv.dimensions()[0];
  const int64_t n_tiles = (rows + kf::T - 1) / kf::T;
  if (rows <= 0 || rows > INT_MAX / (4 * kf::QKV) || dqkv.dimensions()[1] != kf::QKV ||
      sx.element_count() != static_cast<size_t>(rows) || xnq.dimensions()[0] != n_tiles * kf::T ||
      xnq.dimensions()[1] != kf::C || wt.dimensions()[0] != kf::C || wt.dimensions()[1] != kf::QKV ||
      swt.element_count() != kf::C || chunk_tiles <= 0 || dxn->dimensions()[0] != rows || dxn->dimensions()[1] != kf::C ||
      dw->dimensions()[0] != kf::QKV || dw->dimensions()[1] != kf::C)
    return ffi::Error::InvalidArgument("fused QKV projection backward: unexpected shapes");
  const int64_t chunk = chunk_tiles < n_tiles ? chunk_tiles : n_tiles;
  const int splits = kf::dw_splits(kf::QKV, DW_ATTN, static_cast<int>(chunk));
  if (dqq->dimensions()[0] < chunk * kf::T || dqq->dimensions()[1] != kf::QKV ||
      tq->element_count() < static_cast<size_t>(chunk * kf::QBLOCKS) ||
      partial->element_count() < static_cast<size_t>(splits) * kf::QKV * kf::C)
    return ffi::Error::InvalidArgument("fused QKV projection backward: scratch buffers too small");
  kf::QkvBwd p{};
  p.dqkv = static_cast<const __nv_bfloat16*>(dqkv.untyped_data());
  p.sx = sx.typed_data();
  p.wt = wt.typed_data();
  p.swt = swt.typed_data();
  p.dxn = static_cast<__nv_bfloat16*>(dxn->untyped_data());
  p.dqq = dqq->typed_data();
  p.tq = tq->typed_data();
  p.M = static_cast<int>(rows);
  p.seed = seed.typed_data();
  p.stochastic = static_cast<int>(stochastic);
  for (int64_t tile0 = 0; tile0 < n_tiles; tile0 += chunk) {
    const int nt = static_cast<int>(n_tiles - tile0 < chunk ? n_tiles - tile0 : chunk);
    p.tile0 = static_cast<int>(tile0);
    p.n_tiles = nt;
    if (cudaError_t e = kf::launch_qkv_bwd(p, stream); e != cudaSuccess) return status(e);
    kf::DwGemm d{};
    d.n_tiles = nt;
    d.partial = partial->typed_data();
    d.P = dqq->typed_data();
    d.Q = xnq.typed_data() + tile0 * kf::T * kf::C;
    d.tscale = tq->typed_data();
    d.NP = kf::QKV;
    d.GP = kf::QBLK;
    if (cudaError_t e = kf::launch_dw<DW_ATTN>(d, dw->typed_data(), tile0 > 0, stream); e != cudaSuccess) return status(e);
  }
  return ffi::Error::Success();
}

ffi::Error attn_fwd(cudaStream_t stream, ffi::BufferR2<ffi::BF16> qkv, ffi::BufferR2<ffi::F32> affine,
                    ffi::BufferR2<ffi::F32> trig, int64_t positions, float eps, ffi::Result<ffi::BufferR2<ffi::BF16>> out) {
  const int64_t rows = qkv.dimensions()[0];
  if (positions <= 0 || positions > kf::AT_ROWS || rows <= 0 || rows % positions != 0 || rows > INT_MAX / 1152 ||
      qkv.dimensions()[1] != 3 * kf::AT_H * kf::AT_D || affine.dimensions()[0] != 4 || affine.dimensions()[1] != kf::AT_D ||
      trig.dimensions()[0] != positions * kf::AT_H || trig.dimensions()[1] != kf::AT_D ||
      out->dimensions()[0] != rows || out->dimensions()[1] != kf::AT_H * kf::AT_D)
    return ffi::Error::InvalidArgument("fused attention forward: unexpected shapes");
  kf::AttnFwd p{};
  p.qkv = static_cast<const __nv_bfloat16*>(qkv.untyped_data());
  p.affine = affine.typed_data();
  p.trig = trig.typed_data();
  p.out = static_cast<__nv_bfloat16*>(out->untyped_data());
  p.B = static_cast<int>(rows / positions);
  p.S = static_cast<int>(positions);
  p.eps = eps;
  return status(kf::launch_attn_fwd(p, stream));
}

ffi::Error attn_bwd(cudaStream_t stream, ffi::BufferR2<ffi::BF16> qkv, ffi::BufferR2<ffi::F32> affine,
                    ffi::BufferR2<ffi::F32> trig, ffi::BufferR2<ffi::BF16> dout, ffi::BufferR0<ffi::U32> seed,
                    int64_t positions, int64_t width, float eps, int64_t stochastic,
                    ffi::Result<ffi::BufferR2<ffi::BF16>> dqkv, ffi::Result<ffi::BufferR2<ffi::F32>> dparams) {
  const int64_t rows = qkv.dimensions()[0];
  if (positions <= 0 || positions > kf::AT_ROWS || width <= 0 || positions % width != 0 || rows <= 0 ||
      rows % positions != 0 || rows > INT_MAX / 1152 || qkv.dimensions()[1] != 3 * kf::AT_H * kf::AT_D ||
      affine.dimensions()[0] != 4 || affine.dimensions()[1] != kf::AT_D || trig.dimensions()[0] != positions * kf::AT_H ||
      trig.dimensions()[1] != kf::AT_D || dout.dimensions()[0] != rows || dout.dimensions()[1] != kf::AT_H * kf::AT_D ||
      dqkv->dimensions()[0] != rows || dqkv->dimensions()[1] != 3 * kf::AT_H * kf::AT_D)
    return ffi::Error::InvalidArgument("fused attention backward: unexpected shapes");
  const int64_t boards = rows / positions;
  const int64_t grid = boards < kf::sm_count() ? boards : kf::sm_count();
  if (dparams->dimensions()[0] != grid * kf::AT_THREADS || dparams->dimensions()[1] != 32)
    return ffi::Error::InvalidArgument("fused attention backward: unexpected parameter-gradient scratch shape");
  kf::AttnBwd p{};
  p.qkv = static_cast<const __nv_bfloat16*>(qkv.untyped_data());
  p.affine = affine.typed_data();
  p.trig = trig.typed_data();
  p.dout = static_cast<const __nv_bfloat16*>(dout.untyped_data());
  p.dqkv = static_cast<__nv_bfloat16*>(dqkv->untyped_data());
  p.dparams = dparams->typed_data();
  p.seed = seed.typed_data();
  p.B = static_cast<int>(boards);
  p.S = static_cast<int>(positions);
  p.W = static_cast<int>(width);
  p.eps = eps;
  p.stochastic = stochastic != 0;
  return status(kf::launch_attn_bwd(p, stream));
}

// Inference: one board-resident kernel from the observation planes (or a BF16 stream) to the beliefs (or a
// BF16 stream). Inputs and outputs of the parts that are switched off are one-element placeholders.
ffi::Error net_fwd(cudaStream_t stream, ffi::BufferR2<ffi::PRED> obs, ffi::BufferR2<ffi::BF16> x, ffi::BufferR2<ffi::S8> w,
                   ffi::BufferR2<ffi::F32> tables, ffi::BufferR2<ffi::F32> trig, ffi::BufferR1<ffi::F32> aux,
                   int64_t boards, int64_t positions, int64_t width, int64_t ffn, int64_t obs_channels, int64_t actions,
                   int64_t bins, float eps, float qk_eps, int64_t attention, int64_t stem, int64_t heads, int64_t layers,
                   ffi::Result<ffi::BufferR2<ffi::BF16>> y, ffi::Result<ffi::BufferR2<ffi::F32>> logits,
                   ffi::Result<ffi::BufferR1<ffi::F32>> value, ffi::Result<ffi::BufferR2<ffi::F32>> value_probs,
                   ffi::Result<ffi::BufferR3<ffi::F32>> action_probs) {
  const int64_t stream_layers = tables.dimensions()[0];
  const int64_t per_layer = kf::IN_ATT_BLOCKS + 3 * (ffn / kf::GRP);
  const int64_t rows = boards * positions;
  if (boards <= 0 || positions <= 0 || positions > kf::IN_CELLS || width <= 0 || positions % width != 0 ||
      rows > INT_MAX / (4 * kf::C) || stream_layers <= 0 || layers < 0 || layers > stream_layers || ffn <= 0 ||
      ffn % kf::GRP != 0 || w.dimensions()[0] != 2 * kf::IN_EDGE_BLOCKS + stream_layers * per_layer ||
      w.dimensions()[1] != kf::IN_WBLK || tables.dimensions()[1] != kf::IN_TABLE ||
      trig.dimensions()[0] != stream_layers * positions * 6 || trig.dimensions()[1] != 32 || bins < 2 ||
      bins > kf::IN_MAX_BINS || aux.element_count() != static_cast<size_t>(kf::aux_floats(static_cast<int>(bins))))
    return ffi::Error::InvalidArgument("fused inference network: unexpected shapes");
  if (stem ? (obs_channels <= 0 || 9 * (obs_channels + 1) > kf::C || obs.dimensions()[0] != boards ||
              obs.dimensions()[1] != positions * obs_channels)
           : (x.dimensions()[0] != rows || x.dimensions()[1] != kf::C))
    return ffi::Error::InvalidArgument("fused inference network: unexpected input shape");
  if (heads ? ((actions != positions && actions != positions + 1) || logits->dimensions()[0] != boards ||
               logits->dimensions()[1] != actions || value->element_count() != static_cast<size_t>(boards) ||
               value_probs->dimensions()[0] != boards || value_probs->dimensions()[1] != bins ||
               action_probs->dimensions()[0] != boards || action_probs->dimensions()[1] != actions ||
               action_probs->dimensions()[2] != bins)
            : (y->dimensions()[0] != rows || y->dimensions()[1] != kf::C))
    return ffi::Error::InvalidArgument("fused inference network: unexpected output shape");
  // The stream is copied in 16-byte vectors. A buffer off a 128-byte boundary only slows the copies, and they
  // hide behind the products (measured: under 1% at 64 bytes off, 2.5% at 16).
  if (reinterpret_cast<uintptr_t>(w.typed_data()) % 16 != 0 || (!stem && reinterpret_cast<uintptr_t>(x.untyped_data()) % 16 != 0))
    return ffi::Error::InvalidArgument("fused inference network: buffers must be 16-byte aligned");
  kf::NetFwd p{};
  p.obs = reinterpret_cast<const uint8_t*>(obs.untyped_data());
  p.x = static_cast<const __nv_bfloat16*>(x.untyped_data());
  p.w = w.typed_data();
  p.tables = tables.typed_data();
  p.trig = trig.typed_data();
  p.aux = aux.typed_data();
  p.y = static_cast<__nv_bfloat16*>(y->untyped_data());
  p.logits = logits->typed_data();
  p.value = value->typed_data();
  p.value_probs = value_probs->typed_data();
  p.action_probs = action_probs->typed_data();
  p.B = static_cast<int>(boards);
  p.S = static_cast<int>(positions);
  p.W = static_cast<int>(width);
  p.L = static_cast<int>(stream_layers);
  p.F = static_cast<int>(ffn);
  p.obs_ch = static_cast<int>(obs_channels);
  p.A = static_cast<int>(actions);
  p.K = static_cast<int>(bins);
  p.eps = eps;
  p.qk_eps = qk_eps;
  p.attention = static_cast<int>(attention);
  p.stem = static_cast<int>(stem);
  p.heads = static_cast<int>(heads);
  p.layers = static_cast<int>(layers);
  return status(kf::launch_net_fwd(p, stream));
}

}  // namespace

extern "C" int ScacchiKataFusedSmCount() { return kf::sm_count(); }

XLA_FFI_DEFINE_HANDLER_SYMBOL(ScacchiKataFusedFfnBwd, ffn_bwd,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::BufferR2<ffi::BF16>>()
                                  .Arg<ffi::BufferR1<ffi::F32>>()
                                  .Arg<ffi::BufferR2<ffi::U8>>()
                                  .Arg<ffi::BufferR2<ffi::S8>>()
                                  .Arg<ffi::BufferR2<ffi::S8>>()
                                  .Arg<ffi::BufferR1<ffi::F32>>()
                                  .Arg<ffi::BufferR2<ffi::S8>>()
                                  .Arg<ffi::BufferR1<ffi::F32>>()
                                  .Arg<ffi::BufferR0<ffi::U32>>()
                                  .Attr<int64_t>("chunk_tiles")
                                  .Attr<int64_t>("stochastic")
                                  .Ret<ffi::BufferR2<ffi::BF16>>()
                                  .Ret<ffi::BufferR2<ffi::F32>>()
                                  .Ret<ffi::BufferR2<ffi::F32>>()
                                  .Ret<ffi::BufferR2<ffi::S8>>()
                                  .Ret<ffi::BufferR2<ffi::S8>>()
                                  .Ret<ffi::BufferR1<ffi::F32>>()
                                  .Ret<ffi::BufferR2<ffi::S8>>()
                                  .Ret<ffi::BufferR1<ffi::F32>>()
                                  .Ret<ffi::BufferR1<ffi::F32>>(),
                              {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(ScacchiKataFusedFfnFwd, ffn_fwd,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::BufferR2<ffi::BF16>>()
                                  .Arg<ffi::BufferR1<ffi::F32>>()
                                  .Arg<ffi::BufferR1<ffi::F32>>()
                                  .Arg<ffi::BufferR2<ffi::S8>>()
                                  .Arg<ffi::BufferR1<ffi::F32>>()
                                  .Arg<ffi::BufferR2<ffi::S8>>()
                                  .Arg<ffi::BufferR1<ffi::F32>>()
                                  .Attr<float>("eps")
                                  .Ret<ffi::BufferR2<ffi::BF16>>()
                                  .Ret<ffi::BufferR2<ffi::S8>>()
                                  .Ret<ffi::BufferR1<ffi::F32>>()
                                  .Ret<ffi::BufferR1<ffi::F32>>()
                                  .Ret<ffi::BufferR2<ffi::U8>>(),
                              {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(ScacchiKataFusedAttnFwd, attn_fwd,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::BufferR2<ffi::BF16>>()
                                  .Arg<ffi::BufferR2<ffi::F32>>()
                                  .Arg<ffi::BufferR2<ffi::F32>>()
                                  .Attr<int64_t>("positions")
                                  .Attr<float>("eps")
                                  .Ret<ffi::BufferR2<ffi::BF16>>(),
                              {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(ScacchiKataFusedAttnBwd, attn_bwd,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::BufferR2<ffi::BF16>>()
                                  .Arg<ffi::BufferR2<ffi::F32>>()
                                  .Arg<ffi::BufferR2<ffi::F32>>()
                                  .Arg<ffi::BufferR2<ffi::BF16>>()
                                  .Arg<ffi::BufferR0<ffi::U32>>()
                                  .Attr<int64_t>("positions")
                                  .Attr<int64_t>("width")
                                  .Attr<float>("eps")
                                  .Attr<int64_t>("stochastic")
                                  .Ret<ffi::BufferR2<ffi::BF16>>()
                                  .Ret<ffi::BufferR2<ffi::F32>>(),
                              {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(ScacchiKataFusedQkvFwd, qkv_fwd,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::BufferR2<ffi::BF16>>()
                                  .Arg<ffi::BufferR1<ffi::F32>>()
                                  .Arg<ffi::BufferR1<ffi::F32>>()
                                  .Arg<ffi::BufferR2<ffi::S8>>()
                                  .Arg<ffi::BufferR1<ffi::F32>>()
                                  .Attr<float>("eps")
                                  .Ret<ffi::BufferR2<ffi::BF16>>()
                                  .Ret<ffi::BufferR2<ffi::S8>>()
                                  .Ret<ffi::BufferR1<ffi::F32>>()
                                  .Ret<ffi::BufferR1<ffi::F32>>(),
                              {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(ScacchiKataFusedOutFwd, out_fwd,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::BufferR2<ffi::BF16>>()
                                  .Arg<ffi::BufferR2<ffi::BF16>>()
                                  .Arg<ffi::BufferR2<ffi::S8>>()
                                  .Arg<ffi::BufferR1<ffi::F32>>()
                                  .Ret<ffi::BufferR2<ffi::BF16>>(),
                              {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(ScacchiKataFusedOutBwd, out_bwd,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::BufferR2<ffi::BF16>>()
                                  .Arg<ffi::BufferR2<ffi::BF16>>()
                                  .Arg<ffi::BufferR2<ffi::S8>>()
                                  .Arg<ffi::BufferR1<ffi::F32>>()
                                  .Arg<ffi::BufferR0<ffi::U32>>()
                                  .Attr<int64_t>("chunk_tiles")
                                  .Attr<int64_t>("stochastic")
                                  .Ret<ffi::BufferR2<ffi::BF16>>()
                                  .Ret<ffi::BufferR2<ffi::F32>>()
                                  .Ret<ffi::BufferR2<ffi::S8>>()
                                  .Ret<ffi::BufferR2<ffi::S8>>()
                                  .Ret<ffi::BufferR1<ffi::F32>>()
                                  .Ret<ffi::BufferR1<ffi::F32>>(),
                              {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(ScacchiKataFusedQkvBwd, qkv_bwd,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::BufferR2<ffi::BF16>>()
                                  .Arg<ffi::BufferR1<ffi::F32>>()
                                  .Arg<ffi::BufferR2<ffi::S8>>()
                                  .Arg<ffi::BufferR2<ffi::S8>>()
                                  .Arg<ffi::BufferR1<ffi::F32>>()
                                  .Arg<ffi::BufferR0<ffi::U32>>()
                                  .Attr<int64_t>("chunk_tiles")
                                  .Attr<int64_t>("stochastic")
                                  .Ret<ffi::BufferR2<ffi::BF16>>()
                                  .Ret<ffi::BufferR2<ffi::F32>>()
                                  .Ret<ffi::BufferR2<ffi::S8>>()
                                  .Ret<ffi::BufferR1<ffi::F32>>()
                                  .Ret<ffi::BufferR1<ffi::F32>>(),
                              {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(ScacchiKataFusedNetFwd, net_fwd,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::BufferR2<ffi::PRED>>()
                                  .Arg<ffi::BufferR2<ffi::BF16>>()
                                  .Arg<ffi::BufferR2<ffi::S8>>()
                                  .Arg<ffi::BufferR2<ffi::F32>>()
                                  .Arg<ffi::BufferR2<ffi::F32>>()
                                  .Arg<ffi::BufferR1<ffi::F32>>()
                                  .Attr<int64_t>("boards")
                                  .Attr<int64_t>("positions")
                                  .Attr<int64_t>("width")
                                  .Attr<int64_t>("ffn")
                                  .Attr<int64_t>("obs_channels")
                                  .Attr<int64_t>("actions")
                                  .Attr<int64_t>("bins")
                                  .Attr<float>("eps")
                                  .Attr<float>("qk_eps")
                                  .Attr<int64_t>("attention")
                                  .Attr<int64_t>("stem")
                                  .Attr<int64_t>("heads")
                                  .Attr<int64_t>("layers")
                                  .Ret<ffi::BufferR2<ffi::BF16>>()
                                  .Ret<ffi::BufferR2<ffi::F32>>()
                                  .Ret<ffi::BufferR1<ffi::F32>>()
                                  .Ret<ffi::BufferR2<ffi::F32>>()
                                  .Ret<ffi::BufferR3<ffi::F32>>(),
                              {ffi::Traits::kCmdBufferCompatible});
