// Pack both orientations of dY for MXFP8 dX and split-K dW in one read.
#include <algorithm>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "xla/ffi/api/ffi.h"
#include "sm120_mxfp.cuh"

namespace ffi = xla::ffi;
namespace {
using namespace scacchi_sm120;

__device__ uint8_t block_scale(float value) {
    uint32_t peak = __reduce_max_sync(0xffffffff, __float_as_uint(fabsf(value)));
    uint32_t scale = __float_as_uint(__uint_as_float(peak) * (1.f / 448.f));
    return static_cast<uint8_t>(max(1u, min(254u, (scale + 0x7fffffu) >> 23)));
}

__device__ uint8_t encode(float value, uint8_t scale, uint32_t index, uint32_t seed) {
    // Multiplication by the exact reciprocal power of two avoids a division.
    float scaled = value * __uint_as_float((254u - scale) << 23);
    return cvt_e4m3_sr(scaled, hash_rng(index, 0u, seed));
}

template<class T>
__global__ void quantize_grad_both(const T* grad, int rows, int cols, int chunk,
                                   const uint32_t* seeds, uint8_t* row_q, uint8_t* row_s,
                                   uint8_t* col_q, uint8_t* col_s) {
    __shared__ float tile[32][33];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int r0 = blockIdx.y * 32, c0 = blockIdx.x * 32;
    // Each warp handles one consecutive block. Tile stores stay coalesced in
    // both output layouts. The padded stride prevents transpose bank conflicts.
    #pragma unroll
    for (int i = warp; i < 32; i += 8) {
        int row = r0 + i, col = c0 + lane;
        float v = row < rows ? static_cast<float>(grad[row * cols + col]) : 0.f;
        tile[i][lane] = v;
        if (row < rows) {
            uint8_t s = block_scale(v);
            int index = row * cols + col;
            row_q[index] = encode(v, s, index, seeds[0]);
            if (!lane) row_s[index / 32] = s;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int i = warp; i < 32; i += 8) {
        int col = c0 + i, row = r0 + lane;
        int index = ((row / chunk) * cols + col) * chunk + row % chunk;
        float v = tile[lane][i];
        uint8_t s = block_scale(v);
        col_q[index] = encode(v, s, index, seeds[1]);
        if (!lane) col_s[index / 32] = s;
    }
}

ffi::Error run(cudaStream_t stream, ffi::AnyBuffer grad, ffi::BufferR1<ffi::U32> seeds,
               ffi::Result<ffi::BufferR2<ffi::U8>> row_q,
               ffi::Result<ffi::BufferR2<ffi::U8>> row_s,
               ffi::Result<ffi::BufferR3<ffi::U8>> col_q,
               ffi::Result<ffi::BufferR3<ffi::U8>> col_s) {
    auto dims = grad.dimensions();
    if (dims.size() != 2 || dims[0] <= 0 || dims[1] <= 0 || dims[1] % 32 ||
        seeds.dimensions()[0] != 2) {
        return ffi::Error::InvalidArgument("MXFP8 gradient expects [M,N], N aligned to 32 and two seeds");
    }
    auto rows = dims[0], cols = dims[1], groups = col_q->dimensions()[0],
         chunk = col_q->dimensions()[2];
    if (groups <= 0 || chunk <= 0 || chunk % 32 || groups != (rows + chunk - 1) / chunk ||
        rows * cols > INT32_MAX || groups * chunk * cols > INT32_MAX ||
        row_q->dimensions()[0] != rows || row_q->dimensions()[1] != cols ||
        row_s->dimensions()[0] != rows || row_s->dimensions()[1] != cols / 32 ||
        col_q->dimensions()[1] != cols || col_s->dimensions()[0] != groups ||
        col_s->dimensions()[1] != cols || col_s->dimensions()[2] != chunk / 32 ||
        groups * chunk / 32 > 65535) {
        return ffi::Error::InvalidArgument("Incompatible MXFP8 gradient output shapes");
    }
    dim3 grid(cols / 32, groups * chunk / 32);
    auto launch = [&](auto* data) {
        quantize_grad_both<<<grid, 256, 0, stream>>>(data, rows, cols, chunk, seeds.typed_data(),
                row_q->typed_data(), row_s->typed_data(), col_q->typed_data(), col_s->typed_data());
    };
    if (grad.element_type() == ffi::DataType::BF16)
        launch(reinterpret_cast<const __nv_bfloat16*>(grad.untyped_data()));
    else if (grad.element_type() == ffi::DataType::F32)
        launch(reinterpret_cast<const float*>(grad.untyped_data()));
    else
        return ffi::Error::InvalidArgument("Expected BF16 or FP32 output cotangents");
    cudaError_t error = cudaGetLastError();
    return error == cudaSuccess ? ffi::Error::Success() : ffi::Error::Internal(cudaGetErrorString(error));
}
} // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(ScacchiKataTrainQuantGrad, run, ffi::Ffi::Bind()
    .Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<ffi::AnyBuffer>().Arg<ffi::BufferR1<ffi::U32>>()
    .Ret<ffi::BufferR2<ffi::U8>>().Ret<ffi::BufferR2<ffi::U8>>()
    .Ret<ffi::BufferR3<ffi::U8>>().Ret<ffi::BufferR3<ffi::U8>>());

namespace {
// The forward and transpose MXFP8 tiles are produced from the same quantized
// elements. Only the MXFP8 transposes have to survive until the backward pass.
template<class T, bool NVFP4, bool ACTIVATION>
__global__ void pack_operand_both(const T* input, int rows, int cols, int chunk,
                                  const float* outer, const uint32_t* seed,
                                  uint8_t* row_q, uint8_t* row_s,
                                  uint8_t* col_q, uint8_t* col_s) {
    using namespace scacchi_sm120;
    __shared__ float tile[32][65];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int r0 = blockIdx.y * 32, c0 = blockIdx.x * 64;
    #pragma unroll
    for (int i = warp; i < 32; i += 8) {
        int row = r0 + i, col = c0 + lane * 2;
        bool valid = row < rows && col < cols;
        float v0 = valid ? static_cast<float>(input[row * cols + col]) : 0.f;
        float v1 = valid ? static_cast<float>(input[row * cols + col + 1]) : 0.f;
        float d0, d1;
        int index = row * cols + col;
        if constexpr (NVFP4) {
            float multiplier = row < rows ? outer[ACTIVATION ? row : 0] : 1.f;
            uint8_t scale, packed;
            quant_oct16_nvfp4<ACTIVATION>(v0, v1, __frcp_rn(multiplier), scale, packed);
            if (valid) {
                row_q[index / 2] = packed;
                if (!(lane % 8)) row_s[index / 16] = scale;
            }
            float2 decoded = e2m1x2_to_f32(packed);
            float gain = ue4m3_to_f32(scale) * multiplier;
            d0 = decoded.x * gain; d1 = decoded.y * gain;
        } else {
            uint8_t scale; uint16_t packed;
            quant_hex32_mxfp8(v0, v1, scale, packed);
            if (valid) {
                reinterpret_cast<uint16_t*>(row_q)[index / 2] = packed;
                if (!(lane % 16)) row_s[index / 32] = scale;
            }
            uint32_t h2;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(packed));
            const __half2 pair = *reinterpret_cast<__half2*>(&h2);
            float gain = __uint_as_float(static_cast<uint32_t>(scale) << 23);
            d0 = __low2float(pair) * gain; d1 = __high2float(pair) * gain;
        }
        tile[i][lane * 2] = d0;
        tile[i][lane * 2 + 1] = d1;
    }
    __syncthreads();
    #pragma unroll
    for (int i = warp; i < 64; i += 8) {
        int col = c0 + i;
        if (col < cols) {
            int row = r0 + lane;
            int index = ((row / chunk) * cols + col) * chunk + row % chunk;
            float value = tile[lane][i];
            uint8_t scale = block_scale(value);
            col_q[index] = encode(value, scale, index, *seed);
            if (!lane) col_s[index / 32] = scale;
        }
    }
}

ffi::Error pack(cudaStream_t stream, ffi::AnyBuffer x, ffi::AnyBuffer outer,
                ffi::BufferR0<ffi::U32> seed, int64_t format,
                ffi::Result<ffi::BufferR2<ffi::U8>> rq, ffi::Result<ffi::BufferR2<ffi::U8>> rs,
                ffi::Result<ffi::BufferR3<ffi::U8>> tq, ffi::Result<ffi::BufferR3<ffi::U8>> ts) {
    auto dims = x.dimensions();
    if (dims.size() != 2 || dims[0] <= 0 || dims[1] <= 0 || dims[1] % 32 ||
        outer.element_type() != ffi::DataType::F32 || format < 0 || format > 2)
        return ffi::Error::InvalidArgument("Invalid training operand shape or format");
    const int64_t rows = dims[0], cols = dims[1], groups = tq->dimensions()[0],
                  chunk = tq->dimensions()[2];
    const bool nvfp4 = format != 0, per_token = format == 2;
    if (groups <= 0 || chunk <= 0 || chunk % 32 || groups != (rows + chunk - 1) / chunk ||
        rows * cols > INT32_MAX || groups * chunk * cols > INT32_MAX ||
        groups * chunk / 32 > 65535 || outer.element_count() != (per_token ? rows : 1) ||
        rq->dimensions()[0] != rows || rq->dimensions()[1] != cols / (nvfp4 ? 2 : 1) ||
        rs->dimensions()[0] != rows || rs->dimensions()[1] != cols / (nvfp4 ? 16 : 32) ||
        tq->dimensions()[1] != cols || ts->dimensions()[0] != groups ||
        ts->dimensions()[1] != cols || ts->dimensions()[2] != chunk / 32)
        return ffi::Error::InvalidArgument("Incompatible training operand output shapes");
    dim3 grid((cols + 63) / 64, groups * chunk / 32);
    auto launch = [&](auto* data) {
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(data)>>;
        auto kernel = per_token ? pack_operand_both<T,true,true>
                     : nvfp4 ? pack_operand_both<T,true,false> : pack_operand_both<T,false,false>;
        kernel<<<grid, 256, 0, stream>>>(data, rows, cols, chunk,
            static_cast<const float*>(outer.untyped_data()), seed.typed_data(),
            rq->typed_data(), rs->typed_data(), tq->typed_data(), ts->typed_data());
    };
    if (x.element_type() == ffi::DataType::BF16)
        launch(static_cast<const __nv_bfloat16*>(x.untyped_data()));
    else if (x.element_type() == ffi::DataType::F32)
        launch(static_cast<const float*>(x.untyped_data()));
    else
        return ffi::Error::InvalidArgument("Expected BF16 or FP32 training operands");
    cudaError_t error = cudaGetLastError();
    return error == cudaSuccess ? ffi::Error::Success() : ffi::Error::Internal(cudaGetErrorString(error));
}
} // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(ScacchiKataTrainPack, pack, ffi::Ffi::Bind()
    .Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
    .Arg<ffi::BufferR0<ffi::U32>>().Attr<int64_t>("format").Ret<ffi::BufferR2<ffi::U8>>()
    .Ret<ffi::BufferR2<ffi::U8>>().Ret<ffi::BufferR3<ffi::U8>>().Ret<ffi::BufferR3<ffi::U8>>());
