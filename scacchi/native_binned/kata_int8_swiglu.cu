// Row-quantized SwiGLU input for the signed INT8 down projection.
#include <cfloat>
#include <climits>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
namespace {
constexpr int WIDTH = 512;
constexpr int WARPS = 8;

__device__ float round_bf16(float value) {
    return __bfloat162float(__float2bfloat16_rn(value));
}

// Each warp owns a full token so all 512 hidden channels share one scale.
// Keep the BF16 roundings in JAX's sigmoid, SiLU, and product. Delaying even
// the sigmoid rounding changes the integer scale or packed bytes.
__global__ void swiglu_pack(const __nv_bfloat16* gu, int rows, int8_t* output, float* scales) {
    int lane = threadIdx.x % 32;
    int row = blockIdx.x * WARPS + threadIdx.x / 32;
    if (row >= rows) return;
    const __nv_bfloat16* gate = gu + static_cast<size_t>(row) * WIDTH * 2;
    float values[WIDTH / 32], peak = 0.f;
    #pragma unroll
    for (int i = 0; i < WIDTH / 32; ++i) {
        int col = i * 32 + lane;
        float g = __bfloat162float(gate[col]);
        float u = __bfloat162float(gate[WIDTH + col]);
        float denominator = round_bf16(1.f + round_bf16(expf(-g)));
        float sigmoid = round_bf16(__frcp_rn(denominator));
        values[i] = round_bf16(round_bf16(g * sigmoid) * u);
        peak = fmaxf(peak, fabsf(values[i]));
    }
    peak = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(peak)));
    float scale = peak == 0.f ? 1.f : fmaxf(peak / 127.f, FLT_MIN);
    float inverse = __frcp_rn(scale);
    // A zero input row contributes nothing to dW. Preserve that fact when the
    // backward pack folds this forward scale into the cotangent.
    if (lane == 0) scales[row] = peak == 0.f ? 0.f : scale;
    #pragma unroll
    for (int i = 0; i < WIDTH / 32; ++i) {
        float x = fminf(127.f, fmaxf(-127.f, values[i] * inverse));
        output[row * WIDTH + i * 32 + lane] = static_cast<int8_t>(__float2int_rn(x));
    }
}

ffi::Error pack(cudaStream_t stream, ffi::BufferR2<ffi::BF16> gu,
                ffi::Result<ffi::BufferR2<ffi::S8>> q, ffi::Result<ffi::BufferR1<ffi::F32>> scales) {
    auto shape = gu.dimensions();
    if (shape[0] <= 0 || shape[1] != 2 * WIDTH || shape[0] > INT_MAX / (2 * WIDTH) ||
        q->dimensions()[0] != shape[0] || q->dimensions()[1] != WIDTH || scales->element_count() != shape[0])
        return ffi::Error::InvalidArgument("SwiGLU pack expects BF16 gate/up [rows,1024]");
    swiglu_pack<<<(shape[0] + WARPS - 1) / WARPS, 32 * WARPS, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(gu.untyped_data()), shape[0], q->typed_data(), scales->typed_data());
    cudaError_t error = cudaGetLastError();
    return error == cudaSuccess ? ffi::Error::Success() : ffi::Error::Internal(cudaGetErrorString(error));
}
} // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(ScacchiKataTrainInt8SwiGLU, pack, ffi::Ffi::Bind()
    .Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<ffi::BufferR2<ffi::BF16>>()
    .Ret<ffi::BufferR2<ffi::S8>>().Ret<ffi::BufferR1<ffi::F32>>(),
    {ffi::Traits::kCmdBufferCompatible});
