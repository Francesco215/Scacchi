// Dynamic signed INT8 packing and row-scaled integer MMA for training.
#include <cfloat>
#include <climits>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "inkling_mma.cuh"
#include "sm120_mxfp.cuh"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
namespace {
constexpr int WARPS = 8;
constexpr unsigned MASK = 0xffffffffu;

__device__ float quant_scale(float peak) {
    return peak == 0.f ? 1.f : fmaxf(peak / 127.f, FLT_MIN);
}

template<bool STOCHASTIC>
__device__ int8_t signed_quant(float value, float inv, int index, uint32_t seed) {
    float scaled = fminf(127.f, fmaxf(-127.f, value * inv));
    if constexpr (STOCHASTIC) {
        float base = floorf(scaled);
        uint32_t random = scacchi_sm120::hash_rng(index, 0, seed);
        return static_cast<int8_t>(base + static_cast<float>((random >> 8) < (scaled - base) * 16777216.f));
    }
    return static_cast<int8_t>(__float2int_rn(scaled));
}

// One warp per row. For dX, pre-multiply each cotangent column by its
// forward weight scale before choosing the row scale.
template<class T, bool WEIGHTED>
__global__ void pack_int8_rows(const T* input, const float* weight_scale, const uint32_t* seed,
                               int rows, int cols, int8_t* out, float* scales) {
    int lane = threadIdx.x % 32, row = blockIdx.x * WARPS + threadIdx.x / 32;
    if (row >= rows) return;
    auto read = [&](int col) {
        float value = static_cast<float>(input[row * cols + col]);
        if constexpr (WEIGHTED) value *= weight_scale[col];
        return value;
    };
    float peak = 0;
    for (int col = lane; col < cols; col += 32) peak = fmaxf(peak, fabsf(read(col)));
    peak = __uint_as_float(__reduce_max_sync(MASK, __float_as_uint(peak)));
    float scale = quant_scale(peak);
    float inv = __frcp_rn(scale);
    if (!lane) scales[row] = !WEIGHTED && peak == 0.f ? 0.f : scale;
    for (int col = lane; col < cols; col += 32) {
        int index = row * cols + col;
        out[index] = signed_quant<WEIGHTED>(read(col), inv, index, WEIGHTED ? *seed : 0);
    }
}

// Per-output dW scales over bounded token chunks. Folding the forward token
// scale into dY lets dW consume the exact saved INT8 activation bytes.
template<class T>
__global__ void pack_int8_dw(const T* grad, const float* token_scale, const uint32_t* seed,
                             int rows, int cols, int chunk, int8_t* out, float* scales) {
    __shared__ float maxima[WARPS][32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int col = blockIdx.x * 32 + lane, start = blockIdx.y * chunk;
    auto read = [&](int i) {
        return start + i < rows ? static_cast<float>(grad[(start + i) * cols + col]) * token_scale[start + i] : 0.f;
    };
    float peak = 0;
    for (int i = warp; i < chunk; i += WARPS) peak = fmaxf(peak, fabsf(read(i)));
    maxima[warp][lane] = peak;
    __syncthreads();
    if (!warp) {
        #pragma unroll
        for (int w = 1; w < WARPS; ++w) peak = fmaxf(peak, maxima[w][lane]);
        scales[blockIdx.y * cols + col] = maxima[0][lane] = quant_scale(peak);
    }
    __syncthreads();
    float inv = __frcp_rn(maxima[0][lane]);
    for (int i = warp; i < chunk; i += WARPS) {
        int index = (start + i) * cols + col;
        out[index] = signed_quant<true>(read(i), inv, index, *seed);
    }
}

ffi::Error launch_status() {
    cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? ffi::Error::Success() : ffi::Error::Internal(cudaGetErrorString(e));
}

ffi::Error pack(cudaStream_t stream, ffi::AnyBuffer input, ffi::BufferR1<ffi::F32> scale,
                ffi::BufferR0<ffi::U32> seed, int64_t direction,
                ffi::Result<ffi::BufferR2<ffi::S8>> out, ffi::Result<ffi::BufferR1<ffi::F32>> out_scale) {
    auto shape = input.dimensions();
    if (shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0 || shape[1] % 32 ||
        input.element_count() > INT_MAX || direction < 0 || direction > 2)
        return ffi::Error::InvalidArgument("Invalid signed INT8 operand layout");
    int rows = shape[0], cols = shape[1];
    int64_t groups = direction == 2 ? out_scale->element_count() / cols : 1;
    int64_t chunk = groups > 0 ? out->dimensions()[0] / groups : 0;
    if (out->dimensions()[1] != cols || out->element_count() > INT_MAX ||
        scale.element_count() != (direction == 2 ? rows : direction == 1 ? cols : 1) ||
        (direction == 2 ? (groups <= 0 || groups > 65535 || chunk <= 0 || chunk > 1024 ||
                            chunk % 32 || groups != (rows + chunk - 1) / chunk ||
                            out->dimensions()[0] != groups * chunk || out_scale->element_count() != groups * cols)
                         : (out->dimensions()[0] != rows || out_scale->element_count() != rows)))
        return ffi::Error::InvalidArgument("Mismatched signed INT8 scales or output");
    auto launch = [&](auto* data) {
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(data)>>;
        if (direction == 2) {
            pack_int8_dw<<<dim3(cols / 32, groups), 32 * WARPS, 0, stream>>>(
                data, scale.typed_data(), seed.typed_data(), rows, cols, chunk, out->typed_data(), out_scale->typed_data());
        } else {
            auto kernel = direction == 1 ? pack_int8_rows<T,true> : pack_int8_rows<T,false>;
            kernel<<<(rows + WARPS - 1) / WARPS, 32 * WARPS, 0, stream>>>(
                data, scale.typed_data(), seed.typed_data(), rows, cols, out->typed_data(), out_scale->typed_data());
        }
    };
    if (input.element_type() == ffi::DataType::BF16) launch(static_cast<const __nv_bfloat16*>(input.untyped_data()));
    else if (input.element_type() == ffi::DataType::F32) launch(static_cast<const float*>(input.untyped_data()));
    else return ffi::Error::InvalidArgument("Expected BF16 or FP32 signed INT8 pack input");
    return launch_status();
}

// Reuse the inference MMA core, including its fused row × column dequantization
// and BF16 output. Its 64-wide tile requires both widths to be aligned to 64.
ffi::Error gemm(cudaStream_t stream, ffi::BufferR2<ffi::S8> a, ffi::BufferR2<ffi::S8> b,
                ffi::BufferR1<ffi::F32> a_scale, ffi::BufferR1<ffi::F32> b_scale,
                ffi::Result<ffi::BufferR2<ffi::BF16>> out) {
    using namespace scacchi_inkling;
    int64_t m = a.dimensions()[0], k = a.dimensions()[1], n = b.dimensions()[0];
    if (m <= 0 || n <= 0 || k <= 0 || k > INT_MAX / (127*127) || k % 64 || n % 64 ||
        b.dimensions()[1] != k || m != a_scale.element_count() || n != b_scale.element_count() ||
        m != out->dimensions()[0] || n != out->dimensions()[1] || out->element_count() > INT_MAX)
        return ffi::Error::InvalidArgument("Invalid signed INT8 training GEMM layout");
    int grid = ((m + GEMM_BM - 1) / GEMM_BM) * (n / 64);
    inkling_gemm_kernel<true, false, 64><<<grid, GEMM_THREADS, gemm_smem_bytes<false, 64>(), stream>>>(
        a.typed_data(), a_scale.typed_data(), b.typed_data(), b_scale.typed_data(), out->typed_data(),
        nullptr, m, 1, k, n, n, 0, nullptr);
    return launch_status();
}
} // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(ScacchiKataTrainInt8Pack, pack, ffi::Ffi::Bind()
    .Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<ffi::AnyBuffer>().Arg<ffi::BufferR1<ffi::F32>>()
    .Arg<ffi::BufferR0<ffi::U32>>().Attr<int64_t>("direction")
    .Ret<ffi::BufferR2<ffi::S8>>().Ret<ffi::BufferR1<ffi::F32>>(), {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(ScacchiKataTrainInt8Gemm, gemm, ffi::Ffi::Bind()
    .Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<ffi::BufferR2<ffi::S8>>().Arg<ffi::BufferR2<ffi::S8>>()
    .Arg<ffi::BufferR1<ffi::F32>>().Arg<ffi::BufferR1<ffi::F32>>().Ret<ffi::BufferR2<ffi::BF16>>(), {ffi::Traits::kCmdBufferCompatible});

namespace {
// First pass over dY: obtain the forward-token-weighted dW peak for every
// column in a token chunk. These scales are tiny compared to the cotangent.
template<class T>
__global__ void dw_scales(const T* grad, const float* xs, int rows, int cols, int chunk, float* scales) {
    __shared__ float maxima[WARPS][32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, col = blockIdx.x * 32 + lane;
    int start = blockIdx.y * chunk;
    float peak = 0;
    for (int i = warp; i < min(chunk, rows - start); i += WARPS)
        peak = fmaxf(peak, fabsf(static_cast<float>(grad[(start+i)*cols + col]) * xs[start+i]));
    maxima[warp][lane] = peak;
    __syncthreads();
    if (!warp) {
        #pragma unroll
        for (int w = 1; w < WARPS; ++w) peak = fmaxf(peak, maxima[w][lane]);
        scales[blockIdx.y * cols + col] = quant_scale(peak);
    }
}

// One warp per token at the small widths and four at width 1024.
// Keeping dY in registers across the row reduction avoids a third input pass.
template<class T, int COLS, int WARPS_PER_ROW>
__global__ void dual_rows(const T* grad, const float* xs, const float* ws, const float* col_scales,
                          const uint32_t* seeds, int rows, int chunk,
                          int8_t* dx, int8_t* dw, float* row_scales) {
    constexpr int THREADS_PER_ROW = 32 * WARPS_PER_ROW;
    constexpr int ROWS_PER_BLOCK = WARPS / WARPS_PER_ROW;
    constexpr int PAIRS = COLS / (2 * THREADS_PER_ROW);
    static_assert(COLS % (2 * THREADS_PER_ROW) == 0);
    __shared__ float warp_peaks[ROWS_PER_BLOCK][WARPS_PER_ROW];
    int tid = threadIdx.x, lane = tid % 32, local_row = tid / THREADS_PER_ROW;
    int row = blockIdx.x * ROWS_PER_BLOCK + local_row, offset = row * COLS;
    int first_col = (tid % THREADS_PER_ROW) * 2;
    float2 vals[PAIRS], weighted[PAIRS];
    float peak = 0;
    if constexpr (WARPS_PER_ROW == 1) {
        if (row >= rows) {
            for (int col = lane; col < COLS; col += 32) dw[offset + col] = 0;
            return;
        }
    }
    #pragma unroll
    for (int p = 0; p < PAIRS; ++p) {
        int col = p * 2 * THREADS_PER_ROW + first_col;
        float2 value = make_float2(0, 0);
        if (WARPS_PER_ROW == 1 || row < rows) {
            if constexpr (std::is_same_v<T,__nv_bfloat16>)
                value = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(grad + offset + col));
            else value = *reinterpret_cast<const float2*>(grad + offset + col);
        }
        vals[p] = value;
        float2 w = *reinterpret_cast<const float2*>(ws + col);
        weighted[p] = make_float2(value.x * w.x, value.y * w.y);
        peak = fmaxf(peak, fmaxf(fabsf(weighted[p].x), fabsf(weighted[p].y)));
    }
    peak = __uint_as_float(__reduce_max_sync(MASK, __float_as_uint(peak)));
    if constexpr (WARPS_PER_ROW > 1) {
        if (!lane) warp_peaks[local_row][tid / 32 % WARPS_PER_ROW] = peak;
        __syncthreads();
        #pragma unroll
        for (int w = 0; w < WARPS_PER_ROW; ++w) peak = fmaxf(peak, warp_peaks[local_row][w]);
    }
    float scale = quant_scale(peak);
    if (row < rows && first_col == 0) row_scales[row] = scale;
    float token_scale = row < rows ? xs[row] : 0, inv = __frcp_rn(scale);
    #pragma unroll
    for (int p = 0; p < PAIRS; ++p) {
        int col = p * 2 * THREADS_PER_ROW + first_col, index = offset + col;
        float2 cs = *reinterpret_cast<const float2*>(col_scales + (row / chunk) * COLS + col);
        if (WARPS_PER_ROW == 1 || row < rows) {
            char2 r = make_char2(signed_quant<true>(weighted[p].x, inv, index, seeds[0]),
                                 signed_quant<true>(weighted[p].y, inv, index + 1, seeds[0]));
            *reinterpret_cast<char2*>(dx + index) = r;
        }
        char2 c = make_char2(signed_quant<true>(vals[p].x * token_scale, __frcp_rn(cs.x), index, seeds[1]),
                             signed_quant<true>(vals[p].y * token_scale, __frcp_rn(cs.y), index + 1, seeds[1]));
        *reinterpret_cast<char2*>(dw + index) = c;
    }
}

ffi::Error dual(cudaStream_t stream, ffi::AnyBuffer input, ffi::BufferR1<ffi::F32> xs, ffi::BufferR1<ffi::F32> ws,
                ffi::BufferR1<ffi::U32> seeds, ffi::Result<ffi::BufferR2<ffi::S8>> dx,
                ffi::Result<ffi::BufferR1<ffi::F32>> rs, ffi::Result<ffi::BufferR2<ffi::S8>> dw,
                ffi::Result<ffi::BufferR1<ffi::F32>> cs) {
    auto shape = input.dimensions();
    if (shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0 || input.element_count() > INT_MAX)
        return ffi::Error::InvalidArgument("Invalid dual signed INT8 gradient shape");
    int rows = shape[0], cols = shape[1];
    int64_t groups = cs->element_count() / cols, chunk = groups ? dw->dimensions()[0] / groups : 0;
    if (groups <= 0 || groups > 65535 || chunk <= 0 || chunk % 32 || chunk > 1024 ||
        groups != (rows + chunk - 1) / chunk || dw->dimensions()[0] != groups*chunk ||
        dw->dimensions()[1] != cols || dw->element_count() > INT_MAX || cs->element_count() != groups * cols ||
        xs.element_count() != rows || ws.element_count() != cols || seeds.element_count() != 2 ||
        dx->dimensions()[0] != rows || dx->dimensions()[1] != cols || rs->element_count() != rows)
        return ffi::Error::InvalidArgument("Mismatched dual signed INT8 gradient buffers");
    auto launch = [&](auto* data) {
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(data)>>;
        auto kernel = cols == 192 ? dual_rows<T,192,1> : cols == 576 ? dual_rows<T,576,1>
                    : cols == 1024 ? dual_rows<T,1024,4> : nullptr;
        if (!kernel) return ffi::Error::InvalidArgument("Unsupported dual signed INT8 gradient width");
        dw_scales<<<dim3(cols / 32, groups),32*WARPS,0,stream>>>(data, xs.typed_data(), rows, cols, chunk, cs->typed_data());
        int rows_per_block = cols == 1024 ? WARPS / 4 : WARPS;
        kernel<<<groups * chunk / rows_per_block,32*WARPS,0,stream>>>(data,xs.typed_data(),ws.typed_data(),cs->typed_data(),
            seeds.typed_data(),rows,chunk,dx->typed_data(),dw->typed_data(),rs->typed_data());
        return launch_status();
    };
    if (input.element_type() == ffi::DataType::BF16) return launch(static_cast<const __nv_bfloat16*>(input.untyped_data()));
    if (input.element_type() == ffi::DataType::F32) return launch(static_cast<const float*>(input.untyped_data()));
    return ffi::Error::InvalidArgument("Expected BF16 or FP32 cotangent");
}
} // namespace
XLA_FFI_DEFINE_HANDLER_SYMBOL(ScacchiKataTrainInt8Dual, dual, ffi::Ffi::Bind()
    .Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<ffi::AnyBuffer>().Arg<ffi::BufferR1<ffi::F32>>()
    .Arg<ffi::BufferR1<ffi::F32>>().Arg<ffi::BufferR1<ffi::U32>>().Ret<ffi::BufferR2<ffi::S8>>()
    .Ret<ffi::BufferR1<ffi::F32>>().Ret<ffi::BufferR2<ffi::S8>>().Ret<ffi::BufferR1<ffi::F32>>(), {ffi::Traits::kCmdBufferCompatible});
