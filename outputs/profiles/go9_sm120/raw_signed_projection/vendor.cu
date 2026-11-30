#include <array>
#include <vector>
#include <map>
#include <cstdio>
#include <mutex>
#include <algorithm>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include "xla/ffi/api/ffi.h"

namespace ffi=xla::ffi;
namespace {
struct Plan {
    cublasLtHandle_t h{};
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t a{},b{},c{};
    std::vector<cublasLtMatmulHeuristicResult_t> algorithms;
    int best=-1;
};
std::map<std::array<int64_t,5>,Plan> cache;
std::mutex mutex;
constexpr size_t available=32ull*1024*1024;

ffi::Error run(cudaStream_t stream, ffi::BufferR3<ffi::S8> lhs, ffi::BufferR3<ffi::S8> rhs,
        int64_t dw, ffi::Result<ffi::BufferR3<ffi::S32>> out, ffi::Result<ffi::BufferR1<ffi::U8>> work) {
    int groups=out->dimensions()[0], m=out->dimensions()[1], n=out->dimensions()[2], k=lhs.dimensions()[dw?1:2];
    auto key=std::array<int64_t,5>{groups,m,n,k,dw};
    std::lock_guard<std::mutex> guard(mutex);
    auto &p=cache[key];
    if (!p.h) {
        cublasLtCreate(&p.h);
        cublasLtMatmulDescCreate(&p.op,CUBLAS_COMPUTE_32I,CUDA_R_32I);
        auto ta=dw?CUBLAS_OP_N:CUBLAS_OP_T, tb=dw?CUBLAS_OP_T:CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(p.op,CUBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof(ta));
        cublasLtMatmulDescSetAttribute(p.op,CUBLASLT_MATMUL_DESC_TRANSB,&tb,sizeof(tb));
        cublasLtMatrixLayoutCreate(&p.a,CUDA_R_8I,dw?n:k,dw?k:n,dw?n:k);
        cublasLtMatrixLayoutCreate(&p.b,CUDA_R_8I,dw?m:k,dw?k:m,dw?m:k);
        cublasLtMatrixLayoutCreate(&p.c,CUDA_R_32I,n,m,n);
        if (groups>1) {
            for (auto l:{p.a,p.b,p.c}) cublasLtMatrixLayoutSetAttribute(l,CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,&groups,sizeof(groups));
            int64_t sa=(int64_t)n*k,sb=(int64_t)m*k,sc=(int64_t)n*m;
            cublasLtMatrixLayoutSetAttribute(p.a,CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,&sa,sizeof(sa));
            cublasLtMatrixLayoutSetAttribute(p.b,CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,&sb,sizeof(sb));
            cublasLtMatrixLayoutSetAttribute(p.c,CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,&sc,sizeof(sc));
        }
        cublasLtMatmulPreference_t pref{};
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&available,sizeof(available));
        std::array<cublasLtMatmulHeuristicResult_t,12> heuristics{};
        int count=0;
        cublasLtMatmulAlgoGetHeuristic(p.h,p.op,p.a,p.b,p.c,p.c,pref,heuristics.size(),heuristics.data(),&count);
        cublasLtMatmulPreferenceDestroy(pref);
        p.algorithms.assign(heuristics.begin(),heuristics.begin()+count);
    }
    int alpha=1,beta=0;
    auto invoke=[&](int index){
        return cublasLtMatmul(p.h,p.op,&alpha,rhs.typed_data(),p.a,lhs.typed_data(),p.b,&beta,
            out->typed_data(),p.c,out->typed_data(),p.c,&p.algorithms[index].algo,work->typed_data(),available,stream);
    };
    if (p.best<0) {
        cudaEvent_t start,end;cudaEventCreate(&start);cudaEventCreate(&end);
        float best_ms=1e10f;
        for (int i=0; i<p.algorithms.size();i++) {
            if (p.algorithms[i].state!=CUBLAS_STATUS_SUCCESS || invoke(i)!=CUBLAS_STATUS_SUCCESS) continue;
            cudaEventRecord(start,stream);
            for (int rep=0;rep<4;rep++) invoke(i);
            cudaEventRecord(end,stream);cudaEventSynchronize(end);
            float elapsed;cudaEventElapsedTime(&elapsed,start,end);
            if (elapsed<best_ms) {p.best=i;best_ms=elapsed;}
        }
        cudaEventDestroy(start);cudaEventDestroy(end);
        if (p.best<0) return ffi::Error::Internal("cuBLASLt: no working signed INT8 algorithm for given layouts");
        int id,tile;
        cublasLtMatmulAlgoConfigGetAttribute(&p.algorithms[p.best].algo,CUBLASLT_ALGO_CONFIG_ID,&id,sizeof(id),nullptr);
        cublasLtMatmulAlgoConfigGetAttribute(&p.algorithms[p.best].algo,CUBLASLT_ALGO_CONFIG_TILE_ID,&tile,sizeof(tile),nullptr);
        fprintf(stderr,"cuBLASLt signed INT8 batch=%d m=%d n=%d k=%d dw=%ld algorithms=%zu algo=%d tile=%d workspace=%zu tuned_us=%.1f\n",groups,m,n,k,dw,p.algorithms.size(),id,tile,p.algorithms[p.best].workspaceSize,best_ms*250);
    }
    return invoke(p.best)==CUBLAS_STATUS_SUCCESS ? ffi::Error::Success() : ffi::Error::Internal("cuBLASLt failed");
}
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(ScratchVendorInt8,run,ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
    .Arg<ffi::BufferR3<ffi::S8>>().Arg<ffi::BufferR3<ffi::S8>>().Attr<int64_t>("dw")
    .Ret<ffi::BufferR3<ffi::S32>>().Ret<ffi::BufferR1<ffi::U8>>());
