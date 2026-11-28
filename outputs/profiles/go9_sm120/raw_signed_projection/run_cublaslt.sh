#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
py=${PYTHON:-python}
nvcc=$("$py" -c 'from scacchi.native_binned._library import find_nvcc; print(find_nvcc())')
cuda_include=$("$py" -c 'from scacchi.native_binned._library import find_nvcc,cuda_include; print(cuda_include(find_nvcc()))')
ffi_include=$("$py" -c 'import jax; print(jax.ffi.include_dir())')
cuda_root=$(dirname "$cuda_include")
cuda_lib="$cuda_root/lib"
if [[ ! -e "$cuda_lib/libcublasLt.so.13" ]]; then cuda_lib="$cuda_root/lib64"; fi
test -e "$cuda_lib/libcublasLt.so.13"
export LD_LIBRARY_PATH="$cuda_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SIGNED_GEMM_BUILD_DIR=$(mktemp -d)
trap 'rm -f "$SIGNED_GEMM_BUILD_DIR/vendor.so" "$SIGNED_GEMM_BUILD_DIR/vendor0.so"; rmdir "$SIGNED_GEMM_BUILD_DIR"' EXIT
for name in vendor vendor0; do
    "$nvcc" -std=c++17 -O3 -gencode=arch=compute_120a,code=sm_120a --shared -Xcompiler -fPIC \
        -I"$ffi_include" -I"$cuda_include" "$here/$name.cu" -L"$cuda_lib" -l:libcublasLt.so.13 \
        -o "$SIGNED_GEMM_BUILD_DIR/$name.so"
done
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# The first benchmark tunes candidate heuristics with CUDA events on the first call.
XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_enable_command_buffer=" "$py" "$here/vendor_bench.py"
"$py" "$here/vendor0_bench.py"
