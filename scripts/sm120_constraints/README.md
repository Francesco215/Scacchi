# RTX 5090 constraint measurements for INT8 training of the Go9 KataTransformer

Standalone microbenchmarks behind the constraint analysis. Build each with

```bash
nvcc -O3 -std=c++17 -gencode=arch=compute_120a,code=sm_120a <file>.cu -o <name>
```

(`gate_up_shape.cu` also needs `-I scacchi/native_binned`.)

| File | What it measures |
| --- | --- |
| `tensor_peak.cu` | Sustained INT8 and BF16 tensor-core rate against warps per SM. Sample `nvidia-smi` alongside to see the 600 W power cap. |
| `sm_limits.cu` | Tensor rate against ordinary instructions issued per multiply, the shared-memory GEMM inner loop, kernel launch overhead, L2 and GDDR7 bandwidth. |
| `issue_overlap_float.cu`, `issue_overlap_int.cu` | Whether ordinary instructions in other warps of the same SM partition hide behind tensor work. |
| `gate_up_shape.cu` | The repo's INT8 GEMM at the gate/up shape (192 to 1,024), BF16 output against fused SwiGLU with int8 output, 128 to 2,048 boards. |
| `transposed_operand_test.cu` | Exactness of the weight-gradient product formed from row-major int8 tiles with `ldmatrix.trans` and a byte permute. |
| `xla_step_breakdown.py` | In-graph split of the BF16 update into trunk, stem/heads/loss and optimizer (run from the repo root with `PYTHONPATH=.`). |
| `attention_fusion_probe.cu` | What one fused kernel per direction for the whole attention sublayer could cost: the attention core split into preparation and head loop, the head loop at 6, 12 and 18 warps per SM, and the memory movements of a fused kernel with no arithmetic (needs `-I scacchi/native_binned`; `KATA_COLD=1` empties the L2 cache before every launch). |
| `ncu_kernel.py` | One Nsight Compute row for a kernel of any driver here or of `scripts/bench_kata_fused.cu`: instructions, tensor share, issue slots used, stall reasons, DRAM and L2 bytes. |
| `megakernel_eval.py` | The Go9 inference megakernel alone on full batches: time per call and per board; with `ncu_kernel.py`, its instructions, issue rate and L2 traffic. |
| `selfplay_glue.py` | One self-play phase with the real network and with the network replaced by constants: what the search, the environment and the backups cost without any network evaluation. |
| `selfplay_trace.py` | From an Nsight Systems trace of one self-play phase: kernel time by name, GPU idle time, and the search step between two network calls (network, backup kernel, glue). |

`scripts/bench_go9_training.py --capture-selfplay` brackets one self-play phase with the CUDA profiler API, for
`nsys profile --trace=cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi`.

The inference kernel has its own drivers and checks outside this folder: `scripts/bench_kata_infer.cu`
(standalone timing, the target for `ncu_kernel.py`), `scripts/check_kata_inference.py` (accuracy against the
BF16 model and whole-evaluator time, next to the older megakernel), and `scripts/stress_kata_infer.cu` with
`scripts/dump_kata_net.py` (the same inputs many times with shared memory scribbled in between: any difference
between runs is a race or a read of memory the kernel did not write; run it on boards smaller than 9x9 too).
`scripts/bench_go9_training.py --edges {kernel,heads,xla}` chooses which of the stem and heads run inside the
kernel (both, the heads only, neither), to measure what fusing each changes in real self-play.
