# Single-tree throughput on 9×9 Go

The unit of work is one newly installed tree edge with a neural evaluation. Different move sequences can reach the same board. Padding and the initial root evaluation contribute to elapsed time and are excluded from the expansion count.

## Original search

These are medians for one eight-ply position, 8,192 fresh expansions per search, on an RTX 5090. Each width gets two warmups and three timed searches. The network column times the same evaluator in isolation on materialized observations. The search column includes root and leaf inference, PGX steps, tree traversal, binned belief propagation and the public root-target calculation. Both columns use the same BF16 XLA neural trunk. The value and action heads return FP32 probabilities, and search propagates beliefs in FP32. [Raw measurements](go9_benchmarks.jsonl)

| Maximum wave width | Network evaluations/s | Fresh expansions/s | Search time |
| ---: | ---: | ---: | ---: |
| 16 | 42k | 6.8k | 1,214 ms |
| 64 | 109k | 22.3k | 367 ms |
| 128 | 149k | 40.9k | 200 ms |
| 256 | 178k | 67.3k | 122 ms |
| 512 | 200k | 99.0k | 82.7 ms |
| 1,024 | 207k | 123.7k | 66.2 ms |
| 2,048 | 210k | 132.2k | 62.0 ms |

At width 2,048 the first wave can install only 74 edges, one per legal root move. Three full waves follow, then a final wave of 1,974 edges. The original search pays for 10,240 neural rows to install 8,192 leaves. That is 80% fill. The isolated evaluator takes about 9.77 ms per batch of 2,048. Even with free tree operations, those five full neural calls would take about 49 ms at this rate.

## Wide routing and compact repair

Commit `fe315c3` gives each lane a stable rank within its parent/action group, packs the affected parents at each depth, and runs a 128-row neural batch on the sparse first wave. At width 2,048 the same search installs 8,192 edges using 8,320 leaf evaluations. Median latency falls to 59.65 ms (137.3k expansions/s). Width 4,096 takes 56.05 ms (146.2k/s) and the deepest path in the first timed search is three moves. Width 4,096 takes three selection-and-repair rounds at this budget. Width 2,048 takes five and reaches depth five on the first seed.

## Sustained search

The following sweep adds a Fourier-domain implementation of the binned backup and raises the budget to 65,536 fresh edges. At each affected depth, distinct parents run in parallel. Within each parent, 82 action laws are transformed and multiplied in parallel, replacing the 81 successive lattice convolutions. The 129-cell lattice, uniform tie-breaking quadrature and projection onto the original nine bins are preserved. A 256-point transform holds the entire sum, including the possible upward rounding of each action's contribution.

| Maximum width | Fresh expansions/s | Physical leaf evaluations | Neural fill | Median search time |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 162.9k | 65,664 | 99.8% | 402.4 ms |
| 4,096 | 175.4k | 65,664 | 99.8% | 373.6 ms |
| 8,192 | 163.5k | 73,856 | 88.7% | 400.9 ms |
| 16,384 | 152.6k | 82,048 | 79.9% | 429.5 ms |

All three timed seeds reached depth five at every width on the eight-ply position. The second wave has 5,401 reachable edges after the root's 74 legal moves. The widths above 4,096 pay for empty lanes again at the end of the search. The isolated full local backup fell from 0.530 to 0.086 ms for one parent and from 0.520 to 0.114 ms for 256 parents. The largest measured GPU difference from the original backup was about 0.0000012 in an atom's probability. [Implementation](../../scacchi/single_tree_binned.py) · [Saturation proof](bend/Saturation.bend)

## Reproduction

Use the numbered step directory of the trained `go9_katatf_d4x4_lr02_resume_seed0/1099` checkpoint. The flat KataTransformer has four blocks, 192 channels, six heads, a 512-wide feed-forward layer and nine belief bins. Inference uses the Flax evaluator with the checkpoint's 512-board internal chunk size. The benchmark supplies model weights and positions as dynamic inputs, retains the full action and value outputs, and synchronizes the GPU for each timed call. Search also returns the device arrays used to verify the number of expansions and wave occupancy. Compilation, checkpoint loading, board generation and host-side decoding are outside the timer. [Benchmark](../../scripts/benchmark_go9_tree.py)

```bash
XLA_FLAGS=--xla_gpu_enable_command_buffer= XLA_PYTHON_CLIENT_PREALLOCATE=false \
  XLA_CLIENT_MEM_FRACTION=0.20 uv run python scripts/benchmark_go9_tree.py \
  --checkpoint /path/to/go9_katatf_d4x4_lr02_resume_seed0/1099 \
  --budget 8192 --plies 8 --state-seed 7 --repeats 3 \
  --widths 16 64 128 256 512 1024 2048 --output /tmp/go9-tree.jsonl
```

To reproduce the original implementation, point `SCACCHI_BENCH_SOURCE` at a checkout of `a8fde2c` and invoke the benchmark above from this worktree. Width is a cap per wave. Each search starts with a fresh tree and a depth limit of 32. Occupancy is reconstructed outside the timed call from the installed tree, the proof state and the budget.
