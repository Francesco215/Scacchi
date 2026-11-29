# Single-board binned Thompson search

The opt-in search spends one network batch on several leaves of the same game. With 32 new edges on an RTX 5090, a batch of 16 leaves took 1.20–1.23 ms on two Hex8 positions. The existing INT8 fast search took 6.56–6.92 ms. The wider search also gets fewer opportunities to react to a new belief. Choose the width together with the expansion or latency budget.

For single-game throughput with the BF16 Go9 KataTransformer, see the [Go9 width sweep](go9.md).

## Run it

From the worktree, use a binned Hex checkpoint. The option sets the maximum number of new leaves evaluated per wave.

```bash
uv run python scripts/checkpoint_moves.py /path/to/fast_hex8_binned_seed0 --single-tree-width 8 --seed 7
```

For a single inference call through `make_search_player`, set `BinnedThompsonSearchConfig.single_tree_width` and pass a PGX state with a leading board dimension of one. The default `None` selects the existing batched-board search. The low-level `single_tree_search` returns the ordinary Scacchi `Tree`, including the root summary. Each search starts at the supplied board and uses a fresh tree. The deterministic evaluator must accept the root and leaf batch shapes used by the search and compute each position independently. Numerical differences between network batch shapes are possible.

With a width set, `num_simulations` caps the number of **distinct fresh edges**. Root inference is separate. The search stops at a proof, at the depth-limited frontier, or at the budget. Wide waves that fit into a single root's worth of actions use a smaller evaluation batch rounded to a power of two (128 for Go9). Padding in the chosen batch repeats a legal board and its output is discarded. `search_kernel=xla` uses the JAX full binned backup. `cuda` and `fused` select the CUDA full binned backup in wave mode, and `auto` resolves the available backend. `network_kernel` still selects the evaluator. Tree carry, position caching, and heuristic early stopping belong to the existing fast search.

## Select and repair one wave

1. Freeze the current tree. Each legal, unexpanded edge has capacity one. Each expanded, unresolved edge has the number of fresh edges reachable below it. Proven edges and exhausted subtrees have capacity zero. Send at most the root capacity, the remaining budget, and the requested width, taking the smallest of the three.
2. At each depth, lanes propose moves independently by Thompson sampling on eligible actions. At a shared parent, keep proposals up to each action's capacity. Assign excess requests by rank into the prefix sums of the remaining capacities, using a shuffled sibling order. This fills the available batch even when every lane proposes the same move.
3. Apply the selected moves, run one batched network call, then install each distinct child. A PGX terminal supplies an exact outcome. A child with the same player to move retains its perspective. A player change reverses the belief's atom order and flips a binary outcome.
4. Walk the union of ancestor paths in **descending depth from the root**. Each affected node has one writer at its depth. It reads the final child rows, keeps priors for unexpanded actions, inserts point masses for proven outcomes, then recomputes the existing posterior-best probabilities and the lattice distribution of their weighted sum. The same pass updates descendant counts, frontier capacities, and shortest-known-win or longest-forced-loss distances. Other nodes at that depth run independently.

For example, two new grandchildren under the same child produce one new child belief. The root consumes that belief after both grandchildren have been installed. Adding two deltas computed from the old child belief would generally give a different result because changing one edge changes the policy weights of its siblings.

At most one repair per affected node is needed. The backup's dependency chain has one stage per affected depth. At widths of 64 or more, stable sorts and segmented ranks allocate lanes with scratch proportional to `width × actions`. The repair step packs distinct parent IDs before gathering their belief rows. Smaller widths keep the pairwise rank implementation. A wave can add only one level to the deepest existing path. Width 16 with an initially empty tree and a 32-edge budget therefore reaches depth two at most when both waves fill.

## What the proof covers

Bend 2 represents a post-wave tree as an ordered expression with a pure operator for each node. An unchanged subtree supplies a cache indexed by that subtree's expression. A dirty join evaluates its independent branches in parallel and applies its operator in the original order. Its result is a certified cache that the next wave can reuse. By induction, reading a repaired cache equals serially folding the entire **same post-wave tree**. The proof permits a nonlinear node operator over a full ordered action row. It requires neither associativity nor commutativity. See [the executable repair](bend/Search.bend) and [the two backup laws](bend/LAWS.bend).

A Bend law equates the rank inside a stable group with the number of preceding matching lanes. This covers the two grouping passes under the stable-sort contract. A second law reconstructs the overflow rank from its selected action and offset. Distinct ranks therefore occupy distinct reservations. The companion Lean proof shows conservation of requests and capacity, and proves that every live overflow rank falls inside an available slot. Each fresh edge has a single slot, so routing down a finite tree yields distinct leaves. See [the routing law](bend/routing/LAWS.bend) and [the allocation proof](Allocation.lean).

The wide Go9 XLA backup convolves all action laws by multiplying their Fourier transforms. A further Bend law proves that a sequence of nonnegative lattice shifts can be saturated once after the final sum. The finite transform size is chosen to contain the complete convolution. Floating-point agreement with the original backup is measured separately. [Saturation proof](bend/Saturation.bend) · [Go9 measurements](go9.md)

The formal models cover scheduling with fixed evaluator outputs and a pure local backup. Their connection to the JAX array indices, CUDA kernels, PGX steps and floating-point outputs is checked by executable tests. With width greater than one, selection uses one snapshot for a whole wave. A serial search can consume the first evaluation before choosing the second leaf, so equality of the two search trajectories would be a different claim. Width one follows the sequential choices while the same edges are eligible. A depth cutoff can change eligibility because the wave budget counts fresh edges.

Recheck from the worktree with Bend 2.0.40 and Lean 4.34.0. The `--verdict` commands also invoke Bend's independent BendTT kernel. The compiled two-wave example returned `53` on the NVIDIA GPU. [Bend 2 guide](https://github.com/bendlang/bend/blob/6180be5b21c4af6895395b27ad3cde026909364e/guide/GUIDE.md)

```bash
bend experiments/single_tree/bend/PROOF.bend --verdict
bend experiments/single_tree/bend/routing/PROOF.bend --verdict
bend experiments/single_tree/bend/Saturation.bend --verdict
lean experiments/single_tree/Allocation.lean
bend experiments/single_tree/bend/Example.bend -o /tmp/scacchi-bend-example
/tmp/scacchi-bend-example +RTS --gpu 512MB
uv run pytest -q tests/test_single_tree_search.py
```

## Measured cost and search quality

Each latency is the median of nine synchronized searches after two warmups. Both methods used the same packed AZBinnedNet INT8 weights (Hex8, 128 channels, six blocks, `fast_hex8_binned_seed0/139`), an RTX 5090, and one board per call. Each installed 32 edges on every seed. Timings include root inference, leaf evaluation, search, and root targets. Compilation and model packing are excluded. The native fast baseline has its own quadrature and convolution approximations. The wave path uses the full binned backup. Both started with empty trees, and heuristic early stopping and caching were disabled for the measurement.

| Method | Hex8, ply 8 | Hex8, ply 32 |
| --- | ---: | ---: |
| Existing native fast search | 6.562 ms | 6.919 ms |
| Wave, width 4 | 4.724 ms | 4.617 ms |
| Wave, width 8 | 2.501 ms | 2.574 ms |
| Wave, width 16 | 1.228 ms | 1.200 ms |

On the ply-eight position, a separate run with the repository's GPU graph flags reached median depth four for native serial, three for width eight, and two for width sixteen at 32 expansions. Width one uses a masked scheduler lane on GPU to avoid an XLA command-buffer error. Its neural batch size remains one. Comparing forced graph capture with default XLA settings produced bit-identical trees for five widths (1, 2, 4, 8, 16) and five seeds on that position.

At ply eight, increasing width 16's budget to **128** installed 128 edges on all nine seeds in a median **6.073 ms** (range 5.56–7.15). The deepest path was four or five moves, median four. This fits four times as many edges as serial's 32 into roughly the same median latency on this position. Serial at 128 edges took 26.361 ms and reached median depth five.

Reproduce the latency table once with `--plies 8` and once with `--plies 32`. Set `--simulations 128 --widths 16` for the larger-budget comparison. The benchmark also prints per-seed times, occupied edges, maximum depth and root coverage.

```bash
XLA_FLAGS=--xla_gpu_enable_command_buffer= uv run python scripts/benchmark_single_tree.py \
  --checkpoint /path/to/fast_hex8_binned_seed0 --network int8 --kernel cuda \
  --simulations 32 --widths 4 8 16 --repeats 9 --plies 8
```

For an independent move-quality check, a CPU minimax solver enumerated legal continuations on Hex3, with the swap rule disabled as in Scacchi. The fixed sample contained 24 three-ply positions with both winning and losing legal moves, and eight forced losses. All methods used the same `binned_3/29` checkpoint, the XLA full binned backup, a 16-edge budget, and paired seeds. Every root and edge certificate reported by search agreed with minimax.

| Method | Winning move on contested positions | Certified roots across all 32 positions | Certified root edges |
| --- | ---: | ---: | ---: |
| Serial | 23/24 | 8 | 25 |
| Width 4 | 22/24 | 2 | 12 |
| Width 8 | 21/24 | 0 | 15 |

This sample measures the depth tradeoff on small tactical positions. Playing strength on Hex8 at equal wall time remains open.

```bash
JAX_PLATFORMS=cpu PYTHONPATH=. uv run python experiments/single_tree/hex3_minimax.py /path/to/binned_3
```
