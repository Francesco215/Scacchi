# Shared-node backups and edge visits

This is an adaptation of [KataGo’s Monte-Carlo graph search](https://github.com/lightvector/KataGo/blob/master/docs/GraphSearch.md) to Scacchi’s binned Thompson selector. KataGo’s PUCT example uses local visits to weight utilities. Here the local policy comes from the probability each move is best, and the binned backup computes its weighted sum of action distributions. Per-edge visits supply training evidence.

A move that reaches an existing canonical node creates one parent/action link. The node supplies its stored belief and categorical certificate to each incoming edge, with that edge’s player-perspective conversion. A visit belongs to the ordered pair of parent and action. Linking a second parent therefore gives the new edge its first visit while preserving the first parent’s count.

`GraphRepair.lean` specifies the commit and backup of one wave in Lean 4.34.0. Run the checker from the worktree with `lean experiments/single_tree/GraphRepair.lean`. The file uses Lean’s standard library and includes an executable diamond example.

| Checked theorem | Guarantee |
| --- | --- |
| `repair_eq_unfolded` | At every canonical node, the cached result after repair equals a fresh recursive calculation down every ordered action occurrence in the post-wave graph. |
| `repair_marks_exact_closure` | The updated cells are precisely all direct edits plus their ancestors through every incoming reference. |
| `publish_valid` | Publishing the values and ordered action rows establishes the cache invariant required by the next wave. |
| `traffic_eq_occurrences` | The increment at any parent/action equals its number of occurrences on fully accepted paths, including their prefixes. |
| `independent_incoming`, `dropped_preserves_traffic` | A selected edge increments independently of all other incoming edges to its destination. A rejected lane leaves every edge counter alone. |
| `one_link_per_accepted`, `alias_links_count_separately` | Each accepted path installs one fresh edge. Two distinct fresh edges leading to the same canonical child spend two units of the link budget. |

**Why the backward pass has to reach other parents.** In the checked diamond, two parent actions read the same leaf. One reads its value directly and the other adds four. The root computes ten times the first result plus the second. Changing the shared leaf from one to three changes the root from 15 to 37. Repairing only the first path would give 35. Reverse-depth repair materializes the child result once and updates both parents before the root reads either one.

**Proof model.** Each depth has a finite set of node IDs. An action input holds a fixed belief or references a node at the next depth with an alignment function. Each node takes its entire ordered action row and may run an arbitrary pure backup, so the proof also covers nonlinear operators. The value type can hold beliefs, outcome certificates, proof distances and other published data together. A local change to an input, topology, or any data used by the operator is an explicit edit. A cached row must agree with its direct old inputs. `Wave.repair` computes the deeper layer once, then updates each affected canonical ID once. The reference follows every edge occurrence recursively and therefore duplicates shared subtrees. Both computations use the same edits and local operator.

## Routing when paths merge

Two inbound edges can each advertise the same child’s last available slot. At each depth the selector groups all arriving lanes by their **canonical parent** and retains the first `min(arrivals, capacity)` by stable lane rank. Only those lanes propose moves. In the checked example, lanes 0 and 2 both arrive at parent 7, with an unrelated lane between them. When parent 7 has one slot it admits lane 0.

Run `lean experiments/single_tree/Allocation.lean` to check the routing model. `admit_at_rank` and `admit_count` prove the exact ranked prefix. `admit_survives` and `admit_fits` show that a nonempty group at a positive-capacity parent keeps at least one lane and fits the local action allocator. The grouping can have arbitrarily many incoming aliases. The bound also holds when the stored parent capacity is saturated below the sum of its action capacities.

`stable_claims_nodup` gives every admitted proposal a distinct identity within its canonical group. `reservation_bound` and `distinct_reservations` prove that each assigned action slot is in range and can serve at most one claim, including across the direct and overflow cases. `merged_parent_progress` gives at least one reservation for a positive nonempty group, even when all proposals have to be redistributed. A fresh action has capacity one, so its slot is uniquely zero. `fresh_unique` and `committed_fresh_links_nodup` establish uniqueness of the resulting `(parent, action)` links across all groups. Fan-in can reduce the actual wave size below its starting width; rejected trajectories contribute zero prefix visits, as proved in `GraphRepair.lean`.

**Implementation boundary.** State identity, level assignment, legality and deterministic evaluator output are inputs to the model. Merging requires equality of all state used by game rules or inference at the same depth. The routing proofs require correct action capacities and exactly one proposal for each admitted lane. Backup and traffic use the resulting committed paths. The JAX interning table, collision handling, selection policy, implementation of the local floating-point backup and its GPU execution require their own checks. Runtime visit counters must have sufficient range. Adaptive move choices and latency are empirical outcomes.

## Checks against game and network outputs

The [Go history lemma](GoHistory.lean) establishes that permuting the occupied prefix of PGX's superko buffer preserves every subsequent hash multiplicity test under a common continuation. Check it with `lean experiments/single_tree/GoHistory.lean`. The [state identity tests](../../tests/test_graph_identity.py) exercise an actual PGX Hex move reorder and a Go9 move whose outcome changes when its successor already appears in the superko history.

The [graph tests](../../tests/test_binned_graph.py) exercise batched training targets, same-wave duplicates, depth limits, forced hash collisions, per-edge traffic and off-path updates. An independent recursion unfolds a diamond and compares every stored belief using the original binned operators. The same suite runs on CPU and GPU.

On 32 three-ply Hex3 positions, using checkpoint `binned_3/29` and a 64-link budget, exact minimax agreed with every reported certificate. The move-choice denominator below is the 24 positions containing both winning and losing moves. The other eight are forced losses.

| Graph width | Chose a winning move | Certified roots | Certified root moves |
| ---: | ---: | ---: | ---: |
| 1 | 23/24 | 26/32 | 54 |
| 8 | 23/24 | 21/32 | 57 |

Reproduce with `python experiments/single_tree/hex3_minimax.py /path/to/binned_3 --graph-search --simulations 64 --widths 0 8`. The script uses 0 for the ordinary one-lane batched entry point.

A GPU smoke test used the BF16 Go9 KataTransformer checkpoint `go9_katatf_d4x4_lr02_resume_seed0/1099`. Two self-play boards at width one generated normalized targets, and an in-memory optimizer update produced finite policy, value and Q losses. Single-board inference at width three returned a legal move and a normalized root belief. Both searches had a three-link budget. Go9 speed and equal-time playing strength remain unmeasured for graph mode.
