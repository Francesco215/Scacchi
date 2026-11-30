import Base
import ./History.bend as H

# A node's history is the first `keep` boards of its path followed by the root's history, so a search
# kernel can build the observation by walking up the tree and never store eight boards per node.
# `fits` says the root's history is not longer than what pgx keeps.
law from_path:
  for -A: Data
  for +keep: Nat
  for +path: +List<A>
  for +root: +List<A>
  for fits: {List.take(&2, A, root, keep) == root : +List<A>}
  {H.along(A, keep, path, root) == List.take(&2, A, List.append(&2, A, path, root), keep) : +List<A>}

# pgx writes the hash of the new position at the row of the current step (hash_history.at[step].set).
# With the rows written earlier in front, that replaces the first of the rows behind them.
law write_at_cursor:
  for -A: Data
  for +before: +List<A>
  for -old: A
  for -after: +List<A>
  for -hash: A
  {List.set(&2, A, List.append(&2, A, before, old <> after), List.length(&2, A, before), hash) == List.append(&2, A, before, hash <> after) : +List<A>}

# pgx ends the game when the hash just written is in the history more than once (_is_psk). The row
# that was written holds it, so that is the same as some other row holding it: one of the rows before
# (the root's history and the positions on the path to the node) or one of the rows behind (not yet
# written, so all zero). A kernel that walks a tree path can test exactly that.
law repeated_elsewhere:
  for +before: +List<Bool>
  for +after: +List<Bool>
  {Nat.is_gt(H.count(List.append(&2, Bool, before, True{} <> after)), 1n) == Bool.or(H.any(before), H.any(after)) : Bool}

# The rows before are two stretches: the root's and the path's.
law any_append:
  for +front: +List<Bool>
  for -back: +List<Bool>
  {H.any(List.append(&2, Bool, front, back)) == Bool.or(H.any(front), H.any(back)) : Bool}
