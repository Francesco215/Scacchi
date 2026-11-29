# What a search kernel needs to know about pgx Go's history when it works on a tree instead of on
# pgx states: the eight boards behind the observation, and the hash history behind the superko test.
# These are models of pgx 2.6.0 (pgx/_src/games/go.py: Game.step, _is_psk); LAWS.bend states what a
# kernel may rely on and PROOF.bend proves it. That pgx itself behaves as modelled here is a
# comparison, not a theorem: tests/test_go_rules.py checks the CUDA rules against pgx.
#
#   bend experiments/go_step/bend/PROOF.bend --verdict      (Bend 2.0.40; --verdict needs Lean 4.34.0)

import Base

# pgx keeps the last `keep` boards of a game, newest first: a move puts the new board on top and the
# oldest one falls off (go.py: jnp.roll(board_history, cells), then row 0 is set).
def roll(-A: Data, keep: Nat, history: +List<A>, board: A) -> +List<A>:
  List.take(&2, A, board <> history, keep)

# The history of a tree node, as pgx would have computed it move by move. `path` lists the boards from
# the node up to the root's child (the node's own board first); `root` is the history stored in the root.
def along(-A: Data, +keep: Nat, path: +List<A>, root: +List<A>) -> +List<A>:
  match path:
    case Nil{}:
      root
    case board <> older:
      roll(A, keep, along(A, keep, older, root), board)

# pgx's repetition test looks at every row of the hash history: `flags` says, row by row, whether
# the row holds the hash of the position just reached.
def count(flags: +List<Bool>) -> Nat:
  match flags:
    case Nil{}:
      0n
    case True{} <> rest:
      1n+count(rest)
    case False{} <> rest:
      count(rest)

def any(flags: +List<Bool>) -> Bool:
  match flags:
    case Nil{}:
      False{}
    case True{} <> rest:
      True{}
    case False{} <> rest:
      any(rest)
