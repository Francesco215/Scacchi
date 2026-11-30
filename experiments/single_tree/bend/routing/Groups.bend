import Base

# Fix one live lane. Peer is an earlier or later member of its group.
# The first sort groups by (parent, proposed action). The second groups by
# parent among overflow lanes. Inactive lanes count as Other in either sort.
type Lane is Data:
  Other{}
  Peer{}
  Target{}

def member(lane: Lane) -> Bool:
  match lane:
    case Other{}: False{}
    case _: True{}

def marked_input(before: List<&2, Bool>, after: List<&2, Lane>) -> List<&2, Lane>:
  match before:
    case []: Target{} <> after
    case False{} <> tail: Other{} <> marked_input(tail, after)
    case True{} <> tail: Peer{} <> marked_input(tail, after)

def count_members(before: List<&2, Bool>) -> Nat:
  match before:
    case []: 0n
    case False{} <> tail: count_members(tail)
    case True{} <> tail: 1n+count_members(tail)

def advance(rank: Maybe<&2, Nat>) -> Maybe<&2, Nat>:
  Maybe.map(&2, Nat, Nat, n => 1n+n, rank)

def find_target(lanes: List<&2, Lane>) -> Maybe<&2, Nat>:
  match lanes:
    case []: None{}
    case Target{} <> tail: Some{0n}
    case other <> tail: advance(find_target(tail))

def grouped_rank(before: List<&2, Bool>, after: List<&2, Lane>) -> Maybe<&2, Nat>:
  find_target(List.filter(~Lane, ~member, marked_input(before, after)))
