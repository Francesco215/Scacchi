import Base
import ./Slots.bend as S
import ./Groups.bend as G

# Every rank is reconstructible from its chosen action and offset.
# Hence distinct ranks cannot be assigned to the same reservation.
law reconstruct:
  for +caps: List<&2, Nat>
  for +rank: Nat
  {S.flatten(caps, S.locate(caps, rank)) == rank : Nat}

# Within a stable group, the marked lane's zero-based position is the
# number of matching lanes that preceded it in the original lane order.
law stable_group_rank:
  for +before: List<&2, Bool>
  for +after: List<&2, G.Lane>
  {G.grouped_rank(before, after) == Some{G.count_members(before)} : Maybe<&2, Nat>}
