import Base
import ./Slots.bend as S

# Every rank is reconstructible from its chosen action and offset.
# Hence distinct ranks cannot be assigned to the same reservation.
law reconstruct:
  for +caps: List<&2, Nat>
  for +rank: Nat
  {S.flatten(caps, S.locate(caps, rank)) == rank : Nat}
