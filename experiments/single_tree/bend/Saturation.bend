import Base

# Natural-number index of the final lattice cell, and the fine-grid sum.
def clip(limit: Nat, index: Nat) -> Nat:
  match limit, index:
    case 0n, x: 0n
    case 1n+k, 0n: 0n
    case 1n+k, 1n+x: 1n+clip(k, x)

# For every contribution to the convolution, clipping a previous partial
# index before adding the next nonnegative shift is equivalent to clipping
# their sum once. Apply this at each addition in a complete action row.
law postpone_saturation:
  for +limit: Nat
  for index: Nat
  for shift: Nat
  {clip(limit, Nat.add(clip(limit, index), shift)) == clip(limit, Nat.add(index, shift)) : Nat}

def postpone_saturation(limit, index, shift):
  match limit, index:
    case 0n, x: {==}
    case 1n+k, 0n: {==}
    case 1n+k, 1n+x:
      %postpone_saturation(k, x, shift) : {1n+clip(k, Nat.add(clip(k, x), shift)) == 1n+_ : Nat}
      {==}

def sum_shifts(shifts: List<&2, Nat>) -> Nat:
  match shifts:
    case []: 0n
    case h <> t: Nat.add(sum_shifts(t), h)

def folded_index(shifts: List<&2, Nat>, +limit: Nat) -> Nat:
  match shifts:
    case []: 0n
    case h <> t: clip(limit, Nat.add(folded_index(t, limit), h))

law postpone_all:
  for shifts: List<&2, Nat>
  for +limit: Nat
  {folded_index(shifts, limit) == clip(limit, sum_shifts(shifts)) : Nat}

def postpone_all(shifts, limit):
  match shifts:
    case []:
      match limit:
        case 0n: {==}
        case 1n+k: {==}
    case +h <> +t:
      %postpone_saturation(limit, sum_shifts(t), h) : {clip(limit, Nat.add(folded_index(t, limit), h)) == _ : Nat}
      %postpone_all(t, limit) : {clip(limit, Nat.add(folded_index(t, limit), h)) == clip(limit, Nat.add(_, h)) : Nat}
      {==}
