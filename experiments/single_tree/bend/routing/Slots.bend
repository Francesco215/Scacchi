import Base

# A cut either finds an offset in this action's half-open interval, or
# carries the remaining rank past the end of that interval.
type Cut is Type:
  Inside{offset: Nat}
  Beyond{remaining: Nat}

def bump(c: Cut) -> Cut:
  match c:
    case Inside{x}: Inside{1n+x}
    case Beyond{x}: Beyond{x}

def cut(capacity: Nat, rank: Nat) -> Cut:
  match capacity rank:
    case 0n r: Beyond{r}
    case 1n+c 0n: Inside{0n}
    case 1n+c 1n+r: bump(cut(c, r))

def uncut(capacity: Nat, c: Cut) -> Nat:
  match c:
    case Inside{x}: x
    case Beyond{x}: Nat.add(capacity, x)

# The empty-list case explicitly returns an out-of-range rank. Each Next
# is one action, including actions with zero free slots.
type Slot is Type:
  Here{offset: Nat}
  Next{rest: Slot}
  End{excess: Nat}

def choose(c: Cut, tail: Nat -> Slot) -> Slot:
  match c:
    case Inside{x}: Here{x}
    case Beyond{r}: Next{tail(r)}

def locate(caps: List<&2, Nat>, rank: Nat) -> Slot:
  match caps:
    case []: End{rank}
    case c <> rest: choose(cut(c, rank), r => locate(rest, r))

def flatten(caps: List<&2, Nat>, slot: Slot) -> Nat:
  match caps slot:
    case [] End{x}: x
    case c <> rest Here{x}: x
    case c <> rest Next{s}: Nat.add(c, flatten(rest, s))
    case _ _: 0n
