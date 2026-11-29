import Base
import ./Slots.bend as S
import ./Groups.bend as G
import ./LAWS.bend as Laws

def bump_uncut(-n: Nat, c: S.Cut) -> {S.uncut(1n+n, S.bump(c)) == 1n+S.uncut(n, c) : Nat}:
  match c:
    case S.Inside{x}: {==}
    case S.Beyond{x}: {==}

def cut_inverse(+c: Nat, +r: Nat) -> {S.uncut(c, S.cut(c, r)) == r : Nat}:
  match c r:
    case 0n x: {==}
    case 1n+p 0n: {==}
    case 1n++p 1n++q:
      Equal.trans(Nat, S.uncut(1n+p, S.bump(S.cut(p, q))), 1n+S.uncut(p, S.cut(p, q)), 1n+q,
        bump_uncut(p, S.cut(p, q)), Equal.cong(Nat, Nat, n => 1n+n, S.uncut(p, S.cut(p, q)), q, cut_inverse(p, q)))

def split_inverse(+c: Nat, +t: List<&2, Nat>, s: S.Cut, rec: @r: Nat -> {S.flatten(t, S.locate(t, r)) == r : Nat})
  -> {S.flatten(c <> t, S.choose(s, r => S.locate(t, r))) == S.uncut(c, s) : Nat}:
  match s:
    case S.Inside{x}: {==}
    case S.Beyond{+r}: Equal.cong(Nat, Nat, v => Nat.add(c, v), S.flatten(t, S.locate(t, r)), r, rec(r))

def Laws.reconstruct(caps, rank):
  match caps:
    case []: {==}
    case +c <> +t:
      Equal.trans(Nat, S.flatten(c <> t, S.locate(c <> t, rank)), S.uncut(c, S.cut(c, rank)), rank,
        split_inverse(c, t, S.cut(c, rank), r => Laws.reconstruct(t, r)), cut_inverse(c, rank))

def Laws.stable_group_rank(before, after):
  match before:
    case []: {==}
    case False{} <> tail: Laws.stable_group_rank(tail, after)
    case True{} <> +tail:
      Equal.cong(Maybe<&2, Nat>, Maybe<&2, Nat>, x => G.advance(x),
        G.grouped_rank(tail, after), Some{G.count_members(tail)}, Laws.stable_group_rank(tail, after))
