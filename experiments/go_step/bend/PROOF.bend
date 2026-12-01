import Base
import ./History.bend as H
import ./LAWS.bend as Laws

# Taking p of the first p + 1 is taking p.
def take_take(-A: Data, l: +List<A>, p: Nat) -> {List.take(&2, A, List.take(&2, A, l, 1n+p), p) == List.take(&2, A, l, p) : +List<A>}:
  match l p:
    case Nil{} _:
      {==}
    case h <> t 0n:
      {==}
    case h <> t 1n+q:
      %take_take(A, t, q) : {h <> List.take(&2, A, List.take(&2, A, t, 1n+q), q) == h <> _ : +List<A>}
      {==}

# Cutting the tail to `keep` before putting a board on top changes nothing once the result is cut to `keep`.
def take_cons_take(-A: Data, -x: A, l: +List<A>, keep: Nat) -> {List.take(&2, A, x <> List.take(&2, A, l, keep), keep) == List.take(&2, A, x <> l, keep) : +List<A>}:
  match keep:
    case 0n:
      {==}
    case 1n+p:
      %take_take(A, l, p) : {x <> List.take(&2, A, List.take(&2, A, l, 1n+p), p) == x <> _ : +List<A>}
      {==}

def Laws.from_path(A, keep, path, root, fits):
  match path:
    case Nil{}:
      %fits : {_ == List.take(&2, A, root, keep) : +List<A>}
      {==}
    case board <> older:
      %take_cons_take(A, board, List.append(&2, A, older, root), keep) : {List.take(&2, A, board <> H.along(A, keep, older, root), keep) == _ : +List<A>}
      %Laws.from_path(A, keep, older, root, fits) : {List.take(&2, A, board <> H.along(A, keep, older, root), keep) == List.take(&2, A, board <> _, keep) : +List<A>}
      {==}

def Laws.write_at_cursor(A, before, old, after, hash):
  match before:
    case Nil{}:
      {==}
    case h <> t:
      %Laws.write_at_cursor(A, t, old, after, hash) : {h <> List.set(&2, A, List.append(&2, A, t, old <> after), List.length(&2, A, t), hash) == h <> _ : +List<A>}
      {==}

# Some row matches exactly when the number of matching rows is positive.
def positive(flags: +List<Bool>) -> {Nat.is_gt(H.count(flags), 0n) == H.any(flags) : Bool}:
  match flags:
    case Nil{}:
      {==}
    case True{} <> rest:
      {==}
    case False{} <> rest:
      positive(rest)

# With the written row among them, the matching rows are at least one.
def has_written(before: +List<Bool>, -after: +List<Bool>) -> {Nat.is_gt(H.count(List.append(&2, Bool, before, True{} <> after)), 0n) == True{} : Bool}:
  match before:
    case Nil{}:
      {==}
    case True{} <> rest:
      {==}
    case False{} <> rest:
      has_written(rest, after)

def Laws.repeated_elsewhere(before, after):
  match before:
    case Nil{}:
      positive(after)
    case True{} <> rest:
      has_written(rest, after)
    case False{} <> rest:
      Laws.repeated_elsewhere(rest, after)

def Laws.any_append(front, back):
  match front:
    case Nil{}:
      {==}
    case True{} <> rest:
      {==}
    case False{} <> rest:
      Laws.any_append(rest, back)
