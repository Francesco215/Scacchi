import Base
import ./Search.bend as S

# A noncommutative, nonassociative reducer makes stale or swapped inputs
# observable. This tests the scheduler and cache lifecycle with exact U32s.
def ordered(x: U32, y: U32) -> U32: (3 * x + y : U32)

def first_spec() -> S.Expr<U32>:
  S.Join{ordered, S.Value{2}, S.Value{7}}

def first_wave() -> S.Wave<U32, first_spec()>:
  S.join(U32, S.Value{2}, S.Value{7}, ordered, S.fresh(U32, 2), S.fresh(U32, 7))

def second_spec() -> S.Expr<U32>:
  S.Join{ordered, first_spec(), S.Join{ordered, S.Value{3}, S.Value{5}}}

def second_wave() -> S.Wave<U32, second_spec()>:
  old = S.repair(U32, first_spec(), first_wave())
  clean = S.keep(U32, first_spec(), old)
  dirty = S.join(U32, S.Value{3}, S.Value{5}, ordered, S.fresh(U32, 3), S.fresh(U32, 5))
  S.join(U32, first_spec(), S.Join{ordered, S.Value{3}, S.Value{5}}, ordered, clean, dirty)

def main() -> U32:
  S.read(U32, second_spec(), S.repair!(U32, second_spec(), second_wave()))
