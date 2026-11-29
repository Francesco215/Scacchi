import Base

# Full post-wave dependency expression, in canonical action order. For a
# many-action node, joins can assemble an ordered row and an Apply can run
# the entire nonlinear backup on it. Each node can use its own operator.
type Expr<-T: Type> is Type:
  Value{value: T}
  Apply{run: T -> T, child: Expr<T>}
  Join{run: T -> T -> T, left: Expr<T>, right: Expr<T>}

def serial(-T: Type, expression: Expr<T>) -> T:
  match expression:
    case Value{value}: value
    case Apply{run, child}: run(serial(T, child))
    case Join{run, left, right}: run(serial(T, left), serial(T, right))

# The index is erased. A cache retains a result certified for one specific
# subtree, without storing or evaluating a second copy of that subtree.
type Cache<-T: Type, -source: Expr<T>> is Type:
  Saved{value: T, valid: {value == serial(T, source) : T}}

# The equalities specialize the index in each arm. `keep`, `fresh`, `apply`
# and `join` construct these edits; only a previously certified cache can be
# installed at an unchanged boundary. Frontiers may overlap in ancestry.
type Wave<-T: Type, -after: Expr<T>> is Type:
  Clean{cache: Cache<T, after>}
  New{value: T, shape: {Value{value} == after : Expr<T>}}
  DirtyApply{run: T -> T, -child: Expr<T>, work: Wave<T, child>, shape: {Apply{run, child} == after : Expr<T>}}
  DirtyJoin{run: T -> T -> T, -left: Expr<T>, -right: Expr<T>, l: Wave<T, left>, r: Wave<T, right>, shape: {Join{run, left, right} == after : Expr<T>}}

def keep(-T: Type, -source: Expr<T>, cached: Cache<T, source>) -> Wave<T, source>:
  Clean{cached}

def fresh(-T: Type, value: T) -> Wave<T, Value{value}>:
  New{value, {==}}

def apply(-T: Type, -child: Expr<T>, run: T -> T, work: Wave<T, child>) -> Wave<T, Apply{run, child}>:
  DirtyApply{run, child, work, {==}}

def join(-T: Type, -left: Expr<T>, -right: Expr<T>, run: T -> T -> T, l: Wave<T, left>, r: Wave<T, right>) -> Wave<T, Join{run, left, right}>:
  DirtyJoin{run, left, right, l, r, {==}}

def move_cache(-T: Type, -from: Expr<T>, -to: Expr<T>, cached: Cache<T, from>, eq: {from == to : Expr<T>}) -> Cache<T, to>:
  %eq : Cache<T, _>
  cached

def prove_apply(-T: Type, -run: T -> T, -child: Expr<T>, -v: T, ok: {v == serial(T, child) : T}) -> {run(v) == serial(T, Apply{run, child}) : T}:
  %ok : {run(v) == run(_) : T}
  {==}

def cache_apply(-T: Type, -child: Expr<T>, run: T -> T, sub: Cache<T, child>) -> Cache<T, Apply{run, child}>:
  match sub:
    case Saved{v, ok}: Saved{run(v), prove_apply(T, run, child, v, ok)}

def prove_join(-T: Type, -run: T -> T -> T, -left: Expr<T>, -right: Expr<T>, -l: T, -r: T, lp: {l == serial(T, left) : T}, rp: {r == serial(T, right) : T}) -> {run(l, r) == serial(T, Join{run, left, right}) : T}:
  %rp : {run(l, r) == run(serial(T, left), _) : T}
  %lp : {run(l, r) == run(_, r) : T}
  {==}

def cache_join(-T: Type, -left: Expr<T>, -right: Expr<T>, run: T -> T -> T, lc: Cache<T, left>, rc: Cache<T, right>) -> Cache<T, Join{run, left, right}>:
  match lc, rc:
    case Saved{l, lp}, Saved{r, rp}: Saved{run(l, r), prove_join(T, run, left, right, l, r, lp, rp)}

# Each fork repairs independent input subtrees. The node runs once after
# both complete. Its result is directly reusable in any later wave.
def repair(-T: Type, -after: Expr<T>, wave: Wave<T, after>) -> Cache<T, after>:
  match wave:
    case Clean{cache}: cache
    case New{value, shape}:
      move_cache(T, Value{value}, after, Saved{value, {==}}, shape)
    case DirtyApply{run, child, work, shape}:
      value = cache_apply(T, child, run, repair(T, child, work))
      move_cache(T, Apply{run, child}, after, value, shape)
    case DirtyJoin{run, left, right, l, r, shape}:
      lc rc = repair(T, left, l) repair(T, right, r)
      value = cache_join(T, left, right, run, lc, rc)
      move_cache(T, Join{run, left, right}, after, value, shape)

def read(-T: Type, -source: Expr<T>, cache: Cache<T, source>) -> T:
  match cache:
    case Saved{value, valid}: value
