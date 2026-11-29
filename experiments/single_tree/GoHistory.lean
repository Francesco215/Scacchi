import Std

namespace GoHistory

/-- PGX overwrites successive cells of a fixed-size hash buffer. The search key
    permutes only the prefix that precedes the write cursor. At any subsequent
    step, `played` is the prefix of new position hashes written through that step. -/
def buffer (past played suffix : List α) : List α :=
  past ++ (played ++ suffix.drop played.length)

/-- Every future multiplicity test has the same answer for any permutation of
    the previously written hashes, including duplicate hashes and empty cells.
    Hash represents a pair of PGX uint32 words. No uniqueness assumption is needed. -/
theorem same_future_counts [BEq α] (past other played suffix : List α)
    (same : past.Perm other) (hash : α) :
    (buffer past played suffix).count hash = (buffer other played suffix).count hash :=
  (same.append_right (played ++ suffix.drop played.length)).count_eq hash

/-- PGX tests for a repeated successor after writing its hash, except on passes.
    `prior` lists the new positions since the two original histories were compared. -/
theorem same_superko [BEq α] (past other prior suffix : List α)
    (same : past.Perm other) (hash : α) (consecutivePasses : Nat) :
    (consecutivePasses = 0 ∧ 1 < (buffer past (prior ++ [hash]) suffix).count hash) ↔
    (consecutivePasses = 0 ∧ 1 < (buffer other (prior ++ [hash]) suffix).count hash) := by
  rw [same_future_counts _ _ _ _ same hash]

end GoHistory
