import Std

namespace Frontier

/-- Per-action arrivals and frontier capacity, in the wave's chosen sibling order. -/
structure Demand where
  requested : Nat
  capacity : Nat

def Demand.kept (d : Demand) := min d.requested d.capacity
def Demand.spare (d : Demand) := d.capacity - d.kept
def Demand.excess (d : Demand) := d.requested - d.kept

theorem conservation (ds : List Demand) :
    (ds.map Demand.requested).sum = (ds.map Demand.kept).sum + (ds.map Demand.excess).sum ∧
    (ds.map Demand.capacity).sum = (ds.map Demand.kept).sum + (ds.map Demand.spare).sum := by
  induction ds with
  | nil => simp
  | cons d ds ih =>
    simp only [List.map_cons, List.sum_cons]
    have hk := Nat.min_le_left d.requested d.capacity
    have hc := Nat.min_le_right d.requested d.capacity
    simp only [Demand.kept, Demand.excess, Demand.spare] at *
    omega

/-- `offset` counts slots preceding this action. Return the first action whose
    inclusive prefix sum strictly exceeds `rank`, plus its reservation index. -/
def locate : List Demand → Nat → Nat → Option (Nat × Nat)
  | [], _, _ => none
  | d :: ds, offset, rank =>
    if rank < offset + d.spare then some (0, rank - offset)
    else (locate ds (offset + d.spare) rank).map (fun (action, slot) => (action+1, slot))

/-- Every overflow rank falls into exactly the half-open interval describing its
    chosen action. This also handles empty bins and permutations of siblings. -/
theorem locate_spec (ds : List Demand) (offset rank : Nat) (low : offset ≤ rank)
    (high : rank < offset + (ds.map Demand.spare).sum) :
    ∃ i slot, locate ds offset rank = some (i, slot) ∧
      ∃ d, ds[i]? = some d ∧ slot < d.spare ∧
        rank = offset + ((ds.take i).map Demand.spare).sum + slot := by
  induction ds generalizing offset with
  | nil => simp_all; omega
  | cons d ds ih =>
    simp only [List.map_cons, List.sum_cons] at high
    by_cases first : rank < offset + d.spare
    · refine ⟨0, rank-offset, ?_, d, ?_, ?_, ?_⟩
      · simp [locate, first]
      · simp
      · omega
      · simp; omega
    · have lower : offset + d.spare ≤ rank := by omega
      have upper : rank < (offset + d.spare) + (ds.map Demand.spare).sum := by omega
      obtain ⟨i, slot, h, child, found, valid, eqrank⟩ := ih _ lower upper
      refine ⟨i+1, slot, ?_, child, ?_, valid, ?_⟩
      · simp [locate, first, h]
      · simpa using found
      · simp only [List.take_succ_cons, List.map_cons, List.sum_cons]
        omega

/-- Starting with enough capacity, every overflowing lane gets an additional
    reservation strictly beyond the kept block, below that action's capacity. -/
theorem overflow_progress (ds : List Demand) (rank : Nat)
    (fits : (ds.map Demand.requested).sum ≤ (ds.map Demand.capacity).sum)
    (live : rank < (ds.map Demand.excess).sum) :
    ∃ i slot, locate ds 0 rank = some (i, slot) ∧
      ∃ d, ds[i]? = some d ∧ d.kept ≤ d.kept + slot ∧ d.kept + slot < d.capacity := by
  obtain ⟨req, cap⟩ := conservation ds
  have upper : rank < 0 + (ds.map Demand.spare).sum := by omega
  obtain ⟨i, slot, h, d, found, valid, _⟩ := locate_spec ds 0 rank (by omega) upper
  refine ⟨i, slot, h, d, found, by omega, ?_⟩
  unfold Demand.spare at valid
  omega

/-- Two overflow ranks cannot consume the same action and reservation slot. -/
theorem distinct_slots (ds : List Demand) (r s i slot : Nat)
    (rb : r < (ds.map Demand.spare).sum) (sb : s < (ds.map Demand.spare).sum)
    (hr : locate ds 0 r = some (i, slot)) (hs : locate ds 0 s = some (i, slot)) : r = s := by
  obtain ⟨ri, rv, rh, _, _, _, re⟩ := locate_spec ds 0 r (by omega) (by omega)
  obtain ⟨si, sv, sh, _, _, _, se⟩ := locate_spec ds 0 s (by omega) (by omega)
  rw [hr] at rh
  rw [hs] at sh
  cases rh
  cases sh
  omega

end Frontier
