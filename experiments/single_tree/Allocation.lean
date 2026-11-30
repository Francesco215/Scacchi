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


/-! When paths converge, different incoming edges can offer the *same* child
    capacity to their respective parents. Regroup by canonical destination and
    apply a fresh admission cap before assigning those lanes to actions. -/

structure Arrival where
  parent : Nat
  lane : Nat
  deriving DecidableEq

/-- Filtering preserves the stable lane order. Arrivals from all incoming
    edges to the same canonical parent appear in this one group. -/
def arrivalsAt (arrivals : List Arrival) (parent : Nat) :=
  arrivals.filter (fun a => a.parent == parent)

def admitAt (arrivals : List Arrival) (parent capacity : Nat) :=
  (arrivalsAt arrivals parent).take capacity

theorem admit_count (arrivals : List Arrival) (parent capacity : Nat) :
    (admitAt arrivals parent capacity).length = min capacity (arrivalsAt arrivals parent).length := by
  simp [admitAt]

/-- The lane at stable rank `r` survives unchanged precisely up to the cap. -/
theorem admit_at_rank (arrivals : List Arrival) (parent cap r : Nat) :
    (admitAt arrivals parent cap)[r]? = if r < cap then (arrivalsAt arrivals parent)[r]? else none := by
  by_cases h : r < cap
  · simp [admitAt, h, List.getElem?_take_of_lt h]
  · simp only [h, ↓reduceIte]
    apply List.getElem?_eq_none
    rw [admit_count]
    omega

theorem admit_survives (arrivals : List Arrival) (parent capacity : Nat)
    (arrived : 0 < (arrivalsAt arrivals parent).length) (room : 0 < capacity) :
    0 < (admitAt arrivals parent capacity).length ∧ (admitAt arrivals parent capacity).length ≤ capacity := by
  rw [admit_count]
  omega

/-- Every admitted lane proposes exactly one move. A capped count (e.g. a
    frontier saturated at the wave width) suffices, even after arbitrary fan-in. -/
theorem admit_fits (arrivals : List Arrival) (parent capacity : Nat) (ds : List Demand)
    (one_request : (ds.map Demand.requested).sum = (admitAt arrivals parent capacity).length)
    (available : capacity ≤ (ds.map Demand.capacity).sum) :
    (ds.map Demand.requested).sum ≤ (ds.map Demand.capacity).sum := by
  rw [one_request, admit_count]
  exact Nat.le_trans (Nat.min_le_left _ _) available

/-- Identities within one admitted parent group: a kept proposal's (action,
    rank) or a rejected proposal's stable rank among all overflow requests. -/
inductive Claim where
  | direct (action rank : Nat)
  | overflow (rank : Nat)
  deriving DecidableEq

private def advanceCount (seen : Nat → Nat) (selected query : Nat) :=
  if query = selected then seen query + 1 else seen query

/-- Assign the stable per-action request rank to a kept proposal; assign the
    next stable overflow rank to any excess proposal. This is the sequential
    specification of the grouped sorts/equal-key ranks used by the selector. -/
def rankClaims (capacity seen : Nat → Nat) (overflow : Nat) : List Nat → List Claim
  | [] => []
  | a :: rest =>
    if seen a < capacity a then
      .direct a (seen a) :: rankClaims capacity (advanceCount seen a) overflow rest
    else
      .overflow overflow :: rankClaims capacity (advanceCount seen a) (overflow + 1) rest

private def Claim.atLeast (c : Claim) (seen : Nat → Nat) (overflow : Nat) :=
  match c with
  | .direct a r => seen a ≤ r
  | .overflow r => overflow ≤ r

private theorem rank_lower (requests : List Nat) (cap seen : Nat → Nat) (overflow : Nat)
    (c : Claim) (occurs : c ∈ rankClaims cap seen overflow requests) : c.atLeast seen overflow := by
  induction requests generalizing seen overflow with
  | nil => simp [rankClaims] at occurs
  | cons a rest ih =>
    have weaker (o : Nat) (le : overflow ≤ o) (mem : c ∈ rankClaims cap (advanceCount seen a) o rest) :
        c.atLeast seen overflow := by
      have h := ih (advanceCount seen a) o mem
      cases c with
      | direct k r => simp [Claim.atLeast, advanceCount] at h ⊢; split at h <;> omega
      | overflow k => simp [Claim.atLeast] at *; omega
    simp only [rankClaims] at occurs
    split at occurs <;> rcases List.mem_cons.mp occurs with eq | mem
    · subst c; exact Nat.le_refl _
    · exact weaker _ (by omega) mem
    · subst c; exact Nat.le_refl _
    · exact weaker _ (by omega) mem

/-- Two admitted lanes in a single canonical group receive distinct claim
    identities regardless of the distribution of their proposals. -/
theorem stable_claims_nodup (requests : List Nat) (cap seen : Nat → Nat) (overflow : Nat) :
    (rankClaims cap seen overflow requests).Nodup := by
  induction requests generalizing seen overflow with
  | nil => simp [rankClaims]
  | cons a rest ih =>
    simp only [rankClaims]
    split
    · apply List.nodup_cons.mpr
      refine ⟨?_, ih _ _⟩
      intro mem
      have h := rank_lower rest cap (advanceCount seen a) overflow _ mem
      simp [Claim.atLeast, advanceCount] at h
      omega
    · apply List.nodup_cons.mpr
      refine ⟨?_, ih _ _⟩
      intro mem
      have h := rank_lower rest cap (advanceCount seen a) (overflow + 1) _ mem
      simp [Claim.atLeast] at h
      omega

/-- The actual reservation relation. Overflow slots start *after* the kept
    prefix of their destination action. `offset` here is local to that action. -/
inductive Reserved (ds : List Demand) : Claim → Nat → Nat → Prop where
  | direct {i rank : Nat} {d : Demand} (found : ds[i]? = some d) (kept : rank < d.kept) :
      Reserved ds (.direct i rank) i rank
  | overflow {rank i offset : Nat} {d : Demand}
      (room : rank < (ds.map Demand.spare).sum) (chosen : locate ds 0 rank = some (i, offset))
      (found : ds[i]? = some d) : Reserved ds (.overflow rank) i (d.kept + offset)

theorem reservation_bound {ds : List Demand} {claim : Claim} {i slot : Nat}
    (reserved : Reserved ds claim i slot) : ∃ d, ds[i]? = some d ∧ slot < d.capacity := by
  cases reserved with
  | direct found kept =>
    refine ⟨_, found, Nat.lt_of_lt_of_le kept (Nat.min_le_right _ _)⟩
  | @overflow rank i offset d room chosen found =>
    obtain ⟨j, pos, index, rowData, row, valid, _⟩ := locate_spec ds 0 rank (by omega) (by omega)
    rw [chosen] at index
    cases index
    rw [found] at row
    cases row
    refine ⟨d, found, ?_⟩
    unfold Demand.spare at valid
    omega

theorem distinct_reservations {ds : List Demand} {c c' : Claim} {i j s t : Nat}
    (a : Reserved ds c i s) (b : Reserved ds c' j t) (sameAction : i = j) (sameSlot : s = t) : c = c' := by
  cases a with
  | direct found kept =>
    cases b with
    | direct => cases sameAction; cases sameSlot; rfl
    | overflow room chosen found' =>
      cases sameAction; rw [found] at found'; cases found'; omega
  | overflow room chosen found =>
    cases b with
    | direct found' kept => cases sameAction; rw [found] at found'; cases found'; omega
    | @overflow rank' j offset' d' room' chosen' found' =>
      cases sameAction; rw [found] at found'; cases found'
      have eqOffset := Nat.add_left_cancel sameSlot
      cases eqOffset
      congr 1
      exact distinct_slots ds _ _ _ _ room room' chosen chosen'

/-- A single fresh parent/action has one slot. If distinct inbound paths
    converge on its parent, it can still be committed at most once. -/
theorem fresh_unique {ds : List Demand} {i : Nat} {row : Demand}
    (fresh : ds[i]? = some row) (one : row.capacity = 1)
    {a b : Claim} {sa sb : Nat} (ra : Reserved ds a i sa) (rb : Reserved ds b i sb) : a = b := by
  obtain ⟨da, ha, boundA⟩ := reservation_bound ra
  obtain ⟨db, hb, boundB⟩ := reservation_bound rb
  rw [fresh] at ha hb
  cases ha; cases hb
  have eq : sa = sb := by omega
  subst sb
  exact distinct_reservations ra rb rfl rfl

private theorem kept_member (ds : List Demand) (positive : 0 < (ds.map Demand.kept).sum) :
    ∃ (i : Nat) (d : Demand), ds[i]? = some d ∧ 0 < d.kept := by
  induction ds with
  | nil => simp at positive
  | cons d rest ih =>
    by_cases hd : 0 < d.kept
    · exact ⟨0, d, rfl, hd⟩
    · simp only [List.map_cons, List.sum_cons] at positive
      obtain ⟨i, choice, found, ok⟩ := ih (by omega)
      exact ⟨i+1, choice, by simpa using found, ok⟩

/-- After pooling all inbound aliases, a nonempty positive-capacity parent
    yields at least one real reservation, including when every proposal overflowed. -/
theorem merged_parent_progress (arrivals : List Arrival) (parent cap : Nat) (ds : List Demand)
    (arrived : 0 < (arrivalsAt arrivals parent).length) (room : 0 < cap)
    (requests : (ds.map Demand.requested).sum = (admitAt arrivals parent cap).length)
    (available : cap ≤ (ds.map Demand.capacity).sum) :
    ∃ claim i slot, Reserved ds claim i slot := by
  have keptLanes := (admit_survives arrivals parent cap arrived room).1
  have fits := admit_fits arrivals parent cap ds requests available
  by_cases kept : 0 < (ds.map Demand.kept).sum
  · obtain ⟨i, d, found, pos⟩ := kept_member ds kept
    exact ⟨.direct i 0, i, 0, .direct found pos⟩
  · obtain ⟨used, caps⟩ := conservation ds
    have overflowed : 0 < (ds.map Demand.excess).sum := by omega
    have spare : 0 < (ds.map Demand.spare).sum := by omega
    obtain ⟨i, s, chosen, d, found, _, _⟩ := overflow_progress ds 0 fits overflowed
    exact ⟨.overflow 0, i, d.kept + s, .overflow spare chosen found⟩

/-- Parent IDs include depth (or are globally unique compact slot indices).
    Claims are assigned once per admitted prefix-rank or overflow-rank. -/
structure Placement where
  parent : Nat
  claim : Claim
  action : Nat
  slot : Nat

def Placement.link (p : Placement) := (p.parent, p.action)
def Placement.token (p : Placement) := (p.parent, p.claim)

def Placement.validFresh (p : Placement) (rows : Nat → List Demand) :=
  Reserved (rows p.parent) p.claim p.action p.slot ∧
    ∃ d, (rows p.parent)[p.action]? = some d ∧ d.capacity = 1

private theorem link_determines_claim (rows : Nat → List Demand) (x y : Placement)
    (same : x.link = y.link) (hx : x.validFresh rows) (hy : y.validFresh rows) : x.token = y.token := by
  rcases x with ⟨p, a, i, s⟩
  rcases y with ⟨q, b, j, t⟩
  obtain ⟨rfl, rfl⟩ : p = q ∧ i = j := Prod.mk.inj same
  obtain ⟨ra, d, found, one⟩ := hx
  have eq := fresh_unique found one ra hy.1
  exact congrArg (fun c => (p, c)) eq

/-- Distinct lane claims can never publish the same fresh parent/action key
    even when independent parents offered capacity from the same descendants. -/
theorem committed_fresh_links_nodup (rows : Nat → List Demand) (links : List Placement)
    (distinct : (links.map Placement.token).Nodup) (valid : ∀ p ∈ links, p.validFresh rows) :
    (links.map Placement.link).Nodup := by
  induction links with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.nodup_cons] at distinct ⊢
    constructor
    · intro repeats
      obtain ⟨y, member, same⟩ := List.mem_map.mp repeats
      have eq := link_determines_claim rows y x same (valid y (by simp [member])) (valid x (by simp))
      exact distinct.1 (List.mem_map.mpr ⟨y, member, eq⟩)
    · exact ih distinct.2 (fun y h => valid y (by simp [h]))

/-- Lanes 0 and 2 reached the same canonical parent via different paths. Even
    with an unrelated lane between them, the lower rank gets its sole slot. -/
example : admitAt [⟨7, 0⟩, ⟨8, 1⟩, ⟨7, 2⟩] 7 1 = [⟨7, 0⟩] := by decide

end Frontier
