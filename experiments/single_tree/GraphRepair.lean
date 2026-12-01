import Std

namespace SingleTree.Graph

/-- Action inputs stay in their original order. A cached child may be referenced
    by several parents or several actions. `align` converts to this edge's perspective. -/
inductive Input (B : Type) (next : Nat) where
  | fixed (prior : B)
  | child (id : Fin next) (align : B → B)

def Input.read (values : Fin next → B) : Input B next → B
  | .fixed b => b
  | .child id align => align (values id)

def Input.changed (updates : Fin next → Option B) : Input B next → Bool
  | .fixed _ => false
  | .child id _ => (updates id).isSome

structure Row (B : Type) (next : Nat) where
  inputs : List (Input B next)
  backup : List B → B

def Row.eval (row : Row B next) (values : Fin next → B) :=
  row.backup (row.inputs.map (Input.read values))

/-- A row edit means its own priors, references, alignment, proof override, visits
    or other local metadata changed. Every occurrence of a changed child also
    marks this row; a single incoming-parent pointer would miss other consumers. -/
def updateRow (old : Row B next) (edit : Option (Row B next))
    (before : Fin next → B) (updates : Fin next → Option B) : Option B :=
  let row := edit.getD old
  if edit.isSome || row.inputs.any (Input.changed updates) then
    some (row.eval (fun id => (updates id).getD (before id)))
  else none

private theorem cleanInputs (row : Row B n) (before : Fin n → B)
    (updates : Fin n → Option B) (clean : row.inputs.any (Input.changed updates) = false) :
    row.eval before = row.eval (fun id => (updates id).getD (before id)) := by
  apply congrArg row.backup
  apply List.map_congr_left
  intro input mem
  have absent := List.any_eq_false.mp clean input mem
  cases input with
  | fixed b => rfl
  | child id align =>
    cases h : updates id with
    | none => simp [Input.read, h]
    | some b => simp [Input.changed, h] at absent

private theorem updateRow_correct (row : Row B n) (edit : Option (Row B n))
    (before : Fin n → B) (updates : Fin n → Option B) :
    (updateRow row edit before updates).getD (row.eval before) =
      (edit.getD row).eval (fun id => (updates id).getD (before id)) := by
  cases edit with
  | some replacement => simp [updateRow]
  | none =>
    by_cases dirty : row.inputs.any (Input.changed updates) = true
    · simp [updateRow, dirty]
    · have clean : row.inputs.any (Input.changed updates) = false := by simpa using dirty
      simpa [updateRow, clean] using cleanInputs row before updates clean

/-- There is a finite set of canonical node IDs at each depth. Edges point to
    the next depth only. Prior and categorical inputs may end paths earlier.
    A wave can introduce a new node in a slot that was previously unreachable. -/
inductive Wave (B : Type) : Nat → Type where
  | leaves {width : Nat} (before : Fin width → B) (edit : Fin width → Option B) : Wave B width
  | layer {width next : Nat} (child : Wave B next) (rows : Fin width → Row B next)
      (cached : Fin width → B) (edit : Fin width → Option (Row B next)) : Wave B width

def Wave.before : Wave B n → Fin n → B
  | .leaves before _ => before
  | .layer _ _ cached _ => cached

def Wave.valid : Wave B n → Prop
  | .leaves .. => True
  | .layer child rows cached _ => child.valid ∧ ∀ i, cached i = (rows i).eval child.before

/-- Reference computation: recursively follow each ordered action occurrence.
    Multiple incoming edges evaluate the shared child separately, exactly as
    in the completely unfolded tree of this *same* post-wave graph. -/
def Wave.unfolded : Wave B n → Fin n → B
  | .leaves before edit, i => (edit i).getD (before i)
  | .layer child rows _ edit, i => ((edit i).getD (rows i)).eval (child.unfolded)

/-- Execute deepest layer first. `Vector.ofFn` materializes one cell per node
    ID. A clean cell is `none`; dirty cells hold the single recomputed value.
    Only the finished child table is shared across parents. -/
def Wave.repair : Wave B n → Vector (Option B) n
  | .leaves _ edit => Vector.ofFn edit
  | .layer child rows _ edit =>
    let childUpdates := child.repair
    Vector.ofFn (fun i => updateRow (rows i) (edit i) child.before (fun id => childUpdates[id]))

theorem repair_eq_unfolded (w : Wave B n) (valid : w.valid) (i : Fin n) :
    w.repair[i].getD (w.before i) = w.unfolded i := by
  induction w with
  | leaves before edit => simp [Wave.repair, Wave.before, Wave.unfolded]
  | layer child rows cached edit ih =>
    obtain ⟨childValid, cachedOk⟩ := valid
    change ((Vector.ofFn (fun j => updateRow (rows j) (edit j) child.before
      (fun k => child.repair[k])))[i]).getD (cached i) = ((edit i).getD (rows i)).eval _
    simp only [Fin.getElem_fin, Vector.getElem_ofFn]
    rw [cachedOk i, updateRow_correct]
    congr 1
    funext id
    exact ih childValid id

/-- Direct edits plus all reverse-reachable ancestors in the *final* graph.
    This definition uses only the topology and dirty bits, independent of all values. -/
def Wave.dirty : Wave B n → Fin n → Bool
  | .leaves _ edit, i => (edit i).isSome
  | .layer child rows _ edit, i =>
    let row := (edit i).getD (rows i)
    (edit i).isSome || row.inputs.any (fun arg => match arg with
      | .fixed _ => false
      | .child id _ => child.dirty id)

theorem repair_marks_exact_closure (w : Wave B n) (i : Fin n) :
    w.repair[i].isSome = w.dirty i := by
  induction w with
  | leaves before edit => simp [Wave.repair, Wave.dirty]
  | layer child rows cached edit ih =>
    change ((Vector.ofFn (fun j => updateRow (rows j) (edit j) child.before
      (fun k => child.repair[k])))[i]).isSome = _
    simp only [Fin.getElem_fin, Vector.getElem_ofFn, Wave.dirty]
    have children : (Input.changed (fun k => child.repair[k])) =
        (fun arg => match arg with | .fixed _ => false | .child id _ => child.dirty id) := by
      funext arg
      cases arg with
      | fixed x => rfl
      | child k align => exact ih k
    simp only [updateRow]
    split <;> simp_all

/-- Publish resolved values and post-wave action rows to use as the next
    round's cache. No pending edits remain in the published snapshot. -/
def Wave.publish : Wave B n → Wave B n
  | .leaves before edit => .leaves (fun i => (edit i).getD (before i)) (fun _ => none)
  | w@(.layer child rows cached edit) =>
    let updates := w.repair
    .layer child.publish (fun i => (edit i).getD (rows i))
      (fun i => updates[i].getD (cached i)) (fun _ => none)

private theorem published_before (w : Wave B n) (i : Fin n) :
    w.publish.before i = w.repair[i].getD (w.before i) := by
  cases w with
  | leaves before edit => simp [Wave.publish, Wave.before, Wave.repair]
  | layer child rows cached edit => rfl

theorem publish_valid (w : Wave B n) (valid : w.valid) : w.publish.valid := by
  induction w with
  | leaves before edit => trivial
  | layer child rows cached edit ih =>
    obtain ⟨childValid, cachedOk⟩ := valid
    refine ⟨ih childValid, ?_⟩
    intro i
    change (Wave.layer child rows cached edit).repair[i].getD (cached i) =
      ((edit i).getD (rows i)).eval child.publish.before
    rw [show (Wave.layer child rows cached edit).repair[i].getD (cached i) = _ from
      repair_eq_unfolded (.layer child rows cached edit) ⟨childValid, cachedOk⟩ i]
    change ((edit i).getD (rows i)).eval child.unfolded = _
    congr 1
    funext id
    rw [published_before, repair_eq_unfolded child childValid]

/-- A canonical node is addressed within its depth. Action slots on different
    nodes remain distinct even when their destinations coincide. -/
structure EdgeKey where
  depth : Nat
  parent : Nat
  action : Nat
  deriving DecidableEq, Repr

structure Step where
  key : EdgeKey
  child : Nat

inductive Lane where
  /-- This lane acquired one fresh parent/action slot after its prefix. -/
  | accepted (prefixPath : List Step) (fresh : Step)
  /-- A lane that lost a reservation publishes no traffic, even on its prefix. -/
  | dropped (prefixPath : List Step)

def Lane.committedPath : Lane → List EdgeKey
  | .accepted pre fresh => pre.map Step.key ++ [fresh.key]
  | .dropped _ => []

def Lane.freshKey : Lane → Option EdgeKey
  | .accepted _ fresh => some fresh.key
  | .dropped _ => none

abbrev Visits := EdgeKey → Nat

def bumpVisit (c : Visits) (edge : EdgeKey) : Visits :=
  fun k => if k = edge then c k + 1 else c k

/-- Scan committed trajectories; increment only the parent/action rows visited. -/
def applyTraffic (c : Visits) (lanes : List Lane) : Visits :=
  lanes.foldl (fun acc l => l.committedPath.foldl bumpVisit acc) c

private theorem path_traffic (p : List EdgeKey) (c : Visits) (k : EdgeKey) :
    p.foldl bumpVisit c k = c k + p.count k := by
  induction p generalizing c with
  | nil => simp
  | cons a rest ih =>
    simp only [List.foldl_cons, ih, List.count_cons, bumpVisit]
    by_cases eq : k = a <;> simp_all [Nat.add_comm, Nat.add_left_comm, BEq.comm]

/-- In a batch, the increase on any one edge is its multiplicity in the
    successful full trajectories. This includes their traversed prefixes. -/
theorem traffic_eq_occurrences (lanes : List Lane) (c : Visits) (k : EdgeKey) :
    applyTraffic c lanes k = c k + (lanes.flatMap Lane.committedPath).count k := by
  induction lanes generalizing c with
  | nil => simp [applyTraffic]
  | cons l ls ih =>
    change applyTraffic (l.committedPath.foldl bumpVisit c) ls k = _
    rw [ih, path_traffic]
    simp [Nat.add_assoc]

/-- A new edge to an existing shared child consumes a slot and gets its own
    visit. All existing edges to that child keep their own traffic. -/
theorem independent_incoming (c : Visits) (visited other : EdgeKey)
    (distinct : other ≠ visited) (sharedChild : Nat) :
    let accepted := Lane.accepted [] ⟨visited, sharedChild⟩
    applyTraffic c [accepted] (Step.key ⟨other, sharedChild⟩) = c other ∧
      applyTraffic c [accepted] visited = c visited + 1 := by
  simp [applyTraffic, Lane.committedPath, bumpVisit, distinct]

theorem dropped_preserves_traffic (c : Visits) (prefixPath : List Step) :
    applyTraffic c [.dropped prefixPath] = c := rfl

/-- Wave budget counts new parent/action links. A destination may appear many
    times. The selector must establish that its accepted fresh keys are distinct. -/
def freshLinks (lanes : List Lane) := lanes.filterMap Lane.freshKey

theorem one_link_per_accepted (lanes : List Lane) :
    (freshLinks lanes).length = (lanes.filter (fun l => l.freshKey.isSome)).length := by
  induction lanes with
  | nil => rfl
  | cons l ls ih => cases l <;> simpa [freshLinks, List.filterMap_cons, Lane.freshKey] using ih

theorem alias_links_count_separately (first second : EdgeKey) (sharedChild : Nat)
    (distinct : first ≠ second) :
    let links := freshLinks [.accepted [] ⟨first, sharedChild⟩, .accepted [] ⟨second, sharedChild⟩]
    links.Nodup ∧ links.length = 2 := by
  simp [freshLinks, Lane.freshKey, distinct]

private def diamond : Wave Nat 1 :=
  let leaf := Wave.leaves (width := 1) (fun _ => 1) (fun _ => some 3)
  let middle := Wave.layer (width := 2) leaf
    (fun i => ⟨[.child 0 (fun v => if i.val = 0 then v else v + 4)], List.sum⟩)
    (fun i => if i.val = 0 then 1 else 5) (fun _ => none)
  .layer middle (fun _ => ⟨[.child 0 id, .child 1 id], fun xs => 10 * xs[0]! + xs[1]!⟩)
    (fun _ => 15) (fun _ => none)

/-- Updating the shared leaf must reach the unselected parent as well. -/
example : diamond.repair[0] = some 37 ∧ diamond.unfolded 0 = 37 := by decide

end SingleTree.Graph
