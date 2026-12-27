- `tensor4all-partitionedtreetn`: automatic refinement in
  `PartitionedTreeTN::contract`, `PartitionedTreeTN::contract_on_lanes`,
  `contract_adaptive`, and `contract_adaptive_selected` now uses the common
  refinement of the overlapping output projectors instead of their full
  Cartesian product (#1945). Contractions of unequal-depth partitions whose
  common refinement fits within `AUTOMATIC_REFINEMENT_LIMIT` (4096) now succeed
  even when the Cartesian product exceeded it; `contract` and
  `contract_on_lanes` refine each operand onto the common refinement of its own
  filtered output projectors (falling back to that side's Cartesian grid when
  `item_sites` names an index left unprojected by a cell), while adaptive
  contraction refines onto the common refinement of the overlapping output
  projectors. For overlapping inputs within the limit where a complement cell
  leaves two or more fixed indices unprojected relative to another output
  projector, patch keys are coarser and results can differ in rounding from the
  previous Cartesian-grid refinement.
