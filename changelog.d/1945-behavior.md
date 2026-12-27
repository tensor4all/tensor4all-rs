- `tensor4all-partitionedtreetn`: automatic refinement in
  `PartitionedTreeTN::contract`, `PartitionedTreeTN::contract_on_lanes`,
  `contract_adaptive`, and `contract_adaptive_selected` now uses the common
  refinement of the overlapping output projectors instead of their full
  Cartesian product, ordered by logical `(node, side, axis)` position so
  layouts are independent of `DynIndex` allocation IDs and `item_sites` (#1945).
  Contractions of unequal-depth partitions whose common refinement fits within
  `AUTOMATIC_REFINEMENT_LIMIT` (4096) now succeed even when the Cartesian
  product exceeded it; `contract` and `contract_on_lanes` refine each operand
  onto the common refinement of its own filtered output projectors, while
  adaptive contraction refines onto the common refinement of the overlapping
  output projectors. In `contract_on_lanes`, `item_sites` stays a scheduling
  hint: groups that leave an item site unprojected are bundled under the `None`
  key without changing the layout, and `InvalidItemSites` is returned when no
  output group projects a requested site. For overlapping inputs within the
  limit where a complement cell leaves two or more fixed indices unprojected
  relative to another output projector, patch keys are coarser and results can
  differ in rounding from the previous Cartesian-grid refinement. For refined
  contractions that carry coverage, `coverage()` now returns the original
  derived coverage list rather than the grid-split list (covering the same or
  a larger region).
