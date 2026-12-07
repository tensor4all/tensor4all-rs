- `tensor4all-partitionedtreetn`: `rebuild_masked_tree` and
  `rebuild_masked_tree_on_session` now return `data.clone()` when the projector
  is empty instead of rebuilding via `TreeTN::from_tensors`, preserving
  canonical and orthogonality metadata on the stored `TreeTN` (#1653).
  Refs tensor4all/tensor4all-rs#1649
