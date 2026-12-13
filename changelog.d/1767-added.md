- `tensor4all-partitionedtreetn` adds `MergeRefineOptions::output_split_depth`
  (tensor4all-meta#184): each coordinate group's output splits only to this
  depth while input siblings keep merging, so `Some(2)` with two groups gives
  the shallow four-corner layout. Under `MergePolicy::Tolerance`,
  `schedule_merge_refine_on_lanes` now also runs the sibling-pair merges of
  every level that needs no adaptive probe on all lanes at once (bounded by
  `max_parallel_leaf_applications`), with results bitwise identical to the
  serial schedule.
