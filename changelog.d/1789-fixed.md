- `tensor4all-partitionedtreetn`: `schedule_merge_refine_on_lanes` under
  `MergePolicy::Tolerance` reports the same `dropped_error` bits as the serial
  schedule, and the same first error when several merges fail with more than one
  coordinate axis (#1789).
