- `tensor4all-partitionedtreetn`: `schedule_merge_refine_uniform_on_lanes` (and so
  `patched_fourier_transform_uniform_on_lanes`) now sizes its spectator batches
  for `min(max_parallel_merges, lane count)` concurrent butterfly jobs instead
  of every lane (#1826), so a small `max_parallel_merges` also keeps fewer
  intermediate trees resident. `None`, or a cap at or above the lane count,
  batches as before; results and reports are unchanged.
