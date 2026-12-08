- `tensor4all-partitionedtreetn`: `truncate_toward_allowance` now budgets
  `allowance / sqrt(edges)` per bond instead of `allowance / (2 * edges)` when
  compressing merged patches during reconstruction, merge-refine, and sibling
  merging, retrying with halved per-bond cutoffs (up to six attempts) whenever
  the measured explicit difference residual exceeds `allowance` and falling
  back to the unmodified input otherwise (#1678). All L2 error bounds
  (`error_bound <= absolute_tolerance`) are preserved while avoiding
  over-conservative truncation and inflated transient bond dimensions on long
  chains.
