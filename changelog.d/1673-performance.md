- `tensor4all-partitionedtreetn` reduces transient peak memory in
  `schedule_merge_refine_uniform` and `schedule_merge_refine_uniform_on_lanes`
  (#1673): `build_level_jobs` shares immutable sibling subdomains across child
  butterfly jobs via `Arc` instead of cloning them per child output key,
  `UniformMergeRefineOptions::compute_error_bound` (default `true`) lets callers
  skip cloning the uncompressed sum and evaluating `difference_norm` when
  `error_bound` is not needed, and independent spectator groups stream in
  batches of `(lanes.lane_count() / patches_per_spectator).max(1)` so
  intermediate levels are dropped between batches while preserving bit-identical
  outputs and reports across lane counts.
