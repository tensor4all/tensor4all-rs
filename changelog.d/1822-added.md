- `tensor4all-partitionedtreetn` adds `UniformMergeRefineOptions::max_parallel_merges`
  (#1814): an `Option<NonZeroUsize>` cap on the butterfly-level jobs that
  `schedule_merge_refine_uniform_on_lanes` (and so
  `patched_fourier_transform_uniform_on_lanes`) runs at once, separate from the
  Stage 0 cap `max_parallel_leaf_applications`. It covers the butterfly merges
  and, under `MergeBudget::Volume`, the drop judge's jobs. The default `None`
  keeps today's behavior, and results are bit-for-bit identical for every value.
