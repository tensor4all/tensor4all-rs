- `tensor4all-partitionedtreetn`, `tensor4all-quanticstransform`:
  `schedule_merge_refine_uniform_on_lanes` and
  `patched_fourier_transform_uniform_on_lanes` now reject multi-lane executors
  containing any non-serial CPU engine (`num_threads() != 1`) with
  `PartitionedTreeTNError::InvalidOptions` (wrapped in
  `QuanticsTransformError::Reconstruction` by the Fourier front end), matching
  the other merge-refine `_on_lanes` entries (#1771). Previously, passing two
  or more lanes with a threaded engine returned `Ok`. Single-lane executors may
  still use a threaded engine; the shared precondition is documented on
  `MergeRefineOptions::max_parallel_leaf_applications`.
