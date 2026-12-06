- `tensor4all-partitionedtreetn`: `PartitionedTreeTN::try_map_patches`, `try_map_patch_groups`
  and their `_on_lanes` variants now return the new
  `PartitionedTreeTNError::CoverageSiteSpaceChanged` (#1657) when the partition has explicit
  `coverage()` that cannot be transported to the mapped site space; before, the coverage was
  silently dropped to `None`. Migration: call the new `PartitionedTreeTN::clear_coverage()`
  before mapping to opt out of coverage explicitly, then re-attach it with `with_coverage()`
  if needed.
