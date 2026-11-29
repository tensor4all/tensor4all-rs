- `tensor4all-partitionedtreetn`: `PartitionedTreeTN::try_map_patches` now matches
  `try_map_patch_groups` on unchanged or compatible site spaces (#1549, #1548).
  When `self.coverage()` is `Some(cov)` and `cov` remains valid on the mapped site
  space, `try_map_patches` preserves `Some(cov)` and returns
  `PartitionedTreeTNError::OutsideCoverage` if any mapped patch projector reaches
  outside `cov`, instead of dropping coverage to `None` whenever a projector changes.
