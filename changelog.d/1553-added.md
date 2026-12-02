- `tensor4all-partitionedtreetn`: `PartitionedTreeTN::try_map_patches_on_lanes` and
  `try_map_patch_groups_on_lanes` map individual patches or `group_by` patch groups
  across caller-owned `TenferroLanes`, passing an explicit per-lane `&mut Session<'_>`
  to each callback (#1553, #1495, #1498). Both methods match serial `try_map_patches`
  and `try_map_patch_groups` bit-for-bit across lane counts, assembling outputs and
  reporting the first typed `PartitionedTreeTNError` in canonical projector order while
  preserving compatible coverage semantics.
