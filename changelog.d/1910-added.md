- `tensor4all-partitionedtreetn`: `patch_distances_borrowed` and
  `patch_distances_borrowed_on_lanes` compute per-patch distances over borrowed
  patches, for example `partition.iter().filter(..)`, without building temporary
  partitions (#1720). `KeySet::Identical` refuses a key that only one side holds,
  as `PartitionedTreeTN::patch_distances` does; `KeySet::Union` reads the absent
  patch as zero, so the key contributes the norm of the patch that is present.
