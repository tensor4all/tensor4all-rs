- `tensor4all-partitionedtreetn`: `PartitionedTreeTN::to_dense` now returns an
  all-zero dense tensor over the partition's recorded site-index layout when
  empty and metadata is present, instead of a rank-0 zero tensor (#1703).
  Empty partitions created without patches (such as `PartitionedTreeTN::new()`)
  still return a rank-0 zero tensor. Callers that previously relied on an
  emptied partition returning a rank-0 scalar from `to_dense` should check
  `is_empty()` or construct a fresh `PartitionedTreeTN::new()` instead.
