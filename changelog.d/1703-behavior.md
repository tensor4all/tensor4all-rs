- `tensor4all-partitionedtreetn`: For an empty partition with recorded site
  indices, `PartitionedTreeTN::to_dense` now returns an all-zero tensor whose
  `external_indices()` lists those indices and whose `dims()` lists their
  dimensions. Previously both lists were empty and the result was a rank-0
  zero (#1703). An empty partition without recorded indices still returns a
  rank-0 zero when coverage permits materialization. Callers that need a
  scalar zero for every empty partition can check `is_empty()` first.
