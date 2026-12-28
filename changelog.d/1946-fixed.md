- `tensor4all-partitionedtreetn`: `PartitionedTreeTN::try_map_patches`, its
  `_on_lanes` and `_on_session` forms and `try_map_partitions_on_lanes` return
  the `OverlappingProjectors` error when two outputs of one partition
  have equal projectors. They kept only the last of these patches before,
  without an error. `from_subdomains` keeps its documented replacement rule.
