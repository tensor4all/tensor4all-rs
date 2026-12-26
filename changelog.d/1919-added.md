- `tensor4all-partitionedtreetn`: `PartitionedTreeTN::try_map_partitions_on_lanes`
  maps the patches of several partitions in one lanes call and returns one
  validated partition per input, in input order. Every patch is one lane item,
  so no input waits for the slowest patch of another, and outputs of different
  inputs may carry the same projector. The callback also receives the position
  of the patch's partition, so one call can apply a different map to each input.
