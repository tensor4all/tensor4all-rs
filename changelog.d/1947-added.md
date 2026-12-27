- `tensor4all-partitionedtreetn`: `PartitionedTreeTN::sum(terms, center, &options)` and
  `sum_on_lanes` add any number of partitions in one call (#1874). All patches of one
  projector key are summed at once and truncated with `PartitionedSumOptions::truncation`;
  `PartitionedSumOptions::group_sum` picks the sum of each key by its number of terms, as
  in the contraction calls, and defaults to an exact sum. A key held by one term is copied
  unchanged. Use it in place of a chain of `add_truncated`, which truncates a key again
  after each term.
