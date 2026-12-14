- `tensor4all-partitionedtreetn`: patch volumes are computed and summed in `f64`, so
  `BudgetAllocation::Volume` truncations no longer fail with
  `PartitionedTreeTNError::VolumeOverflow` on partitions whose patches leave more
  unprojected bits than the word width (a rank-one chain of 70 binary sites sufficed);
  only a volume beyond the finite `f64` range still errors. Volume sums are accumulated
  in patch-logical order, so a reference truncation on lanes stays bit-identical across
  lane counts and `item_sites` groupings (#1735).
