- `tensor4all-partitionedtreetn`: `schedule_merge_refine` merges the deepest input
  patches first (#1852). With uneven input patches it used to sum patches that do
  not touch, which made the intermediate bonds much larger than the final one. A
  shallow patch now waits until its neighbours have merged up to its depth. Uniform
  input partitions give the same schedule as before. For uneven ones the output
  differs within the tolerance, and its ranks and output splits can change. The
  uniform scheduler (`UniformMergeRefineOptions`) is not affected.
