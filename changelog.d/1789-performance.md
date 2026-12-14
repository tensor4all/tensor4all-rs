- `tensor4all-partitionedtreetn`: with several lanes, `MergePolicy::Tolerance`
  levels that choose their output split adaptively now merge the candidates of one
  region in parallel (#1789). Results are unchanged. A region holds up to `1 + D`
  candidates at once for `D` coordinate axes, so peak memory can rise; use
  `max_parallel_leaf_applications` to bound the merges that run at once, or one lane
  for the previous memory use.
