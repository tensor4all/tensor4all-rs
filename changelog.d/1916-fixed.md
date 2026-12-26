- `tensor4all-treetn`: `apply_linear_operator_sum_to_indices_on_session` refuses two more
  sums that are lost in rounding with `SrcSumBelowRounding` (#1867): a sum of exactly zero
  after sketches that were only close to zero, and a cancelling single-precision sum on
  a network of one node, whose rounding error was estimated for double precision.
