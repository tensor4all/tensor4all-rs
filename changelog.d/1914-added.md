- `tensor4all-treetn`: `apply_linear_operator_sum_to_indices_on_session` compresses the sum of
  the images of several states under one operator, `sum_p A X_p`, with SRC, without
  forming the sum of the states or a full product (#1867). `SrcOptions::cached_terms` trades
  time for memory. A sum whose images cancel below the adaptive tolerance fails with
  the new `SrcSumBelowRounding`, also a new variant of `TreeTNOperationError` and
  `LinearOperatorIndexApplyError`.
