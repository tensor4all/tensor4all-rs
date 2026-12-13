- `tensor4all-partitionedtreetn` adds `OperatorApplication::Isometric`
  (tensor4all-meta#184), opt-in: `schedule_merge_refine`, the product scheduler
  and `patched_fourier_transform` (normalized only) can fit each input leaf and
  charge the error measured from the overlap `<y|A|x>` under the caller's
  isometry assertion (`SubsetOperatorOptions::unitary`), retrying with a tighter
  threshold and a larger zip-up start before
  `PartitionedTreeTNError::IsometricBudgetUnreachable`. The charge excludes the
  operator's own isometry defect and cannot resolve errors below about
  `sqrt(f64::EPSILON)` of a leaf's norm. A multi-axis isometric Fourier transform
  is applied axis by axis and never falls back to the fused operator.
  `tensor4all-treetn` adds `apply_linear_operator_to_indices_with_overlap_on_session`
  `ApplyOptions::initial_max_bond_dim` (the zip-up start cap of a fit), and
  `ApplyOptions::validate`, which checks the truncation settings before any
  tensor work.
