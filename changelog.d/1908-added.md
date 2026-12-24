- `tensor4all-treetn`: `FitOptions::with_residual_check` and
  `ContractionOptions::with_residual_check` check a Fit contraction or a sum fit
  after its last sweep (#1908). With `ResidualCheck::random_probe(rank, samples,
  seed, tol)` the check estimates the relative residual from random tensor trains
  without forming the product or the sum. `fit_sum_with_report` returns the
  estimate and the verdict as a `FitResidualReport` in its report; entries that
  return a bare network return `TreeTNOperationError::FitResidualCheckFailed`
  when the estimate reaches `tol`. The check is off by default.
  `tensor4all-partitionedtreetn` applies it to each pair's Fit and names the
  output patch in `PartitionedTreeTNError::FitResidualCheckFailed`.
