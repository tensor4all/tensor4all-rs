- `tensor4all-treetn`: `TreeTNOperationError` has the new variant
  `FitResidualCheckFailed`, `FitOptions` and `ContractionOptions` have the new
  field `residual_check: ResidualCheck`, and `FitSumResult` has the new field
  `residual_check: Option<FitResidualReport>` (#1908). An exhaustive `match` or a
  struct literal without `..` must add them.
