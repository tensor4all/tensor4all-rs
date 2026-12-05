- `tensor4all-treetn` & `tensor4all-partitionedtreetn`: replace `LinsolveOptions::check_residual: bool`
  with `LinsolveOptions::residual_check: ResidualCheck` (`Off` or `Full { apply: ApplyOptions<()> }`,
  defaulting to `Full { apply: ApplyOptions::naive() }`), and change `PartitionedLinsolveResult::residual`
  to `Option<f64>` and `patch_residuals` to `Vec<(Projector, Option<f64>)>` (#1622).
  Update callers passing `with_residual_check(bool)` to pass `ResidualCheck::Off` or
  `ResidualCheck::full(...)`, and handle `Option<f64>` on `PartitionedLinsolveResult`.
