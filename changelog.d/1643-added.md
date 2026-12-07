- `tensor4all-partitionedtreetn` adds `GroupSum` (`Exact(SumEngine)`,
  `Pairwise { order }`, `FitWithPairwiseSeed { order, sweeps }`) and
  `PartitionedContractionOptions::group_sum` (deprecating `sum_engine` for one
  release) so `PartitionedTreeTN::contract`, `contract_selected`, and their
  `_on_lanes` variants can sum multiple contributions to one output projector
  approximately using `TreeTN::pairwise_sum(_on_session)` or
  `TreeTN::fit_sum_with_pairwise_seed(_on_session)` (#1643).
