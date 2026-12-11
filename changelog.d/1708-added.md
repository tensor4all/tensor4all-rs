- `tensor4all-partitionedtreetn`: `truncate_adaptive_with_reference` and `truncate_adaptive_with_reference_on_lanes` (#1708).
  Truncate a `PartitionedTreeTN` with volume-proportional budgets against a caller-supplied `(reference_norm_squared, total_volume)`, matching `truncate_adaptive(..., BudgetAllocation::Volume, ...)` across disjoint partition pieces.
