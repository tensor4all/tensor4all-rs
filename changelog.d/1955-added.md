- `tensor4all-treetn`, `tensor4all-partitionedtreetn`: a truncation can report the
  Frobenius norm that it discarded, and which part of it only `max_bond_dim`
  caused (#1937). `truncate_with_report` and `truncate_with_report_on_session` of
  `TreeTN` and `SubDomainTreeTN` return a `TruncationReport` with one entry per
  sweep step, `error_bound()` and `relative_error_bound()`.
  `truncate_adaptive_with_report_on_lanes` and
  `truncate_adaptive_with_report_on_session` return a `PartitionTruncationReport`
  with one record per input patch. `by_max_bond_dim` is zero when a rank only
  equals the cap, so a caller can tell a harmless cap from a cut. The truncated
  results are those of the functions without a report. `tensor4all-core` adds
  `DiscardedNorm` and the field `FactorizeResult::discarded_norm`.
