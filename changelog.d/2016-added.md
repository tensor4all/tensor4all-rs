- `tensor4all-partitionedtreetn`: `add_with_patching_with_report` and
  `contract_adaptive_with_report` now report the Frobenius norm discarded by
  their reported truncations and the share forced by `max_bond_dim` (#1937).
  `PatchCapRecord` adds `input_norm`, `discarded_norm` (`DiscardedNorm`), and
  `relative_error_bound()`. `PatchingReport` adds `dropped_patches`,
  `input_norm()`, `error_bound()`, and `relative_error_bound()`. In
  `add_with_patching_with_report`, split-projection compressions, closing
  sweeps, and dropped patches combine over the split tree into a bound from the
  exact combined inputs to the returned partition. In
  `contract_adaptive_with_report`, post-sum group truncations, closing sweeps,
  and dropped patches are covered; pairwise contraction error and operand
  split-projection error are not. The plain entry points keep their signatures,
  results, and cost.
