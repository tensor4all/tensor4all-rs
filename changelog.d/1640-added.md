- `tensor4all-treetn`: add explicit-session variants
  `TreeTN::pairwise_sum_on_session`,
  `TreeTN::fit_sum_with_pairwise_seed_on_session`, and
  `fit_sum_with_report_on_session`, and rename `TreeTN::pairwise_sum_fit` to
  `TreeTN::fit_sum_with_pairwise_seed` (#1640; the old name is removed in
  #1642, as the crate is in early development without deprecation windows).
  All additions, truncations, canonicalizations, environment contractions,
  local factorizations, residual norms, and convergence log-norm checks run on
  the caller-owned `Session` without entering the process-global backend,
  matching the global-context methods.
