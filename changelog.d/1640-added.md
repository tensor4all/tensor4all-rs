- `tensor4all-treetn`: add explicit-session variants
  `TreeTN::pairwise_sum_on_session`, `TreeTN::pairwise_sum_fit_on_session`, and
  `fit_sum_with_report_on_session` (#1640). All additions, truncations,
  canonicalizations, environment contractions, local factorizations, residual
  norms, and convergence log-norm checks run on the caller-owned `Session`
  without entering the process-global backend, matching the global-context
  methods.
