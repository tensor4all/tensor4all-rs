- `tensor4all-treetn`: adds `_with_report` siblings for zip-up and fit
  contractions (`contract_zipup_with_report`, `contract_fit_with_report`,
  `contract_fit_from_initial_with_report`, and
  `contract_fit_from_initial_with_report_on_session`) returning
  `LocalTruncationReport<V>` for zip-up (no error bound) and
  `FitContractionReport<V>` for fit (`error_lower_bound()` from the last step
  of the last sweep, never an upper bound) (#1937). Both share
  `LocalTruncationStep<V>`. `tensor4all-core`'s `factorize_gram` now attaches
  `discarded_norm` from the dropped eigenvalues it already computes so the
  reporting path keeps the exact same route as the plain functions.
