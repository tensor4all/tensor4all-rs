- `tensor4all-treetn`: `TreeTN::compress_chain_with_report_on_session` reports
  the Frobenius norm discarded by each SVD step and the share forced by
  `max_bond_dim`, reusing `TruncationReport<usize>` with no new public type
  (#1937). Because the chain sweep moves in one direction only,
  `error_bound()` is a true upper bound on the distance to the input.
  `compress_chain_on_session` keeps its signature, results, and cost.
