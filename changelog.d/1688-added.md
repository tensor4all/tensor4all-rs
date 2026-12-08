- `tensor4all-treetci`: added `TreeTciEvaluationMemo<T>`, a caller-owned
  evaluation memo handle (`new`, `stats`, `clear`, `optimize_with_proposer`,
  `optimize_with_proposer_with_rng`, `to_treetn`) that keeps the target
  evaluation cache configured by `TreeTciOptions::evaluation_cache_bytes` alive
  across continued optimization calls and final `to_treetn` materialization
  (#1684). When `evaluation_cache_bytes` is `None`, behavior matches the
  uncached standalone entry points.
