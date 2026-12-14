- `tensor4all-treetci`: `TreeTciBatchEvaluator<T>` and the entries `crossinterpolate2_with_evaluator`,
  `TreeTciEvaluationMemo::optimize_with_evaluator` and `to_treetn_with_evaluator` (#1759). An
  evaluator receives each edge candidate matrix as a `CandidateRequest` (left and right
  `CandidateSide`s, with `CandidateEntries::All` or, for memo misses, `Pairs`) instead of flat
  points, so a target built from tensor networks on the same tree can contract each distinct left
  and right candidate once. Only `evaluate_points` is required; the default `evaluate_candidates`
  reproduces the closure entries bit for bit. The closure entries are unchanged.
