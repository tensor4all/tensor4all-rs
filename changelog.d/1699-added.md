- `tensor4all-treetci`: `TreeTciEvaluationMemo::evaluate_batch` evaluates a
  given batch through a caller-owned memo (#1699). `crossinterpolate2`
  evaluates its start pivots through the same path, so a hand-driven run
  (`add_global_pivots`, `evaluate_batch`, `set_max_sample_value`,
  `optimize_with_proposer`, `to_treetn`) reproduces it bit for bit, even when
  the target's last bits depend on the batch.
