- `tensor4all-treetn`: `TreeTNCachedEvaluator::evaluate_candidates_typed` sizes its
  internal batches by the 32 MiB estimate of its own message buffers instead of the
  flat path's point limit (#1970). With default options it takes 0.21 to 0.45 times as
  long at bond dimension 64 and 0.52 to 0.89 times at 128. An explicit
  `max_batch_points` and the batches of `evaluate_batched_typed` are unchanged.
