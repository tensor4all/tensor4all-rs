- `TreeTNCachedEvaluator` groups the points of a batch by one packed `u64` per
  subtree whenever the subtree's site values fit in 64 bits, and builds the
  cached `IndexKey` only for each distinct assignment (#1475). Wider subtrees
  keep the previous `IndexKey` path. Evaluated values are bit-identical. On a
  three-branch comb of complex binary-site tensors (bond 16, 13 sites per
  branch, release, one thread, own harness `examples/bench_cached_evaluator_keys.rs`)
  the time per point drops from 12.3 to 8.9 µs on a plane and from 13.3 to
  9.8 µs on TCI-like batches; at bonds up to 468 it is unchanged.
