- `tensor4all-treetci` adds `CandidateRequest::try_new` (#1481): a fallible
  public constructor that checks every invariant TreeTCI guarantees for the
  requests it builds (sites cover `0..local_dims.len()` once, one value per
  site, values below their site's dimension, pairs in range, a non-empty
  request), so a recorded request can be replayed against a
  `TreeTciBatchEvaluator` outside a TreeTCI run. The crate-internal `new`
  is unchanged.
