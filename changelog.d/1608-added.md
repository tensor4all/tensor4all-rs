- `tensor4all-treetn`: `apply_linear_operator_certified_to_indices_on_session` applies an
  operator with a certified error bound on a caller-owned session (#1608). The
  `apply_linear_operator_to_indices_on_session` entry now accepts Fit, and its
  Naive, Zip-up, and Fit methods handle partial operators with spectator sites.
  The `_with_engine` merge-refine and patched Fourier entries of
  `tensor4all-partitionedtreetn` and `tensor4all-quanticstransform` now also accept
  `OperatorApplication::Measured` (Naive, Zip-up, Fit) and `OperatorApplication::Certified`.
  Measured with SRC returns `InvalidOptions` on these entries for now.
