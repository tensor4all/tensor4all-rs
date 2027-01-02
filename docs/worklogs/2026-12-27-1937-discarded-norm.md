# Report the norm that a truncation discards (#1937)

## Decisions

- **The error bound is the sum of the step losses, not the root of the sum of
  squares.** Each sweep step is an orthogonal projection of the whole network, so
  the triangle inequality makes the sum a bound. The one-directional sweep of
  `SimpleTensorTrain` allows the root of the sum of squares, because its
  projectors are nested. The tour of a tree is different: return visits and steps
  on different branches act on overlapping parts. In a dense numerical model of
  the tour, with random tensors of 5 or 6 sites of dimension 3 and a cap of 2,
  the error was up to 1.6 % above the root of the sum of squares for a chain
  swept from its middle, and up to 0.6 % for a branching tree. The error was 0.51
  to 0.67 of the sum. The steps are public, so a caller who prefers the estimate
  can compute it.
- **The share of the cap is attributed step by step.** It is the norm that the
  policy would have kept at that step. A comparison with a truncation without the
  cap would need that second truncation.
- **The number travels in `FactorizeResult`.** The sweep is generic over the
  tensor type, and only the SVD sees all singular values. The Gram-matrix route of
  `factorize_auto` sets no value, because the square roots of its small
  eigenvalues are rounding noise. The truncation sweep does not use that route.
- **A patch with implicit-identity nodes refuses a report.** Its norm depends on
  site dimensions that the patch does not store.

- **Patching reports reuse `DiscardedNorm` without changing signatures.**
  `PatchCapRecord` and `PatchingReport` are already `#[non_exhaustive]` and not
  generic over node names `V`, so the discarded norm (`DiscardedNorm`),
  `input_norm`, `dropped_patches`, `error_bound()`, and `relative_error_bound()`
  are added directly without breaking existing callers or introducing a new
  public type.
- **Split-projection errors in `add_with_patching_with_report` combine over the
  split tree.** Each `project_if_present` step runs a `64 * epsilon` round-off
  compression on a disjoint child. Recording that bound in a private split tree
  (triangle inequality along ancestor edges, `hypot` across disjoint children)
  gives a true upper bound without inflating individual leaf records.
- **`contract_adaptive_with_report` documents its uncovered stages.** Group
  post-sum truncations are added to the closing truncation by the triangle
  inequality, and a patch dropped by the closing drop contributes its whole norm
  (plus any group truncation bound) and zero cap share; an earlier group
  truncation's cap share is kept in quadrature. Pairwise contraction error (fit,
  randomized sketch, truncating zip-up) and operand projection compression
  during group splits are not covered yet, and the docs say so explicitly.

- **`compress_chain_with_report_on_session` reuses `TruncationReport<usize>`.**
  `TreeTN::compress_chain_on_session` compresses by SVD (not LU) in a single
  unidirectional sweep, so every step is an orthogonal projection of the whole
  chain and `TruncationReport::error_bound()` is a true upper bound. There is
  no process-global sibling of `compress_chain_on_session`.

## Verification conclusions and constraints

- The tests compare every step with known singular values, and the bound with the
  dense distance, for chains and branching trees, real and complex.
- Not covered yet: the process-global `truncate_adaptive*` functions,
  `truncate_adaptive_with_reference_on_lanes`, `truncate_in`, and the zip-up
  and fit contractions.
