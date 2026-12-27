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

## Verification conclusions and constraints

- The tests compare every step with known singular values, and the bound with the
  dense distance, for chains and branching trees, real and complex.
- Not covered yet: the process-global `truncate_adaptive*` functions,
  `truncate_in`, the zip-up and fit contractions, `compress_chain_on_session`, and
  the reports of `add_with_patching_with_report` and
  `contract_adaptive_with_report`.
