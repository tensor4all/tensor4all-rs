# TreeACI product error check branch contraction (#2014)

## Decisions

- Specialize a two-input, degree-three node by contracting each child message
  into the matching input-core slice before combining the transformed slices.
  This removes the Cartesian child-state loop and reduces the per-probe node
  cost from `O(d chi^6)` to `O(d chi^4)` for equal bond dimensions.
- Keep the existing two-core chain specialization and use the generic path for
  other input counts and branch shapes. Count the reusable branch buffers in
  `max_working_bytes`, taking the maximum of mutually exclusive chain and
  branch temporaries.

## Verification conclusions and constraints

- The complete `tensor4all-treeaci` suite passed with the `Complex64`
  comparison and branch workspace-boundary coverage: 299 unit tests passed and 10 were ignored; 64
  integration tests passed and 4 were ignored; all 28 doctests passed. The
  scalar-level comparison covers `f32`, `f64`, `Complex32`, and `Complex64`
  with unequal parent dimensions and unequal child-message lengths. The new
  workspace test checks the branch temporary count, its inclusion in scratch
  bytes, and exact below/at-budget behavior. The degree-four product-check
  integration case matches a dense reference, and the public rustdoc now
  describes the implemented specialization and generic fallbacks.
- Both complete paired benchmark runs were clean. Every unchanged issue #2014
  acceptance threshold passed. The candidate added check means were 0.292 ms
  at input bond 2, 1.103 ms at bond 4, and 5.384 ms at bond 8. The extra time
  grew by 0.811 ms from bond 2 to 4, then 4.281 ms from bond 4 to 8. The bond-8
  unchecked case ends at the rank cap after two sweeps, so its 4.712 ms mean is
  affected by early termination and is not a useful denominator for a total
  runtime ratio.
- The optimization is shared by every caller of the checked Hadamard product.
  Degree-four nodes and other input counts retain the generic contraction; if
  they need a latency target, that work belongs in the shared checker as a
  generalized contraction plan. The randomized estimate remains a check, not
  a full-grid error bound.
- The generic path visits `d chi^(n(q+1))` output/site/child-combination
  tuples at a non-root node with `n` input cores and `q` children. At `d=2`
  and `chi=8`, the current fallback therefore visits 33,554,432 tuples for a
  two-input degree-four node and 268,435,456 for a three-input degree-three
  node, per node and probe. These counts are from the loop bounds, not timing
  measurements; a generalized contraction order still needs dedicated shape
  tests and workspace validation.
- Detailed paired confidence intervals and stopping diagnostics are in
  [`../experiments/issue-2014-product-error-check/README.md`](../experiments/issue-2014-product-error-check/README.md)
  and [`../experiments/issue-2014-product-error-check/measurement.json`](../experiments/issue-2014-product-error-check/measurement.json).
