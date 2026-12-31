# TreeACI product error check (#1983)

## Decisions

- Add a separate checked product entry point so callers cannot accidentally
  apply the product estimate to an arbitrary elementwise callback. A failed
  estimate returns a typed error and never retries the ACI run.
- Normalize the sampled residual by the sampled norm of the exact product.
  Using the approximation norm could make a near-zero result hide a missed
  product. A zero or non-finite product norm is an error.
- Contract factorized Rademacher probes site by site and keep the ACI random
  stream separate. Share per-index probe generation with SRC in the core crate;
  this leaves room for later block-probe work without deciding its design here.
- Keep `hadamard_many` unchanged and unchecked. The optional check copies local
  cores under the existing working-memory limit, but does not build a product
  network or dense global tensor.

## Verification conclusions and constraints

- The fixed-seed Guard-miss regression, a nonzero-initial-guess peak case,
  exact `f32`, small and large `f64` scales, invalid options, a zero product,
  three-input `Complex32`, and rank-2 branching-tree comparisons pass. Disabling
  the error rejection in the mutation check made the Guard-miss regression
  fail. The final ratio comparison also has a regression for a nonzero value
  whose reported floating-point ratio underflows to zero.
- Final TreeACI suite: 297 unit tests passed and 10 were ignored; 63 integration
  tests passed and 4 were ignored; 28 doctests passed. Core probe tests (3), core
  doctests (483), and the treetn SRC probe suite (29) passed. Clippy passed for
  all targets in the three affected crates, and formatting and the generated API
  inventory passed. Clippy reported only the existing unused `dyn-clone`
  dependency warning in `tensor4all-core/Cargo.toml`.
- Review follow-up: exact `f64` products now pass at zero relative tolerance,
  while the fixed-seed nonzero-residual regression verifies that a nonzero
  residual still fails at that tolerance. The review's branching-tree note was
  measured with a 15-node, bond-8 tree: the checked call took 1.308 s versus
  4.698 ms unchecked (278.35x total runtime). This exposed the generic
  Cartesian node cost `O(d chi^6)` for two inputs and degree three; sequential
  child/core contraction would be `O(d chi^4)`. At the #1983 review point it
  remained a follow-up; issue #2014 later implemented this path in the shared
  checker and remeasured it. See
  [`../experiments/issue-2014-product-error-check/README.md`](../experiments/issue-2014-product-error-check/README.md).
- The updated clean isolated benchmark measured 2.90% on the chain and 2.27%
  on the bond-2 branching tree (the confidence intervals overlap), and 278.35x
  total runtime on the bond-8 tree. See
  [`../experiments/issue-1983-product-error-check/README.md`](../experiments/issue-1983-product-error-check/README.md)
  and its machine-readable measurement summary.
- The estimate is not an error bound. An error spread nearly uniformly over a
  large grid can be underestimated by independent signs; block probes remain a
  separate follow-up design question. Repository-rules review, final diff
  review, publication, hosted CI, and review remain outstanding.
