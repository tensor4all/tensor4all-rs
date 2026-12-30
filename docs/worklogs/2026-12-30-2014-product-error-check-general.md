# TreeACI generalized product error check (#2014)

## Decision and implementation

- Kept the two-input/two-child branch specialization and the two-input chain
  fast path. Replaced only the generic local fallback with a sequential
  contraction that absorbs child messages into the first input core, then
  merges the remaining input cores.
- Reused coordinate buffers in the production kernel. The generic old
  Cartesian contraction remains available under tests as a numerical oracle.
- Extended the workspace estimate to include the largest simultaneously live
  pair of sequential intermediate arrays. The estimate uses the actual bond
  dimensions; copied cores and retained messages are counted separately.
- Added comparisons with the old contraction for `f32`, `f64`, `Complex32`,
  and `Complex64`, covering one to three inputs, two and three child messages,
  unequal input/edge dimensions, multiple physical sites, root and non-root
  nodes. Added exact below/at workspace-budget coverage and dense-reference
  integration cases for two inputs at a degree-four hub and three inputs at a
  degree-three hub.

## Cost and evaluation

For uniform bond dimension `chi`, local physical dimension `d`, and `q` child
messages, the non-root sequential schedule costs `O(d chi^(q+1))` for one input
and `O(d chi^(2 + q(n-1)))` for `n>=2, q>=1`; with no children and `n>=2`, it
costs `O(d chi^n)`. At the root, the costs are `O(d chi^q)` for one input,
`O(d chi^(1 + q(n-1)))` for `n>=2, q>=1`, and `O(d)` for `n>=2, q=0`. These
are schedule-specific leading operation counts, not lower bounds over all
contraction orders. Different orders can change the exponent and workspace.

The test-only three-input/degree-three prototype measured `0.87160 ms` at
`chi=4` and `156.61 ms` at `chi=8`, about `180x` (`chi^7.5`), while its leading
operation formula predicts a `chi^6` ratio of `64x`. This measured wall-time
ratio includes prototype per-output coordinate-vector allocations and
finite-size/cache effects; it is not an inherent lower bound. The production
kernel reuses coordinate buffers. A better contraction order may reduce the
exponent, but the prototype's timings do not prove an optimality result.

The old three-input `chi=8` contraction was not run. `16.318 s` is an
**estimate** from the `chi=4` mean (`31.872 ms`) scaled by `512`, the old
`chi^9` loop-count ratio. Scaling the `chi=4` Criterion interval gives
`16.271–16.356 s`, not a `chi=8` measured interval. The corresponding `104.2x`
comparison is an estimate as well.

The protocol, clean-run report, full timing table, and raw Criterion output are
in [`../experiments/issue-2014-product-error-check-general/README.md`](../experiments/issue-2014-product-error-check-general/README.md).

## Verification

- `cargo test --release --locked -p tensor4all-treeaci`: 302 unit tests passed,
  11 ignored; 65 integration tests passed, 4 ignored; 28 doctests passed.
- `cargo clippy --locked -p tensor4all-treeaci --all-targets -- -D warnings`:
  passed.
- `python3 scripts/repository-rules-review.py --base origin/main --worktree
  --dry-run --file-growth`: pass, no findings.
- `python3 scripts/test-repository-rules-review.py`: 131 tests passed.
