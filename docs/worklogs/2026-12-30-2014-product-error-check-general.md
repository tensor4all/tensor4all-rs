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

The paired production benchmark measured three inputs and two child messages
at `145.395 µs` for `chi=4` and `6.972 ms` for `chi=8`, a `47.96x` increase
(about `chi^5.58`). The prototype measured `872.650 µs` and `156.615 ms`, a
`179.5x` increase (about `chi^7.49`). The formula predicts a `chi^6` work
ratio of `64x`. Prototype per-output coordinate-vector allocations likely
contributed to its higher timing ratio; the production kernel reuses
coordinate buffers. These timings do not separate that allocation effect from
other implementation and cache differences.

The old three-input `chi=8` path was not timed. The earlier `16.318 s` value
is an **estimate** from an earlier `chi=4` mean of `31.872 ms` scaled by 512;
its `16.271–16.356 s` range is not a measured confidence interval. In the
paired production run, the old path's `chi=4` mean was `30.999 ms`, giving an
updated `15.872 s` estimate and a scaled `15.838–15.907 s` range. The old
`chi=8` case remains unmeasured.

The timing table and per-case mean, 95% interval, and sample count are in
[`../experiments/issue-2014-product-error-check-general/README.md`](../experiments/issue-2014-product-error-check-general/README.md)
and [`results.csv`](../experiments/issue-2014-product-error-check-general/results.csv).

## Verification

- `cargo test --release --locked -p tensor4all-treeaci`: 302 unit tests passed,
  11 ignored; 65 integration tests passed, 4 ignored; 28 doctests passed.
- `cargo clippy --locked -p tensor4all-treeaci --all-targets -- -D warnings`:
  passed.
- `python3 scripts/repository-rules-review.py --base origin/main --worktree
  --dry-run --file-growth`: pass, no findings.
- `python3 scripts/test-repository-rules-review.py`: 131 tests passed.
