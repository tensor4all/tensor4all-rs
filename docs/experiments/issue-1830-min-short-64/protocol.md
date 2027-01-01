# Rectangular truncated SVD microbenchmark protocol with `min(m, n) >= 64` guard (#1830)

Predeclared measurement protocol and acceptance gates for issue
[#1830](https://github.com/tensor4all/tensor4all-rs/issues/1830) and PR
[#1861](https://github.com/tensor4all/tensor4all-rs/pull/1861) after restricting
the Householder truncated-SVD route to `min(m, n) >= 64`, recorded before
running the benchmark. The earlier protocol and evidence without the short-side
limit remain unchanged in [`../issue-1830/`](../issue-1830/).

## Subject and arms

Both arms belong to the same library (`tensor4all-core`) over the identical
`Cargo.lock` (`tenferro 0.19.1`, `colmat 0.37.1`, including `#1955`
`Option<DiscardedNorm>`):

- **`thin-svd-slice`** (baseline, `git merge-base HEAD origin/main` resolved via
  `git rev-parse`): computes the full thin SVD of the `m x n` matrix, slices the
  leading `r` singular directions, and computes `Option<DiscardedNorm>` from the
  discarded singular-value tail.
- **`householder-truncated-svd-min64`** (candidate, PR branch `HEAD` resolved
  via `git rev-parse`): for CPU host `f64` and `Complex64` matrices with
  `min(m, n) >= 64` and `max(m, n) / min(m, n) > 11 / 6`, factors the tall side
  (`A = Q R` or `A^H = Q R`), takes the `k x k` SVD of `R` (`k = min(m, n)`),
  computes `Option<DiscardedNorm>` via the shared `retained_svd_rank` helper,
  and applies the stored Householder reflectors (`apply_q_left`) only to the `r`
  kept singular vectors without materializing `Q`. Matrices with
  `min(m, n) < 64` or aspect ratio at most `11 / 6` stay on `thin-svd-slice`.

At `n = 32` (`min(rows, cols) = 32 < 64`) and on square matrices (`ratio = 1`),
both arms execute the thin-SVD route, so those cells also show the run's timing
noise on the pinned core alongside verifying zero regression off the Householder
domain.

Both arms compile the unmodified public-API harness
[`../issue-1830/truncated_svd.rs`](../issue-1830/truncated_svd.rs) as
`crates/tensor4all-core/examples/issue1830_truncated_svd.rs` with
`cargo build --locked --release -p tensor4all-core --example issue1830_truncated_svd`
in separate target directories (`sha256(base) != sha256(candidate)` asserted
before timing).

## Matrix grid and measured operation

### Entry 1: Rectangular grid (`144` cells, recorded at `b03604fe`)

Identical to [`../issue-1830/protocol.md`](../issue-1830/protocol.md):

- **Short dimension**: `n in {32, 64, 128}` (`k = min(rows, cols) = n`).
- **Orientation and aspect ratios**:
  - `tall`: `rows = ratio * n`, `cols = n` for `ratio in {2, 4, 8}`.
  - `wide`: `rows = n`, `cols = ratio * n` for `ratio in {2, 4, 8}`.
- **Retained rank fractions**: `r / n in {0.25, 0.5, 0.75, 1.0}`
  (`r in {n / 4, n / 2, 3 * n / 4, n}`).
- **Scalar types**: `f64` and `Complex64`.
- **Rectangular cells**: `2 * 3 * 2 * 3 * 4 = 144` cells.
- **Input matrices**: deterministic splitmix64 entries in `[-1, 1)` seeded
  solely by `(dtype, rows, cols)` outside the timer, so all four `r / n`
  fractions of a given shape decompose the same matrix.
- **Operation timed**: `tensor4all_core::factorize_on_session` on a 1-thread
  explicit `Session` (`CpuBackend::with_threads(1)`), with
  `FactorizeOptions::svd().with_max_bond_dim(r).with_svd_policy(SvdTruncationPolicy::new(0.0))`
  and `Canonical::Left` for `rows >= cols` / `Canonical::Right` for
  `rows < cols`. Both the input tensor and the returned `FactorizeResult` pass
  through value-dependent `std::hint::black_box`.

### Entry 2: First-run failure at `b03604fe`, thin-route pool repair, and square-matrix cells (`+24` cells, `168` total)

The first complete run at candidate `b03604fe` against `b7609329` (preserved in
[`run1-b03604fe-failed-report.json`](run1-b03604fe-failed-report.json) and
[`run1-b03604fe-failed-summary.csv`](run1-b03604fe-failed-summary.csv); core `5`
busy `2.0%` before and `2.0%` after) passed every `n in {64, 128}` gate and
every `Complex64` gate, but returned `FAIL` on gate 3 at `n = 32` `f64`, where
three `ratio = 8` cells exceeded `candidate / base = 1.02`:

- `f64`, `wide`, `32x256`, `r = 32` (`r / n = 1.0`): `193.14` vs `170.12` us (`candidate / base = 1.1354`);
- `f64`, `tall`, `256x32`, `r = 32` (`r / n = 1.0`): `166.82` vs `160.54` us (`candidate / base = 1.0391`);
- `f64`, `tall`, `256x32`, `r = 16` (`r / n = 0.5`): `158.78` vs `154.76` us (`candidate / base = 1.0260`).

Cause and repair: `d7387714` had routed the thin `session.svd` branch of
`svd_for_factorize_with_rank_on_session` through `keep_leading_directions`,
which moved `U`, `S`, and (at `r == k`) `V^H` out of their `Tensor` handles via
`into_vec_col_major`, removing those leases from `CpuBackend`'s buffer pool so
subsequent calls allocated again. That path affects not only `min(m, n) < 64`
but also square and nearly square matrices (`max(m, n) / min(m, n) <= 11 / 6`)
of any size. The repair restores `as_slice` + prefix copy on the thin session
route (`copy_leading_directions`) while leaving `keep_leading_directions`'s
in-place moves unchanged on the Householder route.

To cover the `ratio <= 11 / 6` thin-SVD domain directly alongside the unchanged
144-cell rectangular grid:

- **Square cells (`24` cells, thin SVD in both arms)**: `ratio = 1`
  (`rows = cols = n`), `n in {32, 64, 128}`, `r / n in {0.25, 0.5, 0.75, 1.0}`,
  and both scalar types (`f64`, `Complex64`), timed through the same harness and
  schedule (`144 + 24 = 168` total cells per pass).

## Threading, priming, and alternating schedule

Identical to [`../issue-1830/protocol.md`](../issue-1830/protocol.md):

- **Single thread**: `RAYON_NUM_THREADS=1`, `OMP_NUM_THREADS=1`,
  `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `BLAS_NUM_THREADS=1`, and
  `VECLIB_MAXIMUM_THREADS=1`, with `backend.num_threads() == 1` asserted before
  measurement.
- **Core isolation**: `--cpu <core>` pins the measured process with
  `taskset -c <core>` while the driver runs off that core; pre- and post-run
  load averages and `/proc/stat` busy ratios on `<core>` are recorded.
- **Priming**: one 1.0 s wall-clock compute prime runs before pass 1, and each
  cell process runs a 20 ms spin prime, one untimed verification call, and one
  warm-up round before its timed rounds.
- **Batching and repetitions**: `iters` back-to-back decompositions per round
  (`32` for `n = 32`, `8` for `n = 64`, `3` for `n = 128`), `reps = 7` timed
  rounds per process, reporting the median microseconds per decomposition.
- **Alternating passes**: `passes = 5` paired passes per cell, alternating arm
  order `(base, candidate)` on even passes and `(candidate, base)` on odd
  passes. Each cell summary is the median of the five per-process medians.
  Every cell is run once as part of the complete suite, without selective retry
  or omission.

## Predeclared gates

Gates 1–4 on the 144 rectangular cells (`ratio in {2, 4, 8}`) remain unchanged
from Entry 1; Gate 1 also covers the 24 square cells, and Gate 5 governs the 24
square cells:

1. **Numerical parity gate (all 168 cells)**:
   - Retained `rank == r`.
   - Weighted singular-value sum `sum_{p=0..r} (p + 1) * sigma_p` agrees
     between arms within `1e-11 * r * (r + 1) * sigma_0`.
   - On the reconstructed rank-`r` matrix `A_r = left * right` (materialized
     outside the timer in `[rows, cols]` column-major order), `sum`, `sum_sq`
     (`||A_r||_F^2`), `max_abs`, and the transpose-sensitive position-weighted
     sum `sum_{i,j} ((i + 1) + (j + 1) * (rows + 1)) * A_r[i, j]` agree between
     arms within `1e-10` relative to `||A||_F` (scaled by the weight norm).
   - Relative Frobenius residual `||A_r - A||_F / ||A||_F` agrees between arms
     within `1e-10`, and at `r / n = 1.0` satisfies `<= 1e-12`.
2. **Primary rectangular speedup gate (`ratio in {2, 4, 8}`, `r / n <= 0.5`, `n in {64, 128}`)**:
   - Every rectangular cell with `r / n in {0.25, 0.5}` and `n in {64, 128}` is
     faster on the candidate (`speedup = base / candidate > 1.0`).
   - For each scalar type (`f64`, `Complex64`), the geometric-mean speedup
     `base / candidate` across rectangular cells with `r / n in {0.25, 0.5}` and
     `n in {64, 128}` exceeds `1.05`.
3. **Rectangular non-regression gate (`ratio in {2, 4, 8}`, `r / n >= 0.75`, every `n in {32, 64, 128}`)**:
   - Across all rectangular cells with `r / n in {0.75, 1.0}` and
     `n in {32, 64, 128}`, no single cell exceeds `candidate / base > 1.02`.
   - For each scalar type (`f64`, `Complex64`), the median `candidate / base`
     at `r / n = 1.0` across rectangular `n in {32, 64, 128}` cells is at most
     `1.01`.
4. **Host-noise validity gate**:
   - When `--cpu <core>` is specified, the sampled foreign busy ratio on
     `<core>` immediately before and after the suite must stay below `5%`;
     otherwise the entire run is marked `INCONCLUSIVE` and repeated as a
     complete suite on an idle core, with both runs named in the report.
5. **Square-matrix thin-SVD non-regression gate (`ratio = 1`, `n in {32, 64, 128}`, all `r / n`)**:
   - Across the 12 square cells (`ratio = 1`, `n in {32, 64, 128}`,
     `r / n in {0.25, 0.5, 0.75, 1.0}`) of each scalar type (`f64`,
     `Complex64`), median `candidate / base <= 1.01` and no cell exceeds
     `candidate / base > 1.05`.
