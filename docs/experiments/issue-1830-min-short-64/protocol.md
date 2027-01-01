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
  `min(m, n) < 64` stay on `thin-svd-slice`.

At `n = 32` (`min(rows, cols) = 32 < 64`), both arms execute the identical
thin-SVD route, so the 48 `n = 32` cells also measure the run's timing noise on
the pinned core alongside verifying zero regression on the guarded small-matrix
domain.

Both arms compile the unmodified public-API harness
[`../issue-1830/truncated_svd.rs`](../issue-1830/truncated_svd.rs) as
`crates/tensor4all-core/examples/issue1830_truncated_svd.rs` with
`cargo build --locked --release -p tensor4all-core --example issue1830_truncated_svd`
in separate target directories (`sha256(base) != sha256(candidate)` asserted
before timing).

## Matrix grid and measured operation

Identical to [`../issue-1830/protocol.md`](../issue-1830/protocol.md):

- **Short dimension**: `n in {32, 64, 128}` (`k = min(rows, cols) = n`).
- **Orientation and aspect ratios**:
  - `tall`: `rows = ratio * n`, `cols = n` for `ratio in {2, 4, 8}`.
  - `wide`: `rows = n`, `cols = ratio * n` for `ratio in {2, 4, 8}`.
- **Retained rank fractions**: `r / n in {0.25, 0.5, 0.75, 1.0}`
  (`r in {n / 4, n / 2, 3 * n / 4, n}`).
- **Scalar types**: `f64` and `Complex64`.
- **Total cells**: `2 * 3 * 2 * 3 * 4 = 144` cells.
- **Input matrices**: deterministic splitmix64 entries in `[-1, 1)` seeded
  solely by `(dtype, rows, cols)` outside the timer, so all four `r / n`
  fractions of a given shape decompose the same matrix.
- **Operation timed**: `tensor4all_core::factorize_on_session` on a 1-thread
  explicit `Session` (`CpuBackend::with_threads(1)`), with
  `FactorizeOptions::svd().with_max_bond_dim(r).with_svd_policy(SvdTruncationPolicy::new(0.0))`
  and `Canonical::Left` for `tall` / `Canonical::Right` for `wide`. Both the
  input tensor and the returned `FactorizeResult` pass through value-dependent
  `std::hint::black_box`.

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

Evaluated across every `n in {32, 64, 128}` without exception:

1. **Numerical parity gate (all 144 cells)**:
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
2. **Primary speedup gate (`r / n <= 0.5` and `n in {64, 128}`)**:
   - Every cell with `r / n in {0.25, 0.5}` and `n in {64, 128}` is faster on
     the candidate (`speedup = base / candidate > 1.0`).
   - For each scalar type (`f64`, `Complex64`), the geometric-mean speedup
     `base / candidate` across `r / n in {0.25, 0.5}` and `n in {64, 128}`
     exceeds `1.05`.
3. **Non-regression gate (`r / n >= 0.75`, every `n in {32, 64, 128}`)**:
   - Across all cells with `r / n in {0.75, 1.0}` and `n in {32, 64, 128}`, no
     single cell exceeds `candidate / base > 1.02`.
   - For each scalar type (`f64`, `Complex64`), the median `candidate / base`
     at `r / n = 1.0` across `n in {32, 64, 128}` is at most `1.01`.
4. **Host-noise validity gate**:
   - When `--cpu <core>` is specified, the sampled foreign busy ratio on
     `<core>` immediately before and after the suite must stay below `5%`;
     otherwise the entire run is marked `INCONCLUSIVE` and repeated as a
     complete suite on an idle core, with both runs named in the report.
