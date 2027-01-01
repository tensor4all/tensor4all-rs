# Rectangular truncated SVD microbenchmark protocol (#1830)

Predeclared measurement protocol and acceptance gates for issue
[#1830](https://github.com/tensor4all/tensor4all-rs/issues/1830) and PR
[#1861](https://github.com/tensor4all/tensor4all-rs/pull/1861), recorded before
running the benchmark.

## Subject and arms

Both arms belong to the same library (`tensor4all-core`) over the same locked
dependency graph (`tenferro 0.19.0`, `colmat 0.37.1`):

- **`thin-svd-slice`** (baseline, `origin/main` resolved via `git rev-parse`):
  computes the full thin SVD of the `m x n` matrix and slices the leading `r`
  singular directions.
- **`householder-truncated-svd`** (candidate, PR branch `HEAD` resolved via
  `git rev-parse`): for CPU host `f64` and `Complex64` matrices with
  `max(m, n) / min(m, n) > 11 / 6`, factors the tall side (`A = Q R` or
  `A^H = Q R`), takes the `k x k` SVD of `R` (`k = min(m, n)`), selects the `r`
  kept directions, and applies the stored Householder reflectors (`apply_q_left`)
  only to those `r` vectors without materializing `Q`.

Both arms compile the identical public-API harness
[`truncated_svd.rs`](truncated_svd.rs) as
`crates/tensor4all-core/examples/issue1830_truncated_svd.rs` with
`cargo build --locked --release -p tensor4all-core --example issue1830_truncated_svd`
in isolated target directories.

## Matrix grid and measured operation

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
  and `Canonical::Left` for `tall` / `Canonical::Right` for `wide` (so singular
  values are absorbed on the short `n`-dimensional side in both orientations).
  Both the input tensor and the returned `FactorizeResult` pass through
  value-dependent `std::hint::black_box`.

## Threading, priming, and alternating schedule

- **Single thread**: `RAYON_NUM_THREADS=1`, `OMP_NUM_THREADS=1`,
  `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `BLAS_NUM_THREADS=1`, and
  `VECLIB_MAXIMUM_THREADS=1`. The harness constructs
  `CpuBackend::with_threads(1)` and asserts `backend.num_threads() == 1` before
  any measurement.
- **Core isolation**: run on idle cores (`--cpu <core>` pins the measured
  process with `taskset -c <core>`); observer processes must stay off the
  measured core. Pre- and post-run load averages and `/proc/stat` busy ratios on
  the pinned core are recorded.
- **Priming**: one 1.0 s wall-clock compute prime runs before the first pass,
  and each cell process runs an identical 20 ms wall-clock spin prime plus one
  untimed verification call and one warm-up round before its timed rounds.
- **Batching and repetitions**: each timed round runs `iters` back-to-back
  decompositions (`32` for `n = 32`, `8` for `n = 64`, `3` for `n = 128`) and
  divides elapsed time by `iters`. Each process runs `reps = 7` timed rounds and
  reports the median microseconds per decomposition.
- **Alternating passes**: `passes = 5` paired passes per cell. Even passes
  (`0, 2, 4`) execute `thin-svd-slice` then `householder-truncated-svd`; odd
  passes (`1, 3`) execute `householder-truncated-svd` then `thin-svd-slice`.
  The cell summary statistic is the median of the five per-process medians
  (with min–max and `speedup = base_median / candidate_median` recorded).

## Predeclared gates

1. **Numerical parity gate (every cell)**:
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
2. **Primary speedup gate (`r / n <= 0.5`)**:
   - `householder-truncated-svd` is faster than `thin-svd-slice` at
     `r / n in {0.25, 0.5}`: for each scalar type (`f64`, `Complex64`), median
     and geometric-mean `speedup = base / candidate > 1.05` over all
     `r / n <= 0.5` cells, and `speedup > 1.0` on every `n in {64, 128}` cell at
     `r / n <= 0.5` (every cell, including `n = 32`, is reported in full).
3. **Non-regression gate (`r / n >= 0.75`, including `r / n = 1.0`)**:
   - No regression at `r / n in {0.75, 1.0}`: for each scalar type, median
     `candidate / base <= 1.05` across `r / n >= 0.75` and across `r / n = 1.0`,
     with no cell exceeding `candidate / base > 1.10` on `n in {64, 128}` (every
     cell reported in full without selective retry or omission).
4. **Host-noise validity gate**:
   - When `--cpu <core>` is specified, sampled foreign busy ratio on `<core>`
     immediately before and after the suite must stay below `5%`; otherwise the
     entire run is marked `INCONCLUSIVE` and must be rerun as a complete suite
     on an idle core.
