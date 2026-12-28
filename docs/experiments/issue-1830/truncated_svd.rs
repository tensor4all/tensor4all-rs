//! Public-API microbenchmark and parity harness for issue #1830.
//!
//! Compiles identically against `origin/main` (`thin-svd-slice`) and the PR
//! branch (`householder-truncated-svd`) as
//! `crates/tensor4all-core/examples/issue1830_truncated_svd.rs`.

use std::hint::black_box;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context, Result};
use num_complex::{Complex64, ComplexFloat};
use tensor4all_core::{
    contract_pair_on_session, dense_values_on_session, factorize_in, factorize_on_session,
    Canonical, DynIndex, ExecutionContext, FactorizeOptions, FactorizeResult, IdxTensor,
    PairwiseContractionOptions, SvdTruncationPolicy, TensorContractionLike, TensorElement,
};
use tensor4all_tensorbackend::{explicit::Session, CpuBackend, CpuExecutionContext, StorageScalar};

trait BenchScalar:
    TensorElement + StorageScalar + tenferro::TensorScalar + ComplexFloat<Real = f64> + Copy + 'static
{
    const TAG: u64;
    fn sample(re: f64, im: f64) -> Self;
    fn into_c64(self) -> Complex64;
}

impl BenchScalar for f64 {
    const TAG: u64 = 1;
    fn sample(re: f64, _im: f64) -> Self {
        re
    }
    fn into_c64(self) -> Complex64 {
        Complex64::new(self, 0.0)
    }
}

impl BenchScalar for Complex64 {
    const TAG: u64 = 2;
    fn sample(re: f64, im: f64) -> Self {
        Complex64::new(re, im)
    }
    fn into_c64(self) -> Complex64 {
        self
    }
}

fn sample_matrix<T: BenchScalar>(rows: usize, cols: usize) -> Vec<T> {
    let mut state = (T::TAG << 48) ^ ((rows as u64) << 24) ^ (cols as u64) ^ 0x1830_2026;
    let mut next = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    };
    (0..rows * cols)
        .map(|_| T::sample(next(), next()))
        .collect()
}

fn spin_prime(duration: Duration) {
    let start = Instant::now();
    let mut acc = 1.0_f64;
    while start.elapsed() < duration {
        for k in 1..256 {
            acc = black_box(acc.mul_add(1.000_000_1, k as f64 * 1.0e-9));
        }
    }
    black_box(acc);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Route {
    Session,
    Eager,
}

struct Observables {
    rank: usize,
    sigma_0: f64,
    sv_weighted: f64,
    input_norm: f64,
    sum_re: f64,
    sum_im: f64,
    sum_sq: f64,
    max_abs: f64,
    pos_weighted_re: f64,
    pos_weighted_im: f64,
    rel_frob_err: f64,
}

fn compute_observables<T: BenchScalar>(
    input: &[T],
    reconstructed: &[T],
    rows: usize,
    cols: usize,
    result: &FactorizeResult<IdxTensor>,
) -> Result<Observables> {
    ensure!(
        reconstructed.len() == rows * cols,
        "reconstructed length {} != {}",
        reconstructed.len(),
        rows * cols
    );
    let svs = result
        .singular_values
        .as_deref()
        .context("SVD FactorizeResult must populate singular_values")?;
    ensure!(
        svs.len() == result.rank,
        "singular_values len {} != rank {}",
        svs.len(),
        result.rank
    );
    let sigma_0 = svs.first().copied().unwrap_or(0.0);
    let sv_weighted: f64 = svs
        .iter()
        .enumerate()
        .map(|(p, &s)| (p + 1) as f64 * s)
        .sum();

    let input_norm = input
        .iter()
        .map(|&v| v.into_c64().norm_sqr())
        .sum::<f64>()
        .sqrt();
    let mut sum = Complex64::new(0.0, 0.0);
    let mut sum_sq = 0.0_f64;
    let mut max_abs = 0.0_f64;
    let mut pos_weighted = Complex64::new(0.0, 0.0);
    let mut diff_sq = 0.0_f64;

    for col in 0..cols {
        for row in 0..rows {
            let idx = row + rows * col;
            let val = reconstructed[idx].into_c64();
            let orig = input[idx].into_c64();
            ensure!(
                val.re.is_finite() && val.im.is_finite(),
                "non-finite reconstructed entry at ({row}, {col})"
            );
            sum += val;
            let nsq = val.norm_sqr();
            sum_sq += nsq;
            let mag = nsq.sqrt();
            if mag > max_abs {
                max_abs = mag;
            }
            let weight = ((row + 1) + (col + 1) * (rows + 1)) as f64;
            pos_weighted += val * weight;
            diff_sq += (val - orig).norm_sqr();
        }
    }
    let rel_frob_err = diff_sq.sqrt() / input_norm;

    Ok(Observables {
        rank: result.rank,
        sigma_0,
        sv_weighted,
        input_norm,
        sum_re: sum.re,
        sum_im: sum.im,
        sum_sq,
        max_abs,
        pos_weighted_re: pos_weighted.re,
        pos_weighted_im: pos_weighted.im,
        rel_frob_err,
    })
}

fn iters_for_size(n: usize) -> usize {
    match n {
        0..=32 => 32,
        33..=64 => 8,
        _ => 3,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_cell<T: BenchScalar>(
    route: Route,
    dtype_name: &str,
    orient: &str,
    n: usize,
    ratio: usize,
    r: usize,
    reps: usize,
    prime_ms: u64,
) -> Result<()> {
    let requested: usize = std::env::var("RAYON_NUM_THREADS")
        .context("set RAYON_NUM_THREADS=1 explicitly")?
        .parse()
        .context("invalid RAYON_NUM_THREADS")?;
    ensure!(
        requested == 1,
        "expected RAYON_NUM_THREADS=1, got {requested}"
    );

    let (rows, cols) = match orient {
        "tall" => (ratio * n, n),
        "wide" => (n, ratio * n),
        other => bail!("unknown orientation {other:?}; expected 'tall' or 'wide'"),
    };
    ensure!(r >= 1 && r <= n, "rank {r} outside 1..={n}");

    let data = sample_matrix::<T>(rows, cols);
    let row_idx = DynIndex::new_dyn(rows);
    let col_idx = DynIndex::new_dyn(cols);
    let canonical = if rows >= cols {
        Canonical::Left
    } else {
        Canonical::Right
    };
    let options = FactorizeOptions::svd()
        .with_canonical(canonical)
        .with_max_bond_dim(r)
        .with_svd_policy(SvdTruncationPolicy::new(0.0));
    let left_inds = [row_idx.clone()];
    let iters = iters_for_size(n);

    let cpu_ctx = Arc::new(CpuExecutionContext::from_backend(CpuBackend::with_threads(
        1,
    )?));
    let (actual_ctx_threads, _) = cpu_ctx.with_backend(|b| (b.num_threads(), b.worker_cpus()));
    ensure!(
        actual_ctx_threads == 1,
        "CpuExecutionContext reported {actual_ctx_threads} threads instead of 1"
    );
    let exec_ctx = ExecutionContext::Cpu(cpu_ctx);
    let tensor = IdxTensor::from_dense_in(
        &exec_ctx,
        vec![row_idx.clone(), col_idx.clone()],
        data.clone(),
    )?;

    let mut session_backend = CpuBackend::with_threads(1)?;
    ensure!(
        session_backend.num_threads() == 1,
        "session CpuBackend reported {} threads instead of 1",
        session_backend.num_threads()
    );

    if prime_ms > 0 {
        spin_prime(Duration::from_millis(prime_ms));
    }

    // Untimed verification and reconstruction check.
    let (verified_result, reconstructed_vec) = match route {
        Route::Session => {
            let mut session = Session::new(session_backend.engine_mut());
            let res = factorize_on_session(&mut session, &tensor, &left_inds, &options)?;
            let prod = contract_pair_on_session(
                &mut session,
                &res.left,
                &res.right,
                PairwiseContractionOptions::new(),
            )?;
            let vals =
                dense_values_on_session::<T>(&mut session, &prod, &[row_idx.clone(), col_idx])?;
            (res, vals)
        }
        Route::Eager => {
            let res = factorize_in(&tensor, &left_inds, &options, &exec_ctx)?;
            let prod = res.left.contract_pair(&res.right)?;
            let perm = if prod.indices()[0] == row_idx {
                prod
            } else {
                prod.permute(&[1, 0])?
            };
            let vals = perm.to_vec::<T>()?;
            (res, vals)
        }
    };

    let obs = compute_observables(&data, &reconstructed_vec, rows, cols, &verified_result)?;
    ensure!(
        obs.rank == r,
        "expected retained rank {r}, got {}",
        obs.rank
    );
    if r == n {
        ensure!(
            obs.rel_frob_err <= 1.0e-12,
            "full-rank reconstruction residual {:e} exceeds 1e-12",
            obs.rel_frob_err
        );
    }

    // One untimed warm-up round followed by `reps` timed rounds.
    let mut round_us = Vec::with_capacity(reps);
    match route {
        Route::Session => {
            let mut session = Session::new(session_backend.engine_mut());
            for _ in 0..iters {
                let res = factorize_on_session(
                    &mut session,
                    black_box(&tensor),
                    black_box(&left_inds),
                    black_box(&options),
                )?;
                black_box(&res);
            }
            for _ in 0..reps {
                let start = Instant::now();
                for _ in 0..iters {
                    let res = factorize_on_session(
                        &mut session,
                        black_box(&tensor),
                        black_box(&left_inds),
                        black_box(&options),
                    )?;
                    black_box(&res);
                }
                let elapsed_us = start.elapsed().as_secs_f64() * 1.0e6 / (iters as f64);
                round_us.push(elapsed_us);
            }
        }
        Route::Eager => {
            for _ in 0..iters {
                let res = factorize_in(
                    black_box(&tensor),
                    black_box(&left_inds),
                    black_box(&options),
                    &exec_ctx,
                )?;
                black_box(&res);
            }
            for _ in 0..reps {
                let start = Instant::now();
                for _ in 0..iters {
                    let res = factorize_in(
                        black_box(&tensor),
                        black_box(&left_inds),
                        black_box(&options),
                        &exec_ctx,
                    )?;
                    black_box(&res);
                }
                let elapsed_us = start.elapsed().as_secs_f64() * 1.0e6 / (iters as f64);
                round_us.push(elapsed_us);
            }
        }
    }

    round_us.sort_by(|a, b| a.total_cmp(b));
    let median_us = round_us[round_us.len() / 2];

    println!(
        "{dtype_name},{orient},{n},{ratio},{rows},{cols},{r},{iters},{median_us:.4},{:.16e},{:.16e},{:.16e},{:.16e},{:.16e},{:.16e},{:.16e},{:.16e},{:.16e},{:.16e}",
        obs.sigma_0,
        obs.sv_weighted,
        obs.input_norm,
        obs.sum_re,
        obs.sum_im,
        obs.sum_sq,
        obs.max_abs,
        obs.pos_weighted_re,
        obs.pos_weighted_im,
        obs.rel_frob_err,
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("prime") {
        let ms: u64 = args
            .get(1)
            .map(String::as_str)
            .unwrap_or("1000")
            .parse()
            .context("invalid prime ms")?;
        spin_prime(Duration::from_millis(ms));
        return Ok(());
    }
    ensure!(
        args.len() == 9 && args[0] == "cell",
        "usage: issue1830_truncated_svd cell <session|eager> <f64|c64> <tall|wide> <n> <ratio> <r> <reps> <prime_ms>\n       issue1830_truncated_svd prime [ms]"
    );
    let route = match args[1].as_str() {
        "session" => Route::Session,
        "eager" => Route::Eager,
        other => bail!("unknown route {other:?}; expected 'session' or 'eager'"),
    };
    let dtype = args[2].as_str();
    let orient = args[3].as_str();
    let n: usize = args[4].parse()?;
    let ratio: usize = args[5].parse()?;
    let r: usize = args[6].parse()?;
    let reps: usize = args[7].parse()?;
    let prime_ms: u64 = args[8].parse()?;
    ensure!(reps >= 1, "reps must be >= 1");

    match dtype {
        "f64" => run_cell::<f64>(route, "f64", orient, n, ratio, r, reps, prime_ms),
        "c64" => run_cell::<Complex64>(route, "c64", orient, n, ratio, r, reps, prime_ms),
        other => bail!("unknown dtype {other:?}; expected 'f64' or 'c64'"),
    }
}
