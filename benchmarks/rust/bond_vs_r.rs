//! Maximum bond dimension of the unpatched n = 0 plane against R.
//!
//! Builds G(kx, ky) = 1 / (iπT + 2cos kx + 2cos ky) on the 2^R × 2^R grid of
//! [0, 2π)² as one fused interpolative QTT (`interpolate_adaptive_nd`, degree
//! 8, no cross interpolation) and prints one JSON line per R with the bond
//! profile, the build time and the sampled error against the true function.
//!
//! Usage: `bond_vs_r T R_FIRST R_LAST RTOL`. `RTOL` is the SVD truncation
//! tolerance of the compression, relative to the largest singular value at
//! each step; the adaptive interpolation tolerance is `0.1 * RTOL * rms(G)`,
//! as in the `benchmark_fermi_lanes` fixture.
use std::{f64::consts::PI, time::Instant};

use anyhow::{ensure, Context, Result};
use num_complex::Complex64;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::json;
use tensor4all_interpolativeqtt::{interpolate_adaptive_nd, InterpolativeQttOptions};
use tensor4all_tensorbackend::{CpuBackend, CpuExecutionContext};

const DEGREE: usize = 8;
const SAMPLES: usize = 4000;

fn green(x: &[f64], temperature: f64) -> Complex64 {
    Complex64::new(1.0, 0.0) / Complex64::new(2.0 * (x[0].cos() + x[1].cos()), PI * temperature)
}

fn grid_rms(temperature: f64) -> f64 {
    let n = 2048;
    let values: Vec<_> = (0..n)
        .map(|i| 2.0 * (2.0 * PI * i as f64 / n as f64).cos())
        .collect();
    let omega = PI * temperature;
    let mut squares = 0.0;
    for &x in &values {
        for &y in &values {
            squares += 1.0 / ((x + y).powi(2) + omega * omega);
        }
    }
    (squares / (n * n) as f64).sqrt()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    ensure!(args.len() == 4, "usage: bond_vs_r T R_FIRST R_LAST RTOL");
    let temperature: f64 = args[0].parse()?;
    let first: usize = args[1].parse()?;
    let last: usize = args[2].parse()?;
    let rtol: f64 = args[3].parse()?;
    ensure!(first >= 3 && first <= last, "need 3 <= R_FIRST <= R_LAST");
    let rms = grid_rms(temperature);
    let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
    let options = InterpolativeQttOptions::default().with_tolerance(rtol);
    for bits in first..=last {
        let start = Instant::now();
        let (tree, sites) = context.with_session(|exec| {
            interpolate_adaptive_nd(
                exec,
                |x: &[f64]| green(x, temperature),
                &[0.0, 0.0],
                &[2.0 * PI, 2.0 * PI],
                bits,
                DEGREE,
                0.1 * rtol * rms,
                &[],
                &options,
            )
        })??;
        let seconds = start.elapsed().as_secs_f64();
        let bonds = tree.link_dims();
        let max_bond = bonds.iter().copied().max().unwrap_or(1);
        let params: usize = (0..bits)
            .map(|level| {
                let left = if level == 0 { 1 } else { bonds[level - 1] };
                let right = if level + 1 == bits { 1 } else { bonds[level] };
                left * 4 * right
            })
            .sum();
        // Fused digit at level l: bit l (MSB first) of kx plus 2 * bit l of ky.
        let mut rng = ChaCha8Rng::seed_from_u64(1497);
        let n = 1usize << bits;
        let mut squares = 0.0;
        for _ in 0..SAMPLES {
            let (i, j) = (rng.random_range(0..n), rng.random_range(0..n));
            let digits: Vec<usize> = (0..bits)
                .map(|level| {
                    let shift = bits - 1 - level;
                    ((i >> shift) & 1) + 2 * ((j >> shift) & 1)
                })
                .collect();
            let value = tree
                .evaluate_point(&sites, &digits)
                .context("evaluate sample")?;
            let exact = green(
                &[
                    2.0 * PI * i as f64 / n as f64,
                    2.0 * PI * j as f64 / n as f64,
                ],
                temperature,
            );
            squares += (Complex64::new(value.real(), value.imag()) - exact).norm_sqr();
        }
        let sample_rel_rms = (squares / SAMPLES as f64).sqrt() / rms;
        println!(
            "{}",
            json!({
                "T": temperature, "R": bits, "rtol": rtol, "max_bond": max_bond,
                "bonds": bonds, "params": params, "seconds": seconds,
                "sample_rel_rms": sample_rel_rms,
            })
        );
    }
    Ok(())
}
