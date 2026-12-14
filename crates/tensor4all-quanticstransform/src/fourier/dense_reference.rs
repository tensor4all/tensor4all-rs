//! Dense reference matrices for the small-size Fourier error-bound tests.
//!
//! Everything here is O(4^r) in memory and time and is used only by tests
//! with `r <= 10`.

use num_complex::Complex64;
use tensor4all_core::{
    factorize, ColMajorArray, DynIndex, FactorizeOptions, IdxTensor, SvdTruncationPolicy,
};

/// Dense matrix of the operator the cores represent, rows indexed by the
/// output `s = sum_j s_j 2^(j-1)` and columns by the input
/// `t = sum_j t_j 2^(n-j)`, stored column-major.
///
/// Contracts left to right over prefixes; the result carries the rounding of
/// this contraction; comparing both contraction orders shows its size.
pub(crate) fn dense_operator(
    cores: &[ColMajorArray<Complex64>],
    left_to_right: bool,
) -> Vec<Complex64> {
    let n = cores.len();
    let dim = 1usize << n;
    // state[(s_prefix, t_prefix)] is a row vector over the right bond.
    let mut states: Vec<(usize, usize, Vec<Complex64>)> =
        vec![(0, 0, vec![Complex64::new(1.0, 0.0)])];
    let order: Vec<usize> = if left_to_right {
        (0..n).collect()
    } else {
        (0..n).rev().collect()
    };
    if left_to_right {
        for &j in &order {
            let core = &cores[j];
            let (left, right) = (core.shape()[0], core.shape()[2]);
            let mut next = Vec::with_capacity(states.len() * 4);
            for (s, t, v) in &states {
                for tau in 0..2 {
                    for sigma in 0..2 {
                        let mut w = vec![Complex64::new(0.0, 0.0); right];
                        for (beta, wb) in w.iter_mut().enumerate() {
                            for (alpha, va) in v.iter().enumerate().take(left) {
                                *wb +=
                                    va * core.data()[alpha + left * (2 * tau + sigma + 4 * beta)];
                            }
                        }
                        next.push((s | (tau << j), t | (sigma << (n - 1 - j)), w));
                    }
                }
            }
            states = next;
        }
    } else {
        // Right to left: a column vector over the left bond.
        for &j in &order {
            let core = &cores[j];
            let (left, right) = (core.shape()[0], core.shape()[2]);
            let mut next = Vec::with_capacity(states.len() * 4);
            for (s, t, v) in &states {
                for tau in 0..2 {
                    for sigma in 0..2 {
                        let mut w = vec![Complex64::new(0.0, 0.0); left];
                        for (alpha, wa) in w.iter_mut().enumerate() {
                            for (beta, vb) in v.iter().enumerate().take(right) {
                                *wa +=
                                    core.data()[alpha + left * (2 * tau + sigma + 4 * beta)] * vb;
                            }
                        }
                        next.push((s | (tau << j), t | (sigma << (n - 1 - j)), w));
                    }
                }
            }
            states = next;
        }
    }
    let mut dense = vec![Complex64::new(0.0, 0.0); dim * dim];
    for (s, t, v) in states {
        dense[s + dim * t] = v[0];
    }
    dense
}

/// The normalized DFT `exp(2 pi i sign s t / N) / sqrt(N)`, column-major.
/// `s t` is reduced modulo `N` in integer arithmetic first, so each entry is
/// accurate to a few ulps.
pub(crate) fn dense_dft(n: usize, sign: f64) -> Vec<Complex64> {
    let dim = 1usize << n;
    let scale = 1.0 / (dim as f64).sqrt();
    let mut dense = vec![Complex64::new(0.0, 0.0); dim * dim];
    for t in 0..dim {
        for s in 0..dim {
            let k = (s * t) % dim;
            let phase = 2.0 * std::f64::consts::PI * sign * k as f64 / dim as f64;
            dense[s + dim * t] = Complex64::new(phase.cos(), phase.sin()) * scale;
        }
    }
    dense
}

pub(crate) fn frobenius(a: &[Complex64], b: &[Complex64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).norm_sqr())
        .sum::<f64>()
        .sqrt()
}

/// Largest singular value of a dense column-major square matrix.
pub(crate) fn spectral_norm(dim: usize, data: Vec<Complex64>) -> f64 {
    let rows = DynIndex::new_dyn(dim);
    let cols = DynIndex::new_dyn(dim);
    let tensor = IdxTensor::from_dense(vec![rows.clone(), cols], data).unwrap();
    let result = factorize(
        &tensor,
        std::slice::from_ref(&rows),
        &FactorizeOptions::svd().with_svd_policy(SvdTruncationPolicy::new(0.0)),
    )
    .unwrap();
    result
        .singular_values
        .unwrap()
        .into_iter()
        .fold(0.0, f64::max)
}
