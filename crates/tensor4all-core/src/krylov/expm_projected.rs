//! The projected exponential of the Hermitian Krylov method and its error estimate.
//!
//! Let `V` be the Krylov basis after `k` steps, `T = V^dagger A V` the projected
//! matrix, `beta` the norm of the next unnormalized basis vector and
//! `c(s) = exp(s z T) e_1`. The Krylov approximation to `exp(s z A) x` is
//! `y(s) = ||x|| V c(s)`. With `A V = V T + beta v_{k+1} e_k^T` it satisfies
//! `y'(s) = z A y(s) - r(s)`, where the residual is
//!
//! ```text
//! r(s) = z ||x|| beta c_k(s) v_{k+1}.
//! ```
//!
//! Variation of constants gives the error at the end of the step,
//!
//! ```text
//! exp(z A) x - y(1) = integral_0^1 exp((1 - s) z A) r(s) ds.
//! ```
//!
//! The residual has to be accumulated over the step. Its value at `s = 1` alone
//! says nothing about the error: when `Re(z) T` damps the first Krylov vectors,
//! `c_k(1)` underflows although `c_k(s)` was large earlier in the step.
//!
//! `A` is Hermitian, so `||exp((1 - s) z A)|| = exp((1 - s) m)` with `m` the
//! largest eigenvalue of `Re(z) A`. The estimate is therefore
//!
//! ```text
//! |z| ||x|| beta integral_0^1 exp((1 - s) mu) |c_k(s)| ds,
//! mu = max(0, largest Ritz value of Re(z) T).
//! ```
//!
//! Notes on this choice:
//!
//! - The modulus stands inside the integral. The integral of the signed
//!   `c_k(s)` (the `phi_1` form `e_k^T phi_1(z T) e_1`) needs no quadrature, but
//!   for an oscillating `c_k` it can cancel although the error does not. For a
//!   real exponent `c_k` keeps one sign, and the two agree when `mu = 0`.
//! - `mu` is a guess for `m` from below: a Ritz value never exceeds the largest
//!   eigenvalue. The floor at zero matters: while only damped vectors are in
//!   the basis every Ritz value is negative, but the weight that has leaked out
//!   need not be damped. Up to quadrature and rounding, the estimate is a bound
//!   when `Re(z) A` has no eigenvalue above `mu`. A growing mode that is still
//!   absent from the Krylov space cannot be detected from the projected matrix.
//! - `c_k(s)` is tiny compared with the other coefficients exactly when the
//!   method converges, so it needs componentwise accuracy. The spectral formula
//!   `sum_j U_kj exp(s z theta_j) conj(U_1j)` only has an absolute error of a few
//!   epsilon, which `exp((1 - s) mu)` amplifies until a growing exponential no
//!   longer appears to converge. Unless the step is stiff, `c(s)` is therefore
//!   propagated by the Taylor series of the shifted tridiagonal matrix, whose
//!   entries add without cancellation for a real exponent. For a stiff step the
//!   spectral formula is used; its noise tends to enlarge the estimate.

use std::cell::OnceCell;

use num_complex::Complex64;
use tensor4all_tensorbackend::{HermitianEigenError, Matrix};

use crate::implicit_route::hermitian_eigendecomposition;

/// Positive nodes and weights of the 8-point Gauss-Legendre rule on `[-1, 1]`.
const GAUSS_LEGENDRE_8: [(f64, f64); 4] = [
    (0.183_434_642_495_649_8, 0.362_683_783_378_362),
    (0.525_532_409_916_329, 0.313_706_645_877_887_3),
    (0.796_666_477_413_626_7, 0.222_381_034_453_374_48),
    (0.960_289_856_497_536_3, 0.101_228_536_290_376_26),
];

/// Largest phase, relative to the center of the spectrum, of any term of
/// `c_k(s)` across one quadrature panel. The 8-point rule resolves it easily.
const MAX_PANEL_PHASE: f64 = 4.0;

/// Largest norm of the shifted step matrix for which `c(s)` is propagated by
/// Taylor series. Beyond it the spectral formula is cheaper.
const MAX_TAYLOR_NORM: f64 = 40.0;

/// Norm of the shifted step matrix covered by one Taylor panel.
const TAYLOR_PANEL_NORM: f64 = 2.0;

/// Taylor terms after the first one that couples `e_1` to `e_k`. With
/// [`TAYLOR_PANEL_NORM`] the series reaches rounding level well before.
const MAX_EXTRA_TAYLOR_TERMS: usize = 40;

/// Panel limit. The part of the step left over is bounded without quadrature.
/// A step that oscillates often enough to reach it needs far more Krylov
/// vectors than any practical `max_iter`, unless its residual is negligible.
const MAX_PANELS: usize = 4096;

/// Spectral form of `T`, from which `exp(s z T) e_1` is cheap for every `s`.
pub(super) struct ProjectedExponential<'a> {
    eigenvalues: Vec<f64>,
    /// First and last row of the eigenvector matrix.
    ends: Vec<Vec<f64>>,
    /// Eigenvalues and all rows, computed for the first accepted step.
    full: OnceCell<(Vec<f64>, Vec<Vec<f64>>)>,
    diagonal: &'a [f64],
    subdiagonal: &'a [f64],
}

/// Check that column `col` of a Hermitian Krylov projection is the conjugate of
/// row `col`, and return `T[col, col]` and, unless `col` is zero,
/// `T[col, col - 1]`.
///
/// `column`, which must not be empty, holds the projections of `A v_col` onto
/// the first `col + 1` basis vectors and `previous_residual` the norm `T[col, col - 1]` found one step
/// earlier. The rest of row `col` vanishes by construction, so entries of
/// `column` further from the diagonal must vanish as well.
pub(super) fn tridiagonal_entries(
    column: &[Complex64],
    previous_residual: f64,
    hermitian_tol: f64,
) -> Result<(f64, f64), HermitianEigenError> {
    let col = column.len() - 1;
    for (row, &value) in column.iter().enumerate() {
        let mirrored = if row == col {
            value.conj()
        } else if row + 1 == col {
            Complex64::new(previous_residual, 0.0)
        } else {
            Complex64::new(0.0, 0.0)
        };
        let difference = (value - mirrored).norm();
        let tolerance = hermitian_tol * value.norm().max(mirrored.norm()).max(1.0);
        if difference > tolerance {
            return Err(HermitianEigenError::NonHermitian {
                row,
                col,
                difference,
                tolerance,
            });
        }
    }
    let coupling = if col == 0 {
        0.0
    } else {
        0.5 * (column[col - 1].re + previous_residual)
    };
    Ok((column[col].re, coupling))
}

/// Part of a requested step that one Krylov space can take.
pub(super) struct AcceptedStep {
    /// Fraction of the requested exponent, in `(0, 1]`.
    pub(super) fraction: f64,
    /// `exp(fraction * exponent * T) e_1`.
    pub(super) coefficients: Vec<Complex64>,
    /// Error estimate of this step alone.
    pub(super) error: f64,
}

/// Evaluations of the error estimate spent on finding a shorter step.
const MAX_STEP_SEARCHES: usize = 64;

/// The search stops at an estimate within this factor of the allowed error.
/// The estimate grows with a high power of the step, so the step is then
/// already close to the longest one.
const STEP_SEARCH_SLACK: f64 = 0.1;

impl<'a> ProjectedExponential<'a> {
    /// Decompose the real symmetric tridiagonal projection `T`.
    pub(super) fn new(
        diagonal: &'a [f64],
        subdiagonal: &'a [f64],
    ) -> Result<Self, HermitianEigenError> {
        let (eigenvalues, ends) =
            Self::eigen_rows(diagonal, subdiagonal, &[0, diagonal.len() - 1])?;
        Ok(Self {
            eigenvalues,
            ends,
            full: OnceCell::new(),
            diagonal,
            subdiagonal,
        })
    }

    /// Eigenvalues of `T` and the given rows of its eigenvector matrix.
    fn eigen_rows(
        diagonal: &[f64],
        subdiagonal: &[f64],
        rows: &[usize],
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), HermitianEigenError> {
        if let Some(eigen) = tridiagonal_eigen_rows(diagonal, subdiagonal, rows) {
            return Ok(eigen);
        }
        let (values, vectors) = Self::decompose(diagonal, subdiagonal)?;
        let row = |&row: &usize| (0..values.len()).map(|col| vectors[[row, col]]).collect();
        let rows = rows.iter().map(row).collect();
        Ok((values, rows))
    }

    /// Full decomposition by the backend, for matrices on which the QL method
    /// fails. For a nonfinite matrix the backend returns an error or nonfinite
    /// values, and the step search accepts no step with the latter.
    fn decompose(
        diagonal: &[f64],
        subdiagonal: &[f64],
    ) -> Result<(Vec<f64>, Matrix<f64>), HermitianEigenError> {
        let dim = diagonal.len();
        let mut matrix = Matrix::zeros(dim, dim);
        for (row, &value) in diagonal.iter().enumerate() {
            matrix[[row, row]] = value;
        }
        for (col, &value) in subdiagonal.iter().enumerate() {
            matrix[[col + 1, col]] = value;
            matrix[[col, col + 1]] = value;
        }
        let decomposition = hermitian_eigendecomposition(&matrix, 0.0)?;
        Ok((decomposition.eigenvalues, decomposition.eigenvectors))
    }

    /// `exp(exponent * T) e_1`. Entries are not finite when it overflows.
    pub(super) fn first_column(
        &self,
        exponent: Complex64,
    ) -> Result<Vec<Complex64>, HermitianEigenError> {
        let (values, rows) = match self.full.get() {
            Some(full) => full,
            None => {
                let all: Vec<usize> = (0..self.diagonal.len()).collect();
                let full = Self::eigen_rows(self.diagonal, self.subdiagonal, &all)?;
                self.full.get_or_init(|| full)
            }
        };
        let weights: Vec<Complex64> = values
            .iter()
            .zip(&rows[0])
            .map(|(&value, &first)| (exponent * value).exp() * first)
            .collect();
        let entry = |row: &Vec<f64>| weights.iter().zip(row).map(|(w, &x)| w * x).sum();
        Ok(rows.iter().map(entry).collect())
    }

    /// Largest exponent `mu` of the estimate for the step `exp(exponent * A)`:
    /// errors made before the step grow by at most about `exp(mu)` in it.
    pub(super) fn growth(&self, exponent: Complex64) -> f64 {
        self.eigenvalues
            .iter()
            .fold(0.0, |max: f64, &value| max.max(exponent.re * value))
    }

    /// The step `fraction * exponent`, if it is representable and its error
    /// estimate is at most `fraction * allowed`.
    fn try_step(
        &self,
        exponent: Complex64,
        fraction: f64,
        residual_norm: f64,
        initial_norm: f64,
        allowed: f64,
    ) -> Result<Option<AcceptedStep>, HermitianEigenError> {
        let step = exponent * fraction;
        let limit = allowed * fraction;
        let error = if residual_norm == 0.0 {
            0.0
        } else {
            self.step_error(step, residual_norm, initial_norm, limit)
        };
        if error.is_nan() || error > limit {
            return Ok(None);
        }
        // An overflowing exponential must not be accepted, not even in an
        // invariant subspace; a shorter step may still represent it.
        let coefficients = self.first_column(step)?;
        if !coefficients
            .iter()
            .all(|value| (value * initial_norm).is_finite())
        {
            return Ok(None);
        }
        Ok(Some(AcceptedStep {
            fraction,
            coefficients,
            error,
        }))
    }

    /// The whole step `exponent`, if its error estimate is at most `allowed`.
    /// `residual_norm` is zero for an invariant subspace.
    pub(super) fn full_step(
        &self,
        exponent: Complex64,
        residual_norm: f64,
        initial_norm: f64,
        allowed: f64,
    ) -> Result<Option<AcceptedStep>, HermitianEigenError> {
        self.try_step(exponent, 1.0, residual_norm, initial_norm, allowed)
    }

    /// Nearly the longest part of a rejected step `exponent` whose estimate is
    /// at most its share of `allowed`, or `None` if no usable part exists.
    ///
    /// The estimate increases with the step, for short steps like its `k`-th
    /// power with `k` the dimension of `T`, so the search brackets the limit.
    pub(super) fn longest_step(
        &self,
        exponent: Complex64,
        residual_norm: f64,
        initial_norm: f64,
        allowed: f64,
    ) -> Result<Option<AcceptedStep>, HermitianEigenError> {
        // Only an invariant subspace can meet a zero limit.
        if allowed == 0.0 && residual_norm > 0.0 {
            return Ok(None);
        }
        let order = self.eigenvalues.len() as f64;
        let mut rejected = 1.0_f64;
        let mut accepted: Option<AcceptedStep> = None;
        let mut candidate = 0.5_f64;
        for _ in 0..MAX_STEP_SEARCHES {
            let next =
                match self.try_step(exponent, candidate, residual_norm, initial_norm, allowed)? {
                    Some(step) => {
                        let lower = step.fraction;
                        // `allowed` may be zero in an invariant subspace.
                        let ratio = if step.error == 0.0 {
                            0.0
                        } else {
                            step.error / (allowed * lower)
                        };
                        accepted = Some(step);
                        if ratio >= STEP_SEARCH_SLACK {
                            break;
                        }
                        // Aim inside the slack with the short-step power law.
                        let predicted = lower * (0.3 / ratio).powf(1.0 / order);
                        if predicted > lower && predicted < rejected {
                            predicted
                        } else {
                            (lower * rejected).sqrt()
                        }
                    }
                    None => {
                        rejected = candidate;
                        match &accepted {
                            Some(step) => (step.fraction * rejected).sqrt(),
                            None => 0.5 * rejected,
                        }
                    }
                };
            if accepted
                .as_ref()
                .is_some_and(|step| step.fraction > 0.95 * rejected)
            {
                break;
            }
            candidate = next;
        }
        Ok(accepted)
    }

    /// Estimate the error of the whole step `exp(exponent * A) * x`; see the
    /// module documentation.
    ///
    /// `residual_norm` is `beta` and `initial_norm` is `||x||`. The integrand is
    /// non-negative, so the sum stops as soon as it exceeds `limit`: a result
    /// above `limit` is then only a lower bound of the estimate. The result is
    /// infinite when the estimate cannot be represented.
    ///
    /// With `k` the dimension of `T` this costs `O(k^2)` for each of at most
    /// `MAX_TAYLOR_NORM / TAYLOR_PANEL_NORM` Taylor panels, or `O(k)` for each
    /// spectral panel, next to the `O(k^3)` eigendecomposition.
    pub(super) fn step_error(
        &self,
        exponent: Complex64,
        residual_norm: f64,
        initial_norm: f64,
        limit: f64,
    ) -> f64 {
        let (low, high) = self
            .eigenvalues
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), &value| {
                (low.min(value), high.max(value))
            });
        let growth = (exponent.re * low).max(exponent.re * high).max(0.0);
        let center = 0.5 * low + 0.5 * high;
        let scale = exponent.norm() * residual_norm * initial_norm * growth.exp();
        let slowest = (exponent.re * low).min(exponent.re * high);
        let frequency = exponent.im.abs() * (0.5 * high - 0.5 * low);
        if !(scale.is_finite() && (growth - slowest).is_finite() && frequency.is_finite()) {
            return f64::INFINITY;
        }

        // Only |c_k| matters, so subtracting any multiple of the identity from
        // z T is free as long as its real part is restored in the weight. This
        // choice makes Re(z T) positive semidefinite and centers Im(z T).
        let shift = Complex64::new(slowest, exponent.im * center);
        // Relative to exp(s growth), so that common damping is resolved as well.
        let norm = growth - slowest + frequency;
        let limit = limit / scale;
        let integral = if norm <= MAX_TAYLOR_NORM {
            self.taylor_integral(exponent, shift, norm, growth, limit)
        } else {
            self.spectral_integral(exponent, center, growth, frequency, limit)
        };
        // A zero scale must not turn a finite integral bound into NaN.
        if scale == 0.0 {
            0.0
        } else {
            scale * integral
        }
    }

    /// `int_0^1 exp(-s growth) |c_k(s)| ds` by propagating `c(s)`, stopping once
    /// the sum exceeds `limit`.
    fn taylor_integral(
        &self,
        exponent: Complex64,
        shift: Complex64,
        norm: f64,
        growth: f64,
        limit: f64,
    ) -> f64 {
        let dim = self.diagonal.len();
        let panels = (norm / TAYLOR_PANEL_NORM).ceil().max(1.0) as usize;
        let width = 1.0 / panels as f64;
        let diagonal: Vec<Complex64> = self
            .diagonal
            .iter()
            .map(|&value| (exponent * value - shift) * width)
            .collect();
        let subdiagonal: Vec<Complex64> = self
            .subdiagonal
            .iter()
            .map(|&value| exponent * value * width)
            .collect();
        let zero = Complex64::new(0.0, 0.0);
        let mut state = vec![zero; dim];
        state[0] = Complex64::new(1.0, 0.0);
        let mut next = vec![zero; dim];
        // Taylor coefficients of c_k in the panel coordinate t in [0, 1].
        let mut series = Vec::with_capacity(dim + MAX_EXTRA_TAYLOR_TERMS);
        let mut sum = 0.0;
        for panel in 0..panels {
            let mut term = state.clone();
            series.clear();
            series.push(term[dim - 1]);
            for order in 1..dim + MAX_EXTRA_TAYLOR_TERMS {
                let mut settled = order >= dim;
                for row in 0..dim {
                    let mut value = diagonal[row] * term[row];
                    if row > 0 {
                        value += subdiagonal[row - 1] * term[row - 1];
                    }
                    if row + 1 < dim {
                        value += subdiagonal[row] * term[row + 1];
                    }
                    next[row] = value / order as f64;
                }
                std::mem::swap(&mut term, &mut next);
                for (value, increment) in state.iter_mut().zip(&term) {
                    *value += increment;
                    settled &= increment.l1_norm() <= 0.5 * f64::EPSILON * value.l1_norm();
                }
                series.push(term[dim - 1]);
                if settled {
                    break;
                }
            }
            sum += width
                * gauss_legendre(0.0, 1.0, |t| {
                    let coefficient = series
                        .iter()
                        .rev()
                        .fold(zero, |value, &next| value * t + next);
                    let s = (panel as f64 + t) * width;
                    ((shift.re - growth) * s).exp() * coefficient.norm()
                });
            if sum > limit {
                break;
            }
        }
        sum
    }

    /// The same integral from the spectral formula for `c_k(s)`, for steps of
    /// any stiffness.
    fn spectral_integral(
        &self,
        exponent: Complex64,
        center: f64,
        growth: f64,
        frequency: f64,
        limit: f64,
    ) -> f64 {
        // Every rate has a non-positive real part: no term can overflow.
        let terms: Vec<(f64, Complex64)> = self
            .eigenvalues
            .iter()
            .enumerate()
            .map(|(col, &value)| {
                let rate =
                    Complex64::new(exponent.re * value - growth, exponent.im * (value - center));
                (self.ends[0][col] * self.ends[1][col], rate)
            })
            .collect();
        let damping = terms
            .iter()
            .fold(0.0, |max: f64, (_, rate)| max.max(-rate.re));
        let integrand = |s: f64| {
            terms
                .iter()
                .map(|(weight, rate)| (rate * s).exp() * weight)
                .sum::<Complex64>()
                .norm()
        };
        // Panels run from the end of the step to its start. Halving them toward
        // s = 0 resolves every damping rate in O(log(damping)) panels: at s, the
        // terms with a rate far above 1/s have already decayed.
        let mut sum = 0.0;
        let mut end = 1.0_f64;
        for _ in 0..MAX_PANELS {
            let mut width = end.min(MAX_PANEL_PHASE / frequency);
            if end * damping > 1.0 {
                width = width.min(0.5 * end);
            }
            sum += gauss_legendre(end - width, end, integrand);
            if width >= end || sum > limit {
                return sum;
            }
            end -= width;
        }
        // |c_k(s)| <= exp(s growth) on the rest of the step.
        sum + end
    }
}

/// Eigenvalues of a symmetric tridiagonal matrix in ascending order, and the
/// requested `rows` of its orthogonal eigenvector matrix, by the implicit QL
/// method. The cost is `O(k^2)` for each row. `None` if an eigenvalue does not
/// converge.
fn tridiagonal_eigen_rows(
    diagonal: &[f64],
    subdiagonal: &[f64],
    rows: &[usize],
) -> Option<(Vec<f64>, Vec<Vec<f64>>)> {
    let n = diagonal.len();
    let mut d = diagonal.to_vec();
    let mut e = subdiagonal.to_vec();
    e.push(0.0);
    // Column `col` of the eigenvector matrix, restricted to `rows`.
    let count = rows.len();
    let mut z = vec![0.0; count * n];
    for (position, &row) in rows.iter().enumerate() {
        z[position + count * row] = 1.0;
    }
    for l in 0..n {
        for sweep in 0.. {
            let m = (l..n - 1)
                .find(|&m| e[m].abs() <= f64::EPSILON * d[m].abs() + f64::EPSILON * d[m + 1].abs())
                .unwrap_or(n - 1);
            if m == l {
                break;
            }
            if sweep == 60 {
                return None;
            }
            let g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let root = g.hypot(1.0).copysign(g);
            let mut g = d[m] - d[l] + e[l] / (g + root);
            let (mut s, mut c, mut p) = (1.0, 1.0, 0.0);
            let mut split = false;
            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                let r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    split = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                let r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                let (low, high) = z[count * i..count * (i + 2)].split_at_mut(count);
                for (low, high) in low.iter_mut().zip(high) {
                    (*low, *high) = (c * *low - s * *high, s * *low + c * *high);
                }
            }
            if !split {
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        }
    }
    if !d.iter().all(|value| value.is_finite()) {
        return None;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| d[a].total_cmp(&d[b]));
    let row = |position: usize| order.iter().map(|&col| z[position + count * col]).collect();
    Some((
        order.iter().map(|&col| d[col]).collect(),
        (0..count).map(row).collect(),
    ))
}

/// Integrate `f` over `[start, end]` with the 8-point Gauss-Legendre rule.
fn gauss_legendre(start: f64, end: f64, f: impl Fn(f64) -> f64) -> f64 {
    let half = 0.5 * (end - start);
    let middle = start + half;
    GAUSS_LEGENDRE_8
        .iter()
        .map(|&(node, weight)| half * weight * (f(middle - half * node) + f(middle + half * node)))
        .sum()
}

#[cfg(test)]
mod tests;
