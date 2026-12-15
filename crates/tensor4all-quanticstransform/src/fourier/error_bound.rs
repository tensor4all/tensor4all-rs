//! Certified bound `eps >= ||A - F||_2` for the uncompressed Fourier MPO
//! (#1777, route A).
//!
//! `A` is the operator that [`uncompressed_fourier_cores`](super::uncompressed_fourier_cores)
//! stores for one axis: the Chen–Lindsey interpolative cores of bond `k + 1`,
//! normalized and not compressed. `F` is the unitary DFT on `2^r` points. The
//! bound covers the interpolation error, every rounding error made while the
//! cores are built, and the conversion from an entrywise bound to the operator
//! 2-norm. It does **not** cover the LU compression of
//! [`quantics_fourier_operator`](super::quantics_fourier_operator); that is
//! route B of #1777.
//!
//! The derivation is in `docs/design/fourier-mpo-error-bound.md`. In short:
//!
//! - Chen and Lindsey (arXiv:2404.03182, Theorem 4) prove an **entrywise**
//!   bound in exact arithmetic by an induction over sites. This module keeps
//!   that induction.
//! - The rounding analysis of each core entry, the Hermite remainder at the
//!   stored nodes, the propagation constants computed from the stored cores
//!   and the two conversions to the operator norm are ours; the paper has no
//!   operator-norm, rounding or compression bound. The first conversion goes
//!   through the entrywise maximum and the Frobenius norm (theorem). The
//!   second (theorem 2, #1798) charges each site's local error the operator
//!   norm of its exact prefix and the Frobenius norm of the stored suffix,
//!   read from the Gram environments of [`super::gram`]; it avoids the
//!   propagation constants. `eps` is the smaller of the two.
//! - The proof assumes IEEE binary64 arithmetic (A1): only `+ - * /`, `sqrt`
//!   and `mul_add`, which Rust documents as correctly rounded. No other
//!   floating-point function (`powi`, `exp`, ...) computes a bound quantity; a
//!   source-contract test enforces this. Powers of two are built exactly from
//!   their bits ([`pow2_up`]), and other integer powers are products rounded
//!   upward one at a time ([`powi_up`]). Its other assumption,
//!   that the platform `sin` and `cos` err by at most `4u` (A2), is not taken
//!   on trust: Rust does not specify their accuracy, so every phase value the
//!   cores use is checked exactly against the true function
//!   (`trig_check`), and a value that misses returns
//!   [`QuanticsTransformError::InaccurateTrigonometry`]. Everything else the
//!   proof needs is checked here too, and a failed check is an error, never a
//!   weaker bound.
#![cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the certified patched Fourier path adopts it after #1785 (#1777)"
    )
)]

use super::gram::right_gram_diagonals;
use super::trig_check::check_phase;
use super::{
    build_dft_core_tensor, chebyshev_grid, checked_fourier_order, core_entry, core_phase,
    core_phase_argument, core_point, first_fourier_core, fourier_normalization_factor,
    lagrange_formula, lagrange_polynomial, last_fourier_core, node_polynomial,
    normalize_fourier_cores, FourierOptions,
};
use crate::error::QuanticsTransformError;
use num_complex::Complex64;
use std::f64::consts::{PI, SQRT_2};
use tensor4all_core::ColMajorArray;

/// Unit roundoff of binary64.
pub(super) const U: f64 = f64::EPSILON / 2.0;

/// Covers the rounding of the bound arithmetic itself: every bound quantity is
/// a sum or product of nonnegative numbers with fewer than `10^4` roundings in
/// any chain, far below `2^30` unit roundoffs.
pub(super) const SAFETY: f64 = 1.0 + 1.0 / (1u64 << 30) as f64;

/// Absolute slack added to a computed modulus, covering underflow in
/// `re^2 + im^2` for components below about `1e-154`.
const MODULUS_SLACK: f64 = 1e-150;

/// Largest supported number of bits per axis; `sqrt(2^r)` must stay finite.
pub(crate) const MAX_SITES: usize = 1024;

/// Number of core products enumerated for `H(m)` (`m = 1..=PROPAGATION_LENGTH`).
const PROPAGATION_LENGTH: usize = 7;

/// Work budget, in complex multiply-adds, for enumerating the block products
/// behind `G(q)`.
const BLOCK_BUDGET: usize = 1 << 26;

/// Upper bound on `||A - F||_2` for one axis of the uncompressed Fourier MPO,
/// with the terms it is made of so that its size can be traced.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct FourierInterpolantErrorBound {
    /// `eps >= ||A - F||_2`, with `A` the normalized uncompressed interpolant
    /// and `F` the unitary DFT.
    pub(crate) eps: f64,
    /// Bound on the largest entry of `M - Fu`, where `Fu` is the unnormalized
    /// DFT and `M` is the unnormalized operator; `entrywise_eps` is about
    /// `sqrt(N)` times this.
    pub(crate) max_entry_error: f64,
    /// Largest local error a bulk core injects per site (lemma 1).
    pub(crate) local_error: f64,
    /// Largest interpolation remainder per site; part of `local_error`.
    pub(crate) interpolation_error: f64,
    /// Largest propagation constant `H(m)` used, `m <= r - 1`.
    pub(crate) max_propagation: f64,
    /// The bound through the entrywise maximum and the Frobenius norm
    /// (theorem of the design note), `sqrt(N)` times `max_entry_error` plus
    /// the normalization term.
    pub(crate) entrywise_eps: f64,
    /// The telescoped bound (theorem 2 of the design note, #1798): each
    /// site's local error in the operator norm of its exact prefix, times the
    /// Frobenius norm of the stored suffix. `eps` is the smaller of the two.
    pub(crate) telescoped_eps: f64,
}

impl FourierInterpolantErrorBound {
    /// The isometry defect `2 eps + eps^2 >= ||A^H A - I||_2`.
    pub(crate) fn defect(&self) -> f64 {
        (2.0 * self.eps + self.eps * self.eps) * SAFETY
    }
}

/// The part of the bound that depends only on `k` and `sign`: the local error
/// terms of the stored cores and their propagation constants. One certificate
/// serves every number of bits.
#[derive(Clone, Debug)]
pub(crate) struct FourierBoundCertificate {
    /// Error of the first core against the exact left function (`tau_first`).
    pub(crate) first_error: f64,
    /// Local error of a bulk core, maximized over columns (`tau_bulk`).
    pub(crate) local_error: f64,
    /// Local error of the last core, column `beta = 0` (`tau_last`).
    pub(crate) last_error: f64,
    /// `tau1(s, t, beta)` per column `beta` and physical index `p = 2 s + t`.
    pub(crate) first_columns: Vec<[f64; 4]>,
    /// `tau(s, t, beta)` per column `beta` and physical index `p = 2 s + t`;
    /// the last core uses column `0`.
    pub(crate) bulk_columns: Vec<[f64; 4]>,
    /// Largest interpolation remainder over the evaluation points.
    pub(crate) interpolation_error: f64,
    /// `H(m)` for `m = 1..=propagation.len()`, from enumerated products.
    pub(crate) propagation: Vec<f64>,
    /// `G(q)`: largest column sum over all products of `q` bulk cores.
    pub(crate) block_growth: f64,
    /// `q`, the product length behind `block_growth`.
    pub(crate) block_length: usize,
    /// Entries where the near-node shortcut returned 1 at a point that is not
    /// exactly the node; lemma 2 charges them separately.
    pub(crate) inexact_shortcut_entries: usize,
    /// The unnormalized bulk core the checks ran on. Cores used with this
    /// certificate must match it bit for bit ([`Self::check_raw_cores`]).
    bulk: ColMajorArray<Complex64>,
}

/// `eps >= ||A - F||_2` for the operator that
/// [`uncompressed_fourier_cores`](super::uncompressed_fourier_cores)`(r, options)`
/// represents.
///
/// `options.tolerance` and `options.max_bond_dim` do not affect the
/// uncompressed cores and are ignored. For several axes, call this once per
/// axis with that axis's number of bits; [`FourierBoundCertificate`] avoids
/// repeating the `r`-independent work.
///
/// # Errors
///
/// [`QuanticsTransformError::InvalidConfiguration`] for invalid options,
/// `options.normalize == false` (the bound is stated against the unitary DFT),
/// `r < 2`, `r > MAX_SITES`, a failed check of the proof's assumptions, or a
/// bound that overflows.
pub(crate) fn uncompressed_fourier_error_bound(
    r: usize,
    options: &FourierOptions,
) -> Result<FourierInterpolantErrorBound, QuanticsTransformError> {
    FourierBoundCertificate::new(options)?.bound(r)
}

/// Equal shape and bit-identical entries; unlike `==`, this tells `+0` from
/// `-0`.
pub(super) fn same_bits(a: &ColMajorArray<Complex64>, b: &ColMajorArray<Complex64>) -> bool {
    a.shape() == b.shape()
        && a.data().len() == b.data().len()
        && a.data()
            .iter()
            .zip(b.data())
            .all(|(x, y)| same_entry_bits(*x, *y))
}

fn same_entry_bits(a: Complex64, b: Complex64) -> bool {
    a.re.to_bits() == b.re.to_bits() && a.im.to_bits() == b.im.to_bits()
}

pub(super) fn refused(message: impl Into<String>) -> QuanticsTransformError {
    QuanticsTransformError::InvalidConfiguration {
        message: format!("Fourier error bound: {}", message.into()),
    }
}

/// `2^e` exactly, built from its bit pattern (no `powi`, whose precision Rust
/// does not specify). Outside binary64 it returns the nearest power-of-two
/// upper bound: `+inf` above `2^1023`, and `2^-1074` below that.
pub(super) fn pow2_up(e: i64) -> f64 {
    if e > 1023 {
        f64::INFINITY
    } else if e >= -1022 {
        f64::from_bits(((e + 1023) as u64) << 52)
    } else if e >= -1074 {
        f64::from_bits(1_u64 << (e + 1074))
    } else {
        f64::from_bits(1)
    }
}

/// An upper bound on `a b` for `a, b >= 0`, from IEEE operations only (A1).
///
/// Without underflow, `fl(a b) >= a b (1 - u)` and the second product rounds
/// once more, so the result is at least `a b (1 - u)^2 (1 + 4u) >= a b`. If
/// `a b < 2^-1022`, each product loses at most `2^-1075` in absolute terms;
/// the result is then below `2^-1021`, and adding `2^-1022` (rounded with an
/// error of at most `2^-1074`) restores the bound. An overflow gives `+inf`,
/// which the callers refuse.
pub(super) fn mul_up(a: f64, b: f64) -> f64 {
    let product = (a * b) * (1.0 + 4.0 * U);
    if product < 2.0 * f64::MIN_POSITIVE {
        product + f64::MIN_POSITIVE
    } else {
        product
    }
}

/// An upper bound on `x^n` for `x >= 0`, by binary powering with [`mul_up`].
/// Every partial result bounds its exact power from above: `mul_up` of two
/// upper bounds is at least the product of those bounds, hence at least the
/// exact product. No step relies on [`SAFETY`]. Without underflow each
/// `mul_up` overestimates its inputs' product by a factor below `1 + 7u`, and
/// squaring compounds these factors, so the result is below
/// `x^n (1 + 7u)^n`: a relative `8e-13` at `n = 1024`.
pub(super) fn powi_up(x: f64, n: usize) -> f64 {
    let mut result = 1.0_f64;
    let mut base = x;
    let mut n = n;
    while n > 0 {
        if n & 1 == 1 {
            result = mul_up(result, base);
        }
        n >>= 1;
        if n > 0 {
            base = mul_up(base, base);
        }
    }
    result
}

pub(super) fn gamma(k: usize) -> f64 {
    let ku = k as f64 * U;
    ku / (1.0 - ku)
}

/// Upper bound on `|z|`: `sqrt(re^2 + im^2)` has relative error below `3u`.
pub(super) fn modulus_up(z: Complex64) -> f64 {
    (z.re * z.re + z.im * z.im).sqrt() * (1.0 + 4.0 * U) + MODULUS_SLACK
}

/// Upper bound on `||v||_1`.
fn norm1_up(v: &[Complex64]) -> f64 {
    v.iter().map(|&z| modulus_up(z)).sum::<f64>() * (1.0 + gamma(v.len()))
}

/// Check the options a certificate accepts, before any numerical work: valid
/// [`FourierOptions`], `normalize = true` (the bound is stated against the
/// unitary DFT), and a supported interpolation order.
///
/// # Errors
///
/// [`QuanticsTransformError::InvalidConfiguration`] for any of them.
pub(crate) fn validate_certified_options(
    options: &FourierOptions,
) -> Result<(), QuanticsTransformError> {
    options.validate()?;
    if !options.normalize {
        return Err(refused(
            "the bound is stated against the unitary DFT; set normalize = true",
        ));
    }
    checked_fourier_order(options.k).map_err(|error| refused(error.to_string()))?;
    Ok(())
}

impl FourierBoundCertificate {
    /// Rebuild the bulk core for `options`, check the proof's assumptions on
    /// it, and compute the local error terms and propagation constants.
    ///
    /// # Errors
    ///
    /// See [`uncompressed_fourier_error_bound`].
    pub(crate) fn new(options: &FourierOptions) -> Result<Self, QuanticsTransformError> {
        validate_certified_options(options)?;
        let (grid, weights) = chebyshev_grid(options.k)?;
        let bulk = build_dft_core_tensor(&grid, &weights, options.sign)?;
        let columns = column_bounds(&grid, &weights, &bulk, options.sign)?;

        let mut normalized = bulk.clone();
        normalize_fourier_cores(std::slice::from_mut(&mut normalized));
        let count = grid.len();
        let matrices = bit_matrices(&normalized, count);
        // `Ct = S / fh`; scale products of the stored `S` by an upper bound on
        // `1 / fh` per factor.
        let inv_factor = (1.0 / fourier_normalization_factor()) * (1.0 + 4.0 * U);
        let column_sum = matrices
            .iter()
            .map(|matrix| matrix.chunks_exact(count).map(norm1_up).fold(0.0, f64::max))
            .fold(0.0, f64::max);

        let last_columns: Vec<Vec<Complex64>> = matrices
            .iter()
            .map(|matrix| matrix[..count].to_vec())
            .collect();
        let propagation = max_path_norms(
            &matrices,
            count,
            &last_columns,
            PROPAGATION_LENGTH - 1,
            column_sum,
        )
        .into_iter()
        .enumerate()
        .map(|(extra, norm)| norm * powi_up(inv_factor, extra + 1) * SAFETY)
        .collect::<Vec<_>>();

        let block_length = block_length(count);
        let units: Vec<Vec<Complex64>> = (0..count)
            .map(|beta| {
                let mut unit = vec![Complex64::new(0.0, 0.0); count];
                unit[beta] = Complex64::new(1.0, 0.0);
                unit
            })
            .collect();
        let block_growth = max_path_norms(&matrices, count, &units, block_length, column_sum)
            [block_length]
            * powi_up(inv_factor, block_length)
            * SAFETY;

        Ok(Self {
            first_error: columns.first,
            local_error: columns.bulk,
            last_error: columns.last,
            first_columns: columns.first_columns,
            bulk_columns: columns.bulk_columns,
            interpolation_error: columns.interpolation,
            propagation,
            block_growth,
            block_length,
            inexact_shortcut_entries: columns.inexact_shortcuts,
            bulk,
        })
    }

    /// Check that raw (unnormalized, uncompressed) cores are the ones this
    /// certificate analyzed: the first core is the column sum of the checked
    /// bulk core, every middle core is that core, and the last core is its
    /// `beta = 0` column, all bit for bit (`+0` and `-0` differ).
    ///
    /// The certificate rebuilds its own core, so a caller that certifies cores
    /// built elsewhere must call this to bind the bound to them.
    ///
    /// # Errors
    ///
    /// [`QuanticsTransformError::InvalidConfiguration`] if any core differs.
    pub(crate) fn check_raw_cores(
        &self,
        cores: &[ColMajorArray<Complex64>],
    ) -> Result<(), QuanticsTransformError> {
        let first = first_fourier_core(&self.bulk).map_err(QuanticsTransformError::from)?;
        let last = last_fourier_core(&self.bulk).map_err(QuanticsTransformError::from)?;
        let matches = match cores {
            [head, middle @ .., tail] => {
                same_bits(head, &first)
                    && same_bits(tail, &last)
                    && middle.iter().all(|core| same_bits(core, &self.bulk))
            }
            _ => false,
        };
        if matches {
            Ok(())
        } else {
            Err(refused(
                "the cores differ from the cores the certificate analyzed",
            ))
        }
    }

    /// Upper bound on `H(m)`, the largest 1-norm of a product of `m - 1` bulk
    /// cores and one last-core column (`H(0) = 1`). Beyond the enumerated
    /// lengths it uses `H(m) <= G(q)^k H(m - k q)`.
    pub(crate) fn propagation_bound(&self, m: usize) -> f64 {
        let p = self.propagation.len();
        if m == 0 {
            return 1.0;
        }
        if m <= p {
            return self.propagation[m - 1];
        }
        let q = self.block_length;
        let blocks = (m - p).div_ceil(q);
        powi_up(self.block_growth, blocks) * self.propagation[m - blocks * q - 1] * SAFETY
    }

    /// The bound for an axis of `r` bits (theorem of the design note).
    ///
    /// # Errors
    ///
    /// [`QuanticsTransformError::InvalidConfiguration`] when `r < 2`,
    /// `r > MAX_SITES`, or the bound overflows.
    pub(crate) fn bound(
        &self,
        r: usize,
    ) -> Result<FourierInterpolantErrorBound, QuanticsTransformError> {
        if !(2..=MAX_SITES).contains(&r) {
            return Err(refused(format!(
                "number of bits must be in 2..={MAX_SITES}, got {r}"
            )));
        }
        let mut interior = 0.0;
        let mut max_propagation = self.propagation_bound(r - 1);
        for m in 1..r - 1 {
            let h = self.propagation_bound(m);
            interior += h;
            max_propagation = max_propagation.max(h);
        }
        let delta = (self.first_error * self.propagation_bound(r - 1)
            + self.local_error * interior
            + self.last_error)
            * SAFETY;
        // sqrt(2^r) as an exact power of two, times fl(sqrt 2) >= sqrt 2 when
        // r is odd.
        let half = i64::try_from(r / 2).map_err(|_| refused("number of bits overflows"))?;
        let mut sqrt_n = pow2_up(half);
        if r % 2 == 1 {
            sqrt_n *= SQRT_2;
        }
        // kappa >= |fh sqrt(2) - 1|; (1 + kappa)^r <= 1 / (1 - r kappa).
        let r_kappa = r as f64 * (2.0 * U / (1.0 - U));
        let entrywise_eps = (sqrt_n * delta + r_kappa) / (1.0 - r_kappa) * SAFETY;
        let telescoped_eps = (fourier_normalization_factor() * self.telescoped_sum(r)? + r_kappa)
            / (1.0 - r_kappa)
            * SAFETY;
        // Both are proved; a non-finite one (overflow) is never chosen while
        // the other is finite (`f64::min` also ignores a NaN).
        let eps = entrywise_eps.min(telescoped_eps);
        if !eps.is_finite() {
            return Err(refused(format!("the bound overflows at r = {r}")));
        }
        Ok(FourierInterpolantErrorBound {
            eps,
            max_entry_error: delta,
            local_error: self.local_error,
            interpolation_error: self.interpolation_error,
            max_propagation,
            entrywise_eps,
            telescoped_eps,
        })
    }

    /// `sum_j sum_beta T_(j,beta) ||Suf^S_(j,beta)||_F` (theorem 2): `T` is the
    /// Frobenius norm of the four local errors of column `beta` at site `j`,
    /// and `Suf^S_(j,beta)` the stored normalized suffix after site `j` with
    /// open left bond `beta`. The caller multiplies by `fh` and adds the
    /// normalization term; `2^((j-1)/2) fh^n fh^-(n-j) = fh (fh sqrt 2)^(j-1)`
    /// is at most `fh / (1 - n kappa)`.
    fn telescoped_sum(&self, r: usize) -> Result<f64, QuanticsTransformError> {
        let first = first_fourier_core(&self.bulk)?;
        let last = last_fourier_core(&self.bulk)?;
        let mut chain = Vec::with_capacity(r);
        chain.push(first);
        chain.extend((0..r - 2).map(|_| self.bulk.clone()));
        chain.push(last);
        normalize_fourier_cores(&mut chain);
        let suffix = right_gram_diagonals(&chain);
        let column_norm =
            |columns: &[f64; 4]| -> f64 { columns.iter().map(|tau| tau * tau).sum::<f64>().sqrt() };
        let mut total = 0.0;
        for site in 0..r {
            let columns: &[[f64; 4]] = if site == 0 {
                &self.first_columns
            } else if site == r - 1 {
                &self.bulk_columns[..1]
            } else {
                &self.bulk_columns
            };
            let diagonal = &suffix[site + 1];
            if diagonal.len() != columns.len() {
                return Err(refused("a suffix bond does not match the core columns"));
            }
            total += columns
                .iter()
                .zip(diagonal)
                .map(|(columns, &norm_sq)| column_norm(columns) * norm_sq.sqrt())
                .sum::<f64>();
        }
        Ok(total)
    }
}

/// Largest `q <= PROPAGATION_LENGTH` whose enumeration fits [`BLOCK_BUDGET`].
fn block_length(count: usize) -> usize {
    let per_product = count.saturating_mul(count).saturating_mul(count);
    let mut q = 1;
    while q < PROPAGATION_LENGTH
        && per_product.saturating_mul(1usize << (2 * (q + 1))) <= BLOCK_BUDGET
    {
        q += 1;
    }
    q
}

/// The four `count x count` bond matrices of a core, one per `(tau, sigma)`,
/// column-major (`[alpha + count * beta]`).
fn bit_matrices(core: &ColMajorArray<Complex64>, count: usize) -> Vec<Vec<Complex64>> {
    (0..4)
        .map(|physical| {
            let mut matrix = Vec::with_capacity(count * count);
            for beta in 0..count {
                let start = count * (physical + 4 * beta);
                matrix.extend_from_slice(&core.data()[start..start + count]);
            }
            matrix
        })
        .collect()
}

/// For every `i = 0..=depth`, an upper bound on the largest `||X y||_1` over
/// the start vectors `y` and all products `X` of `i` matrices, in exact
/// arithmetic. The rounding of the computed products is enclosed: one
/// matrix–vector step errs by at most `sqrt(2) gamma_(n+2) |M| |y|` (Higham,
/// *Accuracy and Stability of Numerical Algorithms*, 2nd ed., §3.6), and
/// `column_sum` bounds every `||M||_1`.
fn max_path_norms(
    matrices: &[Vec<Complex64>],
    count: usize,
    starts: &[Vec<Complex64>],
    depth: usize,
    column_sum: f64,
) -> Vec<f64> {
    let step_error = SQRT_2 * gamma(count + 2) * column_sum;
    let mut best = vec![0.0_f64; depth + 1];
    // Depth-first, so memory stays at depth + 1 vectors.
    let mut stack: Vec<(Vec<Complex64>, f64, usize)> =
        starts.iter().map(|start| (start.clone(), 0.0, 0)).collect();
    while let Some((vector, error, level)) = stack.pop() {
        let norm = norm1_up(&vector);
        best[level] = best[level].max(norm + error);
        if level == depth {
            continue;
        }
        let next_error = step_error * norm + column_sum * error;
        for matrix in matrices {
            let mut next = vec![Complex64::new(0.0, 0.0); count];
            for (beta, &y) in vector.iter().enumerate() {
                for (out, &m) in next
                    .iter_mut()
                    .zip(&matrix[count * beta..count * (beta + 1)])
                {
                    *out += m * y;
                }
            }
            stack.push((next, next_error, level + 1));
        }
    }
    best
}

/// Checks on the stored nodes and weights that the proof relies on.
fn check_nodes(grid: &[f64], weights: &[f64]) -> Result<(), QuanticsTransformError> {
    if grid.first() != Some(&0.0) {
        return Err(refused("the first Chebyshev node is not exactly 0"));
    }
    if !grid.windows(2).all(|pair| pair[0] < pair[1]) {
        return Err(refused("the Chebyshev nodes are not strictly increasing"));
    }
    if grid.last().is_none_or(|&last| last > 1.0) {
        return Err(refused("the last Chebyshev node exceeds 1"));
    }
    if weights.len() != grid.len() || !weights.iter().all(|w| w.is_finite()) {
        return Err(refused("a barycentric weight is not finite"));
    }
    Ok(())
}

/// Local error terms of the stored cores.
#[derive(Debug)]
struct ColumnBounds {
    first: f64,
    bulk: f64,
    last: f64,
    first_columns: Vec<[f64; 4]>,
    bulk_columns: Vec<[f64; 4]>,
    interpolation: f64,
    inexact_shortcuts: usize,
}

/// Lemmas 1 and 2 of the design note for every column of the unnormalized
/// bulk core `bulk`, which must be the core that `build_dft_core_tensor`
/// produces from `grid`, `weights` and `sign`; any other entry is refused.
fn column_bounds(
    grid: &[f64],
    weights: &[f64],
    bulk: &ColMajorArray<Complex64>,
    sign: f64,
) -> Result<ColumnBounds, QuanticsTransformError> {
    check_nodes(grid, weights)?;
    let count = grid.len();
    let k = count - 1;
    let first = first_fourier_core(bulk)?;
    let gamma_p = gamma(4 * k + 5) / (1.0 - gamma(4 * k + 5));
    let gamma_w = gamma(2 * k + 2);
    // (2 pi)^(k+1) / (k+1)!, rounded up; 2 pi is replaced by the next float.
    let two_pi_up = f64::from_bits((2.0 * PI).to_bits() + 1);
    let mut remainder_factor = 1.0;
    for j in 1..=count {
        remainder_factor = remainder_factor * two_pi_up / j as f64;
    }
    let remainder_factor = remainder_factor * (1.0 + gamma(2 * count)) + f64::MIN_POSITIVE;

    let mut bounds = ColumnBounds {
        first: 0.0,
        bulk: 0.0,
        last: 0.0,
        first_columns: vec![[0.0; 4]; count],
        bulk_columns: vec![[0.0; 4]; count],
        interpolation: 0.0,
        inexact_shortcuts: 0,
    };
    for (beta, &point) in grid.iter().enumerate() {
        for sigma in 0..2 {
            let x = core_point(sigma, point);
            let product = node_polynomial(grid, x);
            let exact_node = grid.iter().any(|&g| x - g == 0.0);
            if product == 0.0 {
                if !exact_node {
                    return Err(refused("the node polynomial underflowed"));
                }
            } else if !product.is_normal() {
                return Err(refused("the node polynomial is not a normal number"));
            }
            let node_bound = if exact_node {
                0.0
            } else {
                product.abs() / (1.0 - gamma_w)
            };
            let interpolation = remainder_factor * node_bound + f64::MIN_POSITIVE;
            bounds.interpolation = bounds.interpolation.max(interpolation);

            // Assumption A2, checked rather than assumed: the angle-zero phase
            // is exactly 1, and the other is within MU of the exact cos and
            // sin of its (rounded) argument.
            let phases = [core_phase(sign, x, 0), core_phase(sign, x, 1)];
            if phases[0] != Complex64::new(1.0, 0.0) {
                return Err(refused("cos(0) or sin(0) is not exact"));
            }
            check_phase(core_phase_argument(sign, x, 1), phases[1])?;

            let mut rho = [0.0_f64; 2];
            let mut rho_unnormalized = [0.0_f64; 2];
            let mut moduli = [0.0_f64; 2];
            for alpha in 0..count {
                let p = lagrange_polynomial(grid, weights, alpha, x);
                if !p.is_finite() {
                    return Err(refused("a Lagrange value is not finite"));
                }
                let (dp, exact_abs) = if x == grid[alpha] {
                    ((p - 1.0).abs(), 1.0)
                } else {
                    let f = lagrange_formula(product, weights[alpha], x - grid[alpha]);
                    if !f.is_finite() {
                        return Err(refused("a Lagrange value is not finite"));
                    }
                    if p != f {
                        bounds.inexact_shortcuts += 1;
                    }
                    ((p - f).abs() + gamma_p * f.abs(), f.abs() * (1.0 + gamma_p))
                };
                for (tau, &phase) in phases.iter().enumerate() {
                    let entry = core_entry(p, phase);
                    let stored = bulk.data()[alpha + count * (2 * tau + sigma + 4 * beta)];
                    if !same_entry_bits(stored, entry) {
                        return Err(refused(
                            "a core entry differs from the arithmetic the proof analyzes",
                        ));
                    }
                    let term = if tau == 0 {
                        dp
                    } else {
                        U * p.abs() * (1.0 + 6.0 * U) + dp * (1.0 + 6.0 * U) + exact_abs * 19.0 * U
                    };
                    let modulus = modulus_up(stored);
                    rho_unnormalized[tau] += term;
                    rho[tau] += term + U * modulus;
                    moduli[tau] += modulus;
                }
            }
            let shift = if sigma == 1 { 7.0 * U } else { 0.0 };
            let first_shift = if sigma == 1 { 4.0 * U } else { 0.0 };
            for tau in 0..2 {
                let local = rho[tau] + interpolation + shift;
                bounds.bulk_columns[beta][2 * tau + sigma] = local * SAFETY;
                bounds.bulk = bounds.bulk.max(local);
                if beta == 0 {
                    bounds.last = bounds.last.max(local);
                }
                let sum = first.data()[2 * tau + sigma + 4 * beta];
                let first_local = rho_unnormalized[tau]
                    + SQRT_2 * gamma(k) * moduli[tau]
                    + U * modulus_up(sum)
                    + first_shift;
                bounds.first_columns[beta][2 * tau + sigma] = first_local * SAFETY;
                bounds.first = bounds.first.max(first_local);
            }
        }
    }
    bounds.first *= SAFETY;
    bounds.bulk *= SAFETY;
    bounds.last *= SAFETY;
    bounds.interpolation *= SAFETY;
    Ok(bounds)
}

#[cfg(test)]
mod tests;
