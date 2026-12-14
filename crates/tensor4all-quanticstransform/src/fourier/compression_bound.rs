//! Certified bound `eps >= ||A_c - F||_2` for the **compressed** Fourier MPO
//! (#1777, route B).
//!
//! `A_c` is the operator of the production cores: the Chen–Lindsey cores
//! compressed by the two LU sweeps of [`FourierOptions`] and then normalized,
//! exactly as [`quantics_fourier_operator`](super::quantics_fourier_operator)
//! builds them. The bound adds three terms to the route A bound
//! ([`super::error_bound`]):
//!
//! - the change each sweep step makes to the represented operator;
//! - the normalization rounding of the uncompressed chain;
//! - the normalization rounding of the compressed chain.
//!
//! Each term is a sum over local changes of
//! `sum_(a,b) ||Pre_a||_F ||Delta_ab||_F ||Suf_b||_F`, where the norms of the
//! prefix and suffix come from Gram environments. The derivation (lemmas 5–7)
//! is in `docs/design/fourier-mpo-error-bound.md`.
//!
//! The arithmetic follows assumption A1 of route A (correctly rounded
//! `+ - * /`, `sqrt` and `mul_add` only): the scale `2^(-n/2)` is an exact
//! power of two, and the Gram rescaling `fh^(-2j)` is a power rounded upward
//! product by product.
//!
//! The bound is computed from the cores the sweeps actually produced. It does not
//! rely on the pivot thresholds, so `tolerance` and `max_bond_dim` only change
//! its size.
#![cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the certified patched Fourier path adopts it after #1785 (#1777)"
    )
)]

use super::error_bound::{
    gamma, modulus_up, pow2_up, powi_up, refused, FourierBoundCertificate,
    FourierInterpolantErrorBound, SAFETY, U,
};
use super::{
    compress_fourier_cores, fourier_normalization_factor, normalize_fourier_cores,
    raw_fourier_cores, FourierOptions,
};
use crate::error::QuanticsTransformError;
use num_complex::Complex64;
use std::f64::consts::SQRT_2;
use tensor4all_core::{ChainSweepStep, ColMajorArray, ColMajorArrayRef};
use tensor4all_tensorbackend::explicit::Session;

/// Upper bound on `||A_c - F||_2` for one axis of the compressed Fourier MPO,
/// split into the terms it is made of.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CompressedFourierErrorBound {
    /// `eps >= ||A_c - F||_2`, with `A_c` the normalized compressed operator
    /// and `F` the unitary DFT.
    pub(crate) eps: f64,
    /// Route A: the bound for the normalized uncompressed interpolant.
    pub(crate) interpolant: FourierInterpolantErrorBound,
    /// The change of the represented operator over both LU sweeps, at the
    /// normalized scale (lemma 6).
    pub(crate) sweeps: f64,
    /// Normalization rounding of the uncompressed and compressed chains
    /// together (lemma 7).
    pub(crate) normalization: f64,
}

impl CompressedFourierErrorBound {
    /// The isometry defect `2 eps + eps^2 >= ||A_c^H A_c - I||_2`.
    pub(crate) fn defect(&self) -> f64 {
        (2.0 * self.eps + self.eps * self.eps) * SAFETY
    }
}

/// The production cores for one axis together with their certified bound.
#[derive(Clone, Debug)]
pub(crate) struct CertifiedFourierCores {
    /// Normalized compressed cores, bit-identical to what
    /// [`quantics_fourier_operator`](super::quantics_fourier_operator) builds on
    /// the same execution route.
    pub(crate) cores: Vec<ColMajorArray<Complex64>>,
    /// `eps >= ||A_c - F||_2` for the operator of `cores`.
    pub(crate) bound: CompressedFourierErrorBound,
}

/// Build the production Fourier cores for `r` bits and certify them.
///
/// # Errors
///
/// [`QuanticsTransformError::InvalidConfiguration`] for invalid options,
/// `options.normalize == false`, an unsupported `r`, a failed check of the
/// route A assumptions, or a bound that overflows. Construction errors are
/// those of [`quantics_fourier_operator`](super::quantics_fourier_operator).
pub(crate) fn certified_fourier_cores(
    r: usize,
    options: &FourierOptions,
) -> Result<CertifiedFourierCores, QuanticsTransformError> {
    certified_fourier_cores_with(r, options, None)
}

/// [`certified_fourier_cores`] with the compression products on a
/// caller-held session, matching `quantics_fourier_operator_on_session`.
///
/// # Errors
///
/// As [`certified_fourier_cores`].
pub(crate) fn certified_fourier_cores_on_session(
    r: usize,
    options: &FourierOptions,
    session: &mut Session<'_>,
) -> Result<CertifiedFourierCores, QuanticsTransformError> {
    certified_fourier_cores_with(r, options, Some(session))
}

/// One recorded sweep step: the bond's left site, and the two cores before
/// and after.
struct Step {
    site: usize,
    forward: bool,
    old: [ColMajorArray<Complex64>; 2],
    new: [ColMajorArray<Complex64>; 2],
}

fn owned(view: ColMajorArrayRef<'_, Complex64>) -> ColMajorArray<Complex64> {
    ColMajorArray::new(view.data().to_vec(), view.shape().to_vec()).unwrap_or_else(|error| {
        tensor4all_tensorbackend::invariant_violated(
            "a sweep step core view has a valid shape",
            error,
        )
    })
}

fn certified_fourier_cores_with(
    r: usize,
    options: &FourierOptions,
    session: Option<&mut Session<'_>>,
) -> Result<CertifiedFourierCores, QuanticsTransformError> {
    let certificate = FourierBoundCertificate::new(options)?;
    let interpolant = certificate.bound(r)?;
    let raw = raw_fourier_cores(r, options)?;
    // Route A was proved on the certificate's own rebuilt core; bind it to the
    // cores compressed here.
    certificate.check_raw_cores(&raw)?;

    let mut compressed = raw.clone();
    let mut steps = Vec::new();
    compress_fourier_cores(
        &mut compressed,
        options,
        session,
        |step: ChainSweepStep<'_, Complex64>| {
            steps.push(Step {
                site: step.site,
                forward: step.forward,
                old: [owned(step.old_left), owned(step.old_right)],
                new: [owned(step.new_left), owned(step.new_right)],
            });
        },
    )?;
    let mut cores = compressed.clone();
    normalize_fourier_cores(&mut cores);

    // The chain after the forward sweep, replayed from the recorded steps.
    let mut forward_chain = raw.clone();
    for step in steps.iter().filter(|step| step.forward) {
        forward_chain[step.site] = step.new[0].clone();
        forward_chain[step.site + 1] = step.new[1].clone();
    }

    let forward_prefix = left_gram_diagonals(&forward_chain);
    let raw_suffix = right_gram_diagonals(&raw);
    let compressed_suffix = right_gram_diagonals(&compressed);
    let mut sweeps = 0.0;
    for step in &steps {
        let prefix = &forward_prefix[step.site];
        let suffix = if step.forward {
            &raw_suffix[step.site + 2]
        } else {
            &compressed_suffix[step.site + 2]
        };
        sweeps += local_change_bound(prefix, &block_change(step), suffix);
    }

    let normalization = normalization_bound(&raw, &raw_suffix)
        + normalization_bound(&compressed, &compressed_suffix);

    // fh^n <= 2^(-n/2) / (1 - n kappa), as in the route A theorem.
    let r_kappa = r as f64 * (2.0 * U / (1.0 - U));
    let half = i64::try_from(r / 2).map_err(|_| refused("number of bits overflows"))?;
    let mut scale = pow2_up(-half) / (1.0 - r_kappa);
    if r % 2 == 1 {
        // 1/sqrt(2) rounded up.
        scale *= fourier_normalization_factor() * (1.0 + 4.0 * U);
    }
    let sweeps = sweeps * scale * SAFETY;
    let normalization = normalization * scale * SAFETY;
    let eps = (interpolant.eps + sweeps + normalization) * SAFETY;
    if !eps.is_finite() {
        return Err(refused(format!(
            "the compression bound overflows at r = {r}"
        )));
    }
    Ok(CertifiedFourierCores {
        cores,
        bound: CompressedFourierErrorBound {
            eps,
            interpolant,
            sweeps,
            normalization,
        },
    })
}

/// Combine per-axis bounds `eps_i` into the two values a product of axis
/// operators reports, both rounded up:
///
/// - `max_i eta_i`, `eta_i = 2 eps_i + eps_i^2 >= ||A_i^H A_i - I||_2`, the defect
///   charged for every factor;
/// - `prod_i (1 + eps_i) - 1 >= ||⊗A_i - ⊗F_i||_2`, the distance of the product
///   from the exact multi-axis DFT.
///
/// The second inequality follows by telescoping
/// `⊗A_i - ⊗F_i = sum_k A_1 ⊗ … ⊗ A_(k-1) ⊗ (A_k - F_k) ⊗ F_(k+1) ⊗ …`, with
/// `||A_i||_2 <= 1 + eps_i` and `||F_i||_2 = 1`.
pub(crate) fn fourier_axis_product_bound(eps: &[f64]) -> (f64, f64) {
    let defect = eps
        .iter()
        .map(|&e| (2.0 * e + e * e) * SAFETY)
        .fold(0.0, f64::max);
    // Each step rounds `1 + e` and the product once; `1 + 8u` covers both and
    // the scaling itself. `p - 1` is exact for `p <= 2` (Sterbenz) and within
    // `u` otherwise.
    let product = eps
        .iter()
        .fold(1.0_f64, |p, &e| p * (1.0 + e) * (1.0 + 8.0 * U));
    let approximation = if eps.is_empty() {
        0.0
    } else {
        (product - 1.0) * (1.0 + 2.0 * U) * SAFETY
    };
    (defect, approximation)
}

/// Entry `(a, p, b)` of a core `[left, 4, right]`.
fn entry(core: &ColMajorArray<Complex64>, a: usize, p: usize, b: usize) -> Complex64 {
    let left = core.shape()[0];
    core.data()[a + left * (p + 4 * b)]
}

/// Compensated real dot product (Ogita, Rump and Oishi, *Accurate sum and
/// dot product*, SIAM J. Sci. Comput. 26 (2005), Algorithm 5.3 `Dot2`).
///
/// Returns the computed value and an upper bound on its error:
/// `|value - exact| <= u |value| + gamma_n^2 sum |x_i y_i|` (their
/// Proposition 5.5 bounds the error by `u |exact| + gamma_n^2 sum |x_i y_i|`;
/// the factor `1 + 4u` moves `u |exact|` to `u |value|`), with `n` the number
/// of terms. `TwoProduct` uses the fused multiply-add, which is exact.
fn dot2(terms: &[(f64, f64)]) -> (f64, f64) {
    let mut sum = 0.0_f64;
    let mut compensation = 0.0_f64;
    let mut magnitude = 0.0_f64;
    for &(x, y) in terms {
        let product = x * y;
        let product_error = x.mul_add(y, -product);
        let next = sum + product;
        let z = next - sum;
        let sum_error = (sum - (next - z)) + (product - z);
        sum = next;
        compensation += sum_error + product_error;
        magnitude += (x * y).abs();
    }
    let value = sum + compensation;
    let n = terms.len();
    // The proposition assumes no underflow; the absolute slack covers an
    // underflowing product error, far below any term this module produces.
    let gamma_n = gamma(n);
    let bound = U * value.abs() + gamma_n * gamma_n * magnitude * (1.0 + gamma(n + 2));
    (value, bound * (1.0 + 4.0 * U) + n as f64 * 1e-290)
}

/// Upper bounds on `||Delta_ab||_F`, `Delta = old_l old_r - new_l new_r`, for
/// every outer bond pair, as a `left x right` column-major matrix. Each entry
/// of `Delta` is one compensated dot product over both bonds, so its
/// enclosure is second order in `u`.
fn block_change(step: &Step) -> Vec<f64> {
    let [old_l, old_r] = &step.old;
    let [new_l, new_r] = &step.new;
    let (left, right) = (old_l.shape()[0], old_r.shape()[2]);
    let (old_bond, new_bond) = (old_l.shape()[2], new_l.shape()[2]);
    let mut bounds = vec![0.0; left * right];
    let mut real_terms = Vec::with_capacity(2 * (old_bond + new_bond));
    let mut imag_terms = Vec::with_capacity(2 * (old_bond + new_bond));
    for b in 0..right {
        for a in 0..left {
            let mut squared = 0.0;
            for p in 0..4 {
                for q in 0..4 {
                    real_terms.clear();
                    imag_terms.clear();
                    let pairs = (0..old_bond)
                        .map(|x| (entry(old_l, a, p, x), entry(old_r, x, q, b), 1.0))
                        .chain(
                            (0..new_bond)
                                .map(|y| (entry(new_l, a, p, y), entry(new_r, y, q, b), -1.0)),
                        );
                    for (l, r, sign) in pairs {
                        // (l.re + i l.im)(r.re + i r.im), signs exact.
                        real_terms.push((sign * l.re, r.re));
                        real_terms.push((-sign * l.im, r.im));
                        imag_terms.push((sign * l.re, r.im));
                        imag_terms.push((sign * l.im, r.re));
                    }
                    let (re, re_error) = dot2(&real_terms);
                    let (im, im_error) = dot2(&imag_terms);
                    let re_up = re.abs() + re_error;
                    let im_up = im.abs() + im_error;
                    squared += re_up * re_up + im_up * im_up;
                }
            }
            bounds[a + left * b] = squared.sqrt() * (1.0 + 4.0 * U);
        }
    }
    bounds
}

/// `sum_(a,b) sqrt(prefix_a) change_ab sqrt(suffix_b)` (lemma 5).
fn local_change_bound(prefix: &[f64], change: &[f64], suffix: &[f64]) -> f64 {
    let left = prefix.len();
    let mut total = 0.0;
    for (b, &suffix_b) in suffix.iter().enumerate() {
        let suffix_norm = suffix_b.sqrt();
        for (a, &prefix_a) in prefix.iter().enumerate() {
            total += prefix_a.sqrt() * change[a + left * b] * suffix_norm;
        }
    }
    total * (1.0 + 4.0 * U)
}

/// Lemma 7 for a chain `C` and its stored normalization `S = fl(fh C)`:
/// `sum_j sum_(a,b) ||Pre^Ct_a||_F u ||C_j,ab||_F ||Suf^C_b||_F`, without the
/// final factor `fh^n`. `suffix` holds the right Gram diagonals of `C`.
fn normalization_bound(chain: &[ColMajorArray<Complex64>], suffix: &[Vec<f64>]) -> f64 {
    let mut normalized = chain.to_vec();
    normalize_fourier_cores(&mut normalized);
    let prefix = left_gram_diagonals(&normalized);
    // Ct = S / fh: a prefix of length j has Gram fh^(-2j) times that of S.
    let inverse = 1.0 / fourier_normalization_factor();
    let inverse_square = inverse * inverse * (1.0 + 6.0 * U);
    let mut total = 0.0;
    for (j, core) in chain.iter().enumerate() {
        let (left, right) = (core.shape()[0], core.shape()[2]);
        let scale = powi_up(inverse_square, j);
        let mut perturbation = vec![0.0; left * right];
        for b in 0..right {
            for a in 0..left {
                let squared: f64 = (0..4)
                    .map(|p| {
                        let modulus = modulus_up(entry(core, a, p, b));
                        modulus * modulus
                    })
                    .sum();
                perturbation[a + left * b] = U * squared.sqrt() * (1.0 + 4.0 * U);
            }
        }
        let scaled_prefix: Vec<f64> = prefix[j].iter().map(|&g| g * scale).collect();
        total += local_change_bound(&scaled_prefix, &perturbation, &suffix[j + 1]);
    }
    total
}

/// A Gram environment `G` (column-major, `dim x dim`) with an entrywise bound
/// `error` on `|G_computed - G_exact|`.
struct Gram {
    dim: usize,
    value: Vec<Complex64>,
    error: Vec<f64>,
}

impl Gram {
    fn boundary() -> Self {
        Self {
            dim: 1,
            value: vec![Complex64::new(1.0, 0.0)],
            error: vec![0.0],
        }
    }

    /// Upper bounds on the exact diagonal, `||Pre_a||_F^2` or `||Suf_b||_F^2`.
    fn diagonal(&self) -> Vec<f64> {
        (0..self.dim)
            .map(|a| {
                let index = a + self.dim * a;
                (self.value[index].re.max(0.0) + self.error[index]) * (1.0 + 2.0 * U)
            })
            .collect()
    }
}

/// One step of the Gram recursion through `core`, from the side with bond
/// `inner` to the side with bond `outer`. `at(core, inner, p, outer)` reads
/// the core with the inner bond first.
///
/// `G'[b,c] = sum_(x,p) conj(C[x,p,b]) T[x,p,c]` with
/// `T[x,p,c] = sum_y G[x,y] C[y,p,c]`. The error matrix follows
/// `E' = |C|^T (E + sqrt(2) gamma_(l+2) |G|) |C| + sqrt(2) gamma_(4l+2) |C|^T |T|`.
fn gram_step(gram: &Gram, outer: usize, at: impl Fn(usize, usize, usize) -> Complex64) -> Gram {
    let inner = gram.dim;
    let first = SQRT_2 * gamma(inner + 2);
    let second = SQRT_2 * gamma(4 * inner + 2);
    let index = |x: usize, p: usize, c: usize| x + inner * (p + 4 * c);
    let mut t = vec![Complex64::new(0.0, 0.0); inner * 4 * outer];
    let mut t_error = vec![0.0; inner * 4 * outer];
    for c in 0..outer {
        for p in 0..4 {
            for x in 0..inner {
                let mut value = Complex64::new(0.0, 0.0);
                let mut error = 0.0;
                for y in 0..inner {
                    let g = gram.value[x + inner * y];
                    let core = at(y, p, c);
                    value += g * core;
                    error += (gram.error[x + inner * y] + first * modulus_up(g)) * modulus_up(core);
                }
                t[index(x, p, c)] = value;
                t_error[index(x, p, c)] = error;
            }
        }
    }
    let mut value = vec![Complex64::new(0.0, 0.0); outer * outer];
    let mut error = vec![0.0; outer * outer];
    for c in 0..outer {
        for b in 0..outer {
            let mut sum = Complex64::new(0.0, 0.0);
            let mut bound = 0.0;
            for p in 0..4 {
                for x in 0..inner {
                    let core = at(x, p, b);
                    let tv = t[index(x, p, c)];
                    sum += core.conj() * tv;
                    bound += modulus_up(core) * (t_error[index(x, p, c)] + second * modulus_up(tv));
                }
            }
            value[b + outer * c] = sum;
            error[b + outer * c] = bound * (1.0 + gamma(4 * inner + inner + 8));
        }
    }
    Gram {
        dim: outer,
        value,
        error,
    }
}

/// `result[j]`: upper bounds on `||Pre_a||_F^2` for the prefix `chain[..j]`,
/// `j = 0..=chain.len()`.
fn left_gram_diagonals(chain: &[ColMajorArray<Complex64>]) -> Vec<Vec<f64>> {
    let mut gram = Gram::boundary();
    let mut result = vec![gram.diagonal()];
    for core in chain {
        gram = gram_step(&gram, core.shape()[2], |x, p, c| entry(core, x, p, c));
        result.push(gram.diagonal());
    }
    result
}

/// `result[j]`: upper bounds on `||Suf_b||_F^2` for the suffix `chain[j..]`,
/// `j = 0..=chain.len()`.
fn right_gram_diagonals(chain: &[ColMajorArray<Complex64>]) -> Vec<Vec<f64>> {
    let mut gram = Gram::boundary();
    let mut result = vec![gram.diagonal()];
    for core in chain.iter().rev() {
        gram = gram_step(&gram, core.shape()[0], |y, p, b| entry(core, b, p, y));
        result.push(gram.diagonal());
    }
    result.reverse();
    result
}

#[cfg(test)]
mod tests;
