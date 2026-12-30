//! Shared scalar generators for factorized tensor-network probe vectors.
//!
//! The routines fill one physical-index vector at a time. TreeACI uses
//! Rademacher signs; SRC uses a Gaussian direction scaled to length `sqrt(d)`.
//! Keeping these draws here lets both algorithms use the same probe substrate
//! while retaining their different distributions.

use rand::{Rng, RngCore};

/// Fill one vector with independent Rademacher signs.
///
/// Each entry is exactly `-1` or `1`; the caller owns the per-index ordering
/// and seed so a factorized multi-index probe is stable across executions.
///
/// # Examples
///
/// ```
/// let mut rng = rand::rng();
/// let mut values = [0.0; 8];
/// tensor4all_core::random_probe::fill_rademacher(&mut rng, &mut values);
/// assert!(values.iter().all(|value| value.abs() == 1.0));
/// ```
///
/// # Panics
///
/// This function does not intentionally panic. The supplied random generator
/// must not panic.
pub fn fill_rademacher<R: RngCore + ?Sized>(rng: &mut R, values: &mut [f64]) {
    for value in values {
        *value = if rng.next_u32() & 1 == 0 { 1.0 } else { -1.0 };
    }
}

/// Fill one vector with a Gaussian direction of length `sqrt(d)`.
///
/// Scaling a Gaussian vector to a fixed length prevents the product of probe
/// lengths from varying by many orders of magnitude across a long network.
/// The zero vector maps to all ones, which has the same length for every
/// nonempty input.
///
/// # Examples
///
/// ```
/// let mut rng = rand::rng();
/// let mut values = [0.0; 8];
/// tensor4all_core::random_probe::fill_gaussian_sphere(&mut rng, &mut values);
/// let norm = values.iter().map(|value| value * value).sum::<f64>().sqrt();
/// assert!((norm - 8.0_f64.sqrt()).abs() < 1.0e-12);
/// ```
///
/// # Panics
///
/// This function does not intentionally panic. The supplied random generator
/// must not panic.
pub fn fill_gaussian_sphere<R: Rng + ?Sized>(rng: &mut R, values: &mut [f64]) {
    for value in values.iter_mut() {
        *value = standard_normal(rng);
    }
    scale_to_probe_length(values);
}

fn scale_to_probe_length(vector: &mut [f64]) {
    let norm = vector.iter().map(|value| value * value).sum::<f64>().sqrt();
    if norm == 0.0 {
        vector.fill(1.0);
        return;
    }
    let scale = (vector.len() as f64).sqrt() / norm;
    vector.iter_mut().for_each(|value| *value *= scale);
}

fn standard_normal<R: Rng + ?Sized>(rng: &mut R) -> f64 {
    let u1 = rng.random::<f64>().max(f64::MIN_POSITIVE);
    let u2 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

#[cfg(test)]
mod tests;
