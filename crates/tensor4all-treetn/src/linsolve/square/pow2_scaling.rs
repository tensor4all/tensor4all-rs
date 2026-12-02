//! Exact power-of-two rescaling for residual enrichment.
//!
//! Multiplying by a power of two is exact unless a result leaves the normal
//! range, so the enrichment step rescales the residual by one `2^k` chosen
//! from its largest entry, after checking that every nonzero entry stays a
//! normal `f64` (see `ResidualEnrichment::MAX_RESIDUAL_SPREAD`).

use anyhow::Result;
use tensor4all_core::{scale_on_session, AnyScalar, IdxTensor, TensorLike};
use tensor4all_tensorbackend::explicit::Session;

/// Largest step of one multiplication, so that every factor `2^k` is a
/// normal `f64`.
const MAX_STEP: i32 = 1000;

/// `2^k` for `|k| <= MAX_STEP`.
fn pow2(k: i32) -> f64 {
    debug_assert!(k.abs() <= MAX_STEP);
    f64::from_bits(((k + 1023) as u64) << 52)
}

/// `floor(log2 |x|)` for a finite nonzero `x`, exact also for subnormal `x`
/// (where `x.log2()` may round across an integer).
pub(super) fn exponent(x: f64) -> i32 {
    debug_assert!(x.is_finite() && x != 0.0);
    let bits = x.to_bits() & !(1 << 63);
    let biased = (bits >> 52) as i32;
    if biased == 0 {
        // Subnormal: x = mantissa * 2^-1074.
        let mantissa = bits & ((1 << 52) - 1);
        -1074 + (63 - mantissa.leading_zeros() as i32)
    } else {
        biased - 1023
    }
}

/// `x * 2^k`, in steps so that no factor overflows or underflows on its own.
pub(super) fn ldexp(mut x: f64, mut k: i32) -> f64 {
    while k != 0 {
        let step = k.clamp(-MAX_STEP, MAX_STEP);
        x *= pow2(step);
        k -= step;
    }
    x
}

/// `t * 2^k`, in exact power-of-two steps.
pub(super) fn scale_pow2<T: TensorLike>(t: &T, mut k: i32) -> Result<T> {
    let mut t = t.clone();
    while k != 0 {
        let step = k.clamp(-MAX_STEP, MAX_STEP);
        t = t.scale(AnyScalar::new_real(pow2(step)))?;
        k -= step;
    }
    Ok(t)
}

/// `floor(log2 maxabs(t))` for a nonzero `t` whose entries are finite. The
/// largest modulus itself overflows for a complex entry whose finite parts
/// give a modulus above `f64::MAX`; it is then read from `t / 2`, which is
/// only inspected, not used further.
///
/// # Errors
///
/// Returns an error when `t` has a non-finite entry or cannot be read.
pub(super) fn largest_exponent<T: TensorLike>(t: &T) -> Result<i32> {
    let largest = t.maxabs()?;
    if largest.is_finite() {
        anyhow::ensure!(largest > 0.0, "largest_exponent of a zero tensor");
        return Ok(exponent(largest));
    }
    let half = scale_pow2(t, -1)?.maxabs()?;
    anyhow::ensure!(
        half.is_finite(),
        "residual enrichment: the local RHS or residual has a non-finite entry"
    );
    Ok(exponent(half) + 1)
}

/// `floor(log2)` of the smallest nonzero entry modulus of `t` together with
/// that modulus, or `None` when `t` is zero. Like the largest modulus, the
/// smallest one overflows when every nonzero entry is complex with finite
/// parts and a modulus above `f64::MAX`; it is then read from `t / 2`, which
/// is only inspected. Halving drops no nonzero entry there, since every
/// nonzero modulus exceeds `f64::MAX`.
///
/// # Errors
///
/// Returns an error when `t` cannot be read or has a NaN entry, or when the
/// smallest nonzero modulus is still infinite after halving (every nonzero
/// entry has an infinite part). An infinite entry beside finite ones is
/// reported by [`largest_exponent`] instead.
pub(super) fn smallest_exponent<T: TensorLike>(t: &T) -> Result<Option<(i32, f64)>> {
    let Some(smallest) = t.min_nonzero_abs()? else {
        return Ok(None);
    };
    if smallest.is_finite() {
        return Ok(Some((exponent(smallest), smallest)));
    }
    let half = scale_pow2(t, -1)?
        .min_nonzero_abs()?
        .filter(|value| value.is_finite());
    let half = half.ok_or_else(|| {
        anyhow::anyhow!("residual enrichment: the local RHS or residual has a non-finite entry")
    })?;
    Ok(Some((exponent(half) + 1, smallest)))
}

/// `coefficient * norm * 2^k` without overflowing the product before the
/// exponent is applied: `coefficient` is split into a mantissa in `[1, 2)`
/// and an exponent first. Returns infinity only when the result itself
/// exceeds `f64::MAX`.
pub(super) fn scaled_product(coefficient: f64, norm: f64, k: i32) -> f64 {
    debug_assert!(coefficient.is_finite() && coefficient > 0.0 && norm.is_finite());
    let coefficient_exp = exponent(coefficient);
    let mantissa = ldexp(coefficient, -coefficient_exp);
    ldexp(mantissa * norm, coefficient_exp.saturating_add(k))
}

pub(super) fn scale_pow2_on_session(
    session: &mut Session<'_>,
    t: &IdxTensor,
    mut k: i32,
) -> Result<IdxTensor> {
    let mut t = t.clone();
    while k != 0 {
        let step = k.clamp(-MAX_STEP, MAX_STEP);
        t = scale_on_session(session, &t, AnyScalar::new_real(pow2(step)))?;
        k -= step;
    }
    Ok(t)
}

pub(super) fn largest_exponent_on_session(session: &mut Session<'_>, t: &IdxTensor) -> Result<i32> {
    let largest = t.maxabs()?;
    if largest.is_finite() {
        anyhow::ensure!(largest > 0.0, "largest_exponent of a zero tensor");
        return Ok(exponent(largest));
    }
    let half = scale_pow2_on_session(session, t, -1)?.maxabs()?;
    anyhow::ensure!(
        half.is_finite(),
        "residual enrichment: the local RHS or residual has a non-finite entry"
    );
    Ok(exponent(half) + 1)
}

pub(super) fn smallest_exponent_on_session(
    session: &mut Session<'_>,
    t: &IdxTensor,
) -> Result<Option<(i32, f64)>> {
    let Some(smallest) = t.min_nonzero_abs()? else {
        return Ok(None);
    };
    if smallest.is_finite() {
        return Ok(Some((exponent(smallest), smallest)));
    }
    let half = scale_pow2_on_session(session, t, -1)?
        .min_nonzero_abs()?
        .filter(|value| value.is_finite());
    let half = half.ok_or_else(|| {
        anyhow::anyhow!("residual enrichment: the local RHS or residual has a non-finite entry")
    })?;
    Ok(Some((exponent(half) + 1, smallest)))
}

#[cfg(test)]
mod tests;
