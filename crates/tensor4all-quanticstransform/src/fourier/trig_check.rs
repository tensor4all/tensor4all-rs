//! Exact check of the platform `sin` and `cos` values a certified Fourier
//! bound uses (#1777, assumption A2).
//!
//! Rust does not specify the accuracy of `f64::sin` and `f64::cos`. The proof
//! charges an absolute error of at most `mu = 4u = 2^-51` for each, so the
//! certificate checks every value it charges instead of assuming it.
//!
//! The check is independent of the platform's floating-point functions. A
//! finite `f64` is a dyadic rational, so for the argument `phi` it compares the
//! value `v` with the Taylor polynomial `T_N(phi)` of degree `N`, both exactly
//! as integers, and adds the Lagrange remainder `|phi|^(N+1) / (N+1)!`, which
//! bounds `|f(phi) - T_N(phi)|` because every derivative of `sin` and `cos` is
//! at most one in modulus. The value passes only if
//! `|v - T_N(phi)| + |phi|^(N+1) / (N+1)! <= mu`, so a pass proves
//! `|v - f(phi)| <= mu`. Nothing in the comparison is rounded. With `N = 61`
//! and `|phi| <= 2 pi (1 + 4u)` the remainder is below `10^-35`.

use super::error_bound::U;
use crate::error::QuanticsTransformError;
use num_bigint::BigInt;
use num_complex::Complex64;

/// Absolute error assumption A2 allows for `sin` and `cos`.
pub(super) const MU: f64 = 4.0 * U;

/// Degree of the Taylor polynomial.
const DEGREE: u32 = 61;

/// The trigonometric function of a checked value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Trig {
    Cos,
    Sin,
}

impl Trig {
    fn name(self) -> &'static str {
        match self {
            Self::Cos => "cos",
            Self::Sin => "sin",
        }
    }
}

/// `x = m 2^e` exactly, for a finite `x`; `(0, 0)` for `±0`.
pub(super) fn dyadic(x: f64) -> (BigInt, i64) {
    debug_assert!(x.is_finite());
    if x == 0.0 {
        return (BigInt::from(0), 0);
    }
    let bits = x.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i64;
    let fraction = (bits & ((1_u64 << 52) - 1)) as i64;
    let (mantissa, exponent) = if biased == 0 {
        (fraction, -1074)
    } else {
        (fraction | (1_i64 << 52), biased - 1075)
    };
    let mantissa = if bits >> 63 == 1 { -mantissa } else { mantissa };
    (BigInt::from(mantissa), exponent)
}

/// `m 2^(e + shift)` for `e + shift >= 0`.
fn scaled(mantissa: &BigInt, exponent: i64, shift: i64) -> BigInt {
    let total = exponent + shift;
    debug_assert!(total >= 0);
    mantissa << (total as usize)
}

/// Whether `|value - f(argument)| <= bound` provably holds, decided exactly.
///
/// `false` means the inequality could not be proved: it fails, or (only for
/// `|argument|` far beyond `2 pi`) the remainder of the Taylor polynomial is
/// too large to decide it. Non-finite inputs return `false`.
pub(super) fn provably_within(function: Trig, argument: f64, value: f64, bound: f64) -> bool {
    if !(argument.is_finite() && value.is_finite() && bound.is_finite()) || bound < 0.0 {
        return false;
    }
    // argument = a / 2^f with an integer a and f >= 0.
    let (mantissa, exponent) = dyadic(argument);
    let (a, f) = if exponent >= 0 {
        (mantissa << (exponent as usize), 0_usize)
    } else {
        (mantissa, (-exponent) as usize)
    };
    let n = DEGREE as usize;
    // Common denominator d = 2^((n+1) f) (n+1)!. The term of degree j is
    // a^j / (2^(j f) j!) = a^j 2^((n+1-j) f) ((n+1)!/j!) / d.
    let mut ratio = vec![BigInt::from(1); n + 2]; // ratio[j] = (n+1)!/j!
    for j in (0..=n).rev() {
        ratio[j] = &ratio[j + 1] * BigInt::from(j + 1);
    }
    let denominator = &ratio[0] << ((n + 1) * f);
    let mut power = BigInt::from(1); // a^j
    let mut polynomial = BigInt::from(0); // T_n(argument) d
    for (j, ratio_j) in ratio.iter().enumerate().take(n + 1) {
        let wanted = match function {
            Trig::Cos => j % 2 == 0,
            Trig::Sin => j % 2 == 1,
        };
        if wanted {
            let term = (&power * ratio_j) << ((n + 1 - j) * f);
            if (j / 2) % 2 == 0 {
                polynomial += term;
            } else {
                polynomial -= term;
            }
        }
        power *= &a;
    }
    // power = a^(n+1), so the remainder times d is |a|^(n+1).
    let remainder = if power < BigInt::from(0) {
        -power
    } else {
        power
    };

    // Scale value and bound to integers over the same denominator.
    let (value_mantissa, value_exponent) = dyadic(value);
    let (bound_mantissa, bound_exponent) = dyadic(bound);
    let shift = 0.max(-value_exponent).max(-bound_exponent);
    let value_scaled = scaled(&value_mantissa, value_exponent, shift) * &denominator;
    let difference = value_scaled - (polynomial << (shift as usize));
    let difference = if difference < BigInt::from(0) {
        -difference
    } else {
        difference
    };
    let left = difference + (remainder << (shift as usize));
    let right = scaled(&bound_mantissa, bound_exponent, shift) * &denominator;
    left <= right
}

/// Check `phase = (cos phi, sin phi)` as the platform computed it against
/// assumption A2: each component within `MU` of the exact value.
///
/// # Errors
///
/// [`QuanticsTransformError::InaccurateTrigonometry`] naming the first
/// component that is not provably within `MU`.
pub(super) fn check_phase(argument: f64, phase: Complex64) -> Result<(), QuanticsTransformError> {
    for (function, value) in [(Trig::Cos, phase.re), (Trig::Sin, phase.im)] {
        if !provably_within(function, argument, value, MU) {
            return Err(QuanticsTransformError::InaccurateTrigonometry {
                function: function.name(),
                argument,
                value,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
