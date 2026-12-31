//! Scale-safe accumulation of sums of squares.
//!
//! This is shared by the tensor norm and SRC estimator paths so neither needs
//! to duplicate the overflow and underflow handling for finite components.

use num_complex::Complex64;

/// A sum that carries its rounding error along (Knuth's two-sum).
#[derive(Clone, Copy, Debug, Default)]
#[doc(hidden)]
pub struct CompensatedSum {
    sum: f64,
    error: f64,
}

impl CompensatedSum {
    /// Add one value while retaining the rounding error.
    #[inline(always)]
    pub fn add(&mut self, value: f64) {
        let sum = self.sum + value;
        let added = sum - self.sum;
        self.error += (self.sum - (sum - added)) + (value - added);
        self.sum = sum;
    }

    /// Multiply by a power of two, which is exact unless the result underflows.
    pub fn scale(&mut self, factor: f64) {
        self.sum *= factor;
        self.error *= factor;
    }

    /// Return the compensated value.
    pub fn value(&self) -> f64 {
        // The error term of an infinite sum is NaN.
        if self.sum.is_finite() {
            self.sum + self.error
        } else {
            self.sum
        }
    }
}

/// A sum of squares represented as `scale^2 * sumsq`.
///
/// Components are scaled by a power of two before squaring, avoiding harmful
/// intermediate overflow and underflow. This type is public only so sibling
/// crates in the workspace can share the implementation.
#[derive(Debug, Default)]
#[doc(hidden)]
pub struct ScaledSumSquares {
    scale: f64,
    sumsq: CompensatedSum,
    infinite: bool,
}

/// The largest power of two at most `value`, for a positive finite value.
fn power_of_two_scale(value: f64) -> f64 {
    const EXPONENT_BITS: u64 = 0x7ff0_0000_0000_0000;
    f64::from_bits(value.to_bits() & EXPONENT_BITS).max(f64::MIN_POSITIVE)
}

impl ScaledSumSquares {
    fn raise_scale(&mut self, scale: f64) {
        if self.scale < scale {
            let ratio = self.scale / scale;
            self.sumsq.scale(ratio * ratio);
            self.scale = scale;
        }
    }

    /// Add one real component.
    #[inline(always)]
    pub fn add_component(&mut self, value: f64) {
        let value = value.abs();
        if value == 0.0 {
            return;
        }
        if value.is_nan() {
            self.scale = 1.0;
            self.sumsq.add(f64::NAN);
            return;
        }
        if value.is_infinite() {
            self.infinite = true;
            return;
        }
        self.raise_scale(power_of_two_scale(value));
        let ratio = value / self.scale;
        self.sumsq.add(ratio * ratio);
    }

    /// Add the real and imaginary components of one value.
    #[inline(always)]
    pub fn add_components(&mut self, real: f64, imaginary: f64) {
        self.add_component(real);
        self.add_component(imaginary);
    }

    /// Add both components of a complex value.
    #[inline(always)]
    pub fn add_complex(&mut self, value: Complex64) {
        self.add_components(value.re, value.im);
    }

    /// Add the difference of two real components without forming an overflowing
    /// subtraction first.
    pub fn add_component_difference(&mut self, lhs: f64, rhs: f64) {
        if lhs == rhs {
            return;
        }
        if lhs.is_nan() || rhs.is_nan() {
            self.add_component(f64::NAN);
            return;
        }
        if lhs.is_infinite() || rhs.is_infinite() {
            self.add_component(f64::INFINITY);
            return;
        }
        let scale = power_of_two_scale(lhs.abs().max(rhs.abs()));
        self.raise_scale(scale);
        let ratio = (lhs / scale - rhs / scale) * (scale / self.scale);
        self.sumsq.add(ratio * ratio);
    }

    /// Add the complex difference `lhs - rhs` without forming an overflowing
    /// subtraction first.
    pub fn add_components_difference(
        &mut self,
        lhs_real: f64,
        lhs_imaginary: f64,
        rhs_real: f64,
        rhs_imaginary: f64,
    ) {
        self.add_component_difference(lhs_real, rhs_real);
        self.add_component_difference(lhs_imaginary, rhs_imaginary);
    }

    /// Add the difference of two complex values without forming overflowing
    /// component subtractions first.
    pub fn add_complex_difference(&mut self, lhs: Complex64, rhs: Complex64) {
        self.add_components_difference(lhs.re, lhs.im, rhs.re, rhs.im);
    }

    /// Whether no nonzero component has been added.
    pub fn is_zero(&self) -> bool {
        !self.infinite && self.scale == 0.0
    }

    /// Whether an infinite component has been added.
    pub fn is_infinite(&self) -> bool {
        self.infinite
    }

    /// Return the square root of the accumulated sum of squares.
    pub fn norm(&self) -> f64 {
        if self.infinite {
            f64::INFINITY
        } else if self.scale == 0.0 {
            0.0
        } else {
            self.scale * self.sumsq.value().sqrt()
        }
    }

    /// Return `scale * sqrt(sumsq / divisor)` without forming the unaveraged
    /// norm first. This keeps a representable RMS finite even when the norm of
    /// all entries together exceeds `f64::MAX`.
    pub fn root_mean_square(&self, divisor: f64) -> f64 {
        if self.infinite {
            f64::INFINITY
        } else if self.scale == 0.0 {
            0.0
        } else {
            self.scale * (self.sumsq.value() / divisor).sqrt()
        }
    }

    /// Return `factor / norm` while retaining scale until the last division.
    pub fn factor_over_norm(&self, factor: f64) -> f64 {
        if self.infinite {
            0.0
        } else if self.scale == 0.0 {
            factor / 0.0
        } else {
            (factor / self.sumsq.value().sqrt()) / self.scale
        }
    }

    /// Compare this finite positive norm with another without materializing
    /// either norm, which could overflow.
    pub fn is_less_than(&self, other: &Self) -> bool {
        if self.infinite {
            return false;
        }
        if other.infinite {
            return true;
        }
        if self.scale == 0.0 {
            return other.scale != 0.0;
        }
        if other.scale == 0.0 {
            return false;
        }
        // Compares `log2_norm()` values, with the rounding loss fixed in
        // `ratio_to`; harmless because the caller clamps the ratio to 1.
        self.log2_norm() < other.log2_norm()
    }

    /// Return the ratio of this norm to `other` without forming either norm.
    pub fn ratio_to(&self, other: &Self) -> f64 {
        if self.infinite {
            return if other.infinite {
                f64::NAN
            } else {
                f64::INFINITY
            };
        }
        if other.infinite {
            return 0.0;
        }
        if self.scale == 0.0 {
            return 0.0;
        }
        if other.scale == 0.0 {
            return f64::INFINITY;
        }
        let scale_ratio = self.scale / other.scale;
        let sumsq_ratio = self.sumsq.value() / other.sumsq.value();
        scale_ratio * sumsq_ratio.sqrt()
    }

    /// Whether this finite, nonzero norm is at most `bound`, for `bound > 0`.
    pub fn is_at_most(&self, bound: f64) -> bool {
        !self.infinite && self.sumsq.value().sqrt() <= self.in_own_scale(bound, 1.0)
    }

    /// Whether this finite, nonzero norm is at most `factor` times the finite
    /// norm `reference`, for `factor > 0`.
    pub fn is_at_most_times(&self, factor: f64, reference: &Self) -> bool {
        !self.infinite
            && !reference.infinite
            && (self.sumsq.value() / reference.sumsq.value()).sqrt()
                <= self.in_own_scale(factor, reference.scale)
    }

    fn log2_norm(&self) -> f64 {
        self.scale.log2() + 0.5 * self.sumsq.value().log2()
    }

    /// `factor * scale / self.scale`, for a `scale` that is a power of two or zero.
    fn in_own_scale(&self, factor: f64, scale: f64) -> f64 {
        // The order keeps a subnormal `factor` exact when `scale >= self.scale`.
        if scale >= 1.0 {
            factor * scale / self.scale
        } else {
            factor * (scale / self.scale)
        }
    }
}

#[cfg(test)]
mod tests;
