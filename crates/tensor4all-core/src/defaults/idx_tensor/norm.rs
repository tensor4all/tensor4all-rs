//! Sums of squares for the Frobenius norm and the approximate comparison.
//!
//! Adding the squares one by one loses the small entries of a large tensor
//! (#1973). Here the sum carries its rounding errors along. The tests, with up to
//! 100000 terms in different orders, bound the relative error by
//! `8 * f64::EPSILON`. This is not a bound for every length: the compensation has
//! an error of second order in the roundoff that grows with the number of terms,
//! and a subnormal result is rounded once more.

use num_complex::Complex64;
use tensor4all_tensorbackend::{CompensatedSum, ScaledSumSquares, StorageScalar};

pub(super) type Lassq = ScaledSumSquares;

/// Real components that [`sum_of_squares`] adds without compensation. A larger
/// block is faster and less accurate, see
/// `docs/experiments/2026-12-29-1973-norm-summation.md`.
const BLOCK_COMPONENTS: usize = 64;

/// `sum |factor * value|^2` in `f64`: plain sums over short blocks, added with
/// compensation. NaN if an element is NaN, infinite if a square overflows.
#[inline(always)]
fn sum_of_squares<T: StorageScalar>(values: &[T], factor: f64) -> f64 {
    let block_len = if T::IS_COMPLEX {
        BLOCK_COMPONENTS / 2
    } else {
        BLOCK_COMPONENTS
    };
    if values.len() <= block_len {
        return block_sum_of_squares(values, factor);
    }
    let mut total = CompensatedSum::default();
    for block in values.chunks(block_len) {
        total.add(block_sum_of_squares(block, factor));
    }
    total.value()
}

/// The plain sum of one block, in eight lanes that the compiler can vectorize.
#[inline(always)]
fn block_sum_of_squares<T: StorageScalar>(block: &[T], factor: f64) -> f64 {
    let scaled = |value: T| {
        let (re, im) = value.widened_parts();
        (factor * re, factor * im)
    };
    // Too short for the lanes to pay off.
    if block.len() < 8 {
        return block.iter().fold(0.0, |sum, value| {
            let (re, im) = scaled(*value);
            sum + (re * re + im * im)
        });
    }
    let mut lanes = [0.0_f64; 8];
    let mut rest = 0.0;
    if T::IS_COMPLEX {
        let (chunks, remainder) = block.as_chunks::<4>();
        for chunk in chunks {
            for (pair, value) in lanes.as_chunks_mut::<2>().0.iter_mut().zip(chunk) {
                let (re, im) = scaled(*value);
                pair[0] += re * re;
                pair[1] += im * im;
            }
        }
        for value in remainder {
            let (re, im) = scaled(*value);
            rest += re * re + im * im;
        }
    } else {
        let (chunks, remainder) = block.as_chunks::<8>();
        for chunk in chunks {
            for (lane, value) in lanes.iter_mut().zip(chunk) {
                let (re, _) = scaled(*value);
                *lane += re * re;
            }
        }
        for value in remainder {
            let (re, _) = scaled(*value);
            rest += re * re;
        }
    }
    let [a, b, c, d, e, f, g, h] = lanes;
    (((a + e) + (c + g)) + ((b + f) + (d + h))) + rest
}

/// The norm from the unscaled sum of squares of `len` values, or `None` if the
/// squares overflow or risk underflow, including when individually underflowing
/// squares can add up to a representable result.
fn unscaled_norm(squared: f64, len: usize) -> Option<f64> {
    // Bound the relative rounding error from subnormal component squares.
    // A normal sum above this threshold is large enough that their total
    // rounding error is at most ordinary floating-point roundoff.
    let threshold = f64::MIN_POSITIVE * 2.0 * len.max(1) as f64;
    (squared.is_finite() && squared >= threshold).then(|| squared.sqrt())
}

fn finish<const SQUARED: bool>(norm: f64) -> f64 {
    if SQUARED {
        norm * norm
    } else {
        norm
    }
}

/// Norm over contiguous host values, shared by the compatibility and session routes.
/// A direct sum of squares is sufficient for ordinary magnitudes; otherwise the
/// values are scaled by a power of two first. `None` means a NaN was observed.
pub(crate) fn dense_norm<const SQUARED: bool>(values: &[impl StorageScalar]) -> Option<f64> {
    let squared = sum_of_squares(values, 1.0);
    if squared.is_nan() {
        return None;
    }
    let norm = unscaled_norm(squared, values.len()).unwrap_or_else(|| scaled_norm(values));
    Some(finish::<SQUARED>(norm))
}

/// The norm of values without NaN whose squares overflow or underflow.
#[cold]
fn scaled_norm<T: StorageScalar>(values: &[T]) -> f64 {
    let mut norm = ScaledSumSquares::default();
    for &value in values {
        let (real, imaginary) = value.widened_parts();
        norm.add_components(real, imaginary);
    }
    norm.norm()
}

/// The norm of `len` values that `visit` passes on one at a time, for payloads
/// that are not contiguous. The result is NaN if a value is NaN.
pub(super) fn visited_norm<const SQUARED: bool, E>(
    len: usize,
    visit: impl Fn(&mut dyn FnMut(Complex64)) -> Result<(), E>,
) -> Result<f64, E> {
    let mut squared = CompensatedSum::default();
    visit(&mut |value| squared.add(value.norm_sqr()))?;
    let squared = squared.value();
    if squared.is_nan() {
        return Ok(squared);
    }
    let norm = match unscaled_norm(squared, len) {
        Some(norm) => norm,
        None => {
            let mut scaled = Lassq::default();
            visit(&mut |value| scaled.add_complex(value))?;
            scaled.norm()
        }
    };
    Ok(finish::<SQUARED>(norm))
}

#[cfg(test)]
mod tests;
