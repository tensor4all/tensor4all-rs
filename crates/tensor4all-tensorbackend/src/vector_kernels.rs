//! Vector operations on contiguous host slices, on one thread.
//!
//! The products run on the kernels of the dense library, which select their
//! instruction set at run time.

use faer::linalg::matmul::{dot::inner_prod, matmul};
use faer::{Accum, ColRef, Conj, MatMut, MatRef, Par};
use num_complex::{Complex32, Complex64};

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
    impl Sealed for num_complex::Complex32 {}
    impl Sealed for num_complex::Complex64 {}
}

/// Two host vectors that have to have the same length do not.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::{HostVectorScalar, VectorLengthMismatch};
///
/// let error = f64::dot_conj(&[1.0, 2.0], &[3.0]).unwrap_err();
/// assert_eq!(error, VectorLengthMismatch { left: 2, right: 1 });
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("vector lengths differ: {left} and {right}")]
pub struct VectorLengthMismatch {
    /// Length of the first vector argument.
    pub left: usize,
    /// Length of the second vector argument.
    pub right: usize,
}

fn check_lengths(left: usize, right: usize) -> Result<(), VectorLengthMismatch> {
    if left == right {
        Ok(())
    } else {
        Err(VectorLengthMismatch { left, right })
    }
}

/// Scalar types with host vector kernels: `f32`, `f64`, `Complex32` and
/// `Complex64`. The trait is sealed.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::HostVectorScalar;
///
/// assert_eq!(f64::dot_conj(&[1.0, 2.0], &[3.0, 4.0])?, 11.0);
/// let mut y = [1.0, 1.0];
/// f64::add_scaled(&mut y, 2.0, &[1.0, 3.0])?;
/// assert_eq!(y, [3.0, 7.0]);
/// # Ok::<(), tensor4all_tensorbackend::VectorLengthMismatch>(())
/// ```
pub trait HostVectorScalar: sealed::Sealed + Copy {
    /// `sum_i conj(a[i]) * b[i]`.
    ///
    /// # Errors
    ///
    /// Returns [`VectorLengthMismatch`] if the lengths differ.
    fn dot_conj(a: &[Self], b: &[Self]) -> Result<Self, VectorLengthMismatch>;

    /// `y[i] += coefficient * x[i]`.
    ///
    /// # Errors
    ///
    /// Returns [`VectorLengthMismatch`], with `y` unchanged, if the lengths
    /// differ.
    fn add_scaled(
        y: &mut [Self],
        coefficient: Self,
        x: &[Self],
    ) -> Result<(), VectorLengthMismatch>;
}

macro_rules! impl_host_vector_scalar {
    ($($scalar:ty),*) => {$(
        impl HostVectorScalar for $scalar {
            fn dot_conj(a: &[Self], b: &[Self]) -> Result<Self, VectorLengthMismatch> {
                check_lengths(a.len(), b.len())?;
                Ok(inner_prod(
                    ColRef::from_slice(a).transpose(),
                    Conj::Yes,
                    ColRef::from_slice(b),
                    Conj::No,
                ))
            }

            fn add_scaled(
                y: &mut [Self],
                coefficient: Self,
                x: &[Self],
            ) -> Result<(), VectorLengthMismatch> {
                check_lengths(y.len(), x.len())?;
                let len = y.len();
                matmul(
                    MatMut::from_column_major_slice_mut(y, len, 1),
                    Accum::Add,
                    MatRef::from_column_major_slice(x, len, 1),
                    MatRef::from_column_major_slice(&[coefficient], 1, 1),
                    <$scalar as num_traits::One>::one(),
                    Par::Seq,
                );
                Ok(())
            }
        }
    )*};
}

impl_host_vector_scalar!(f32, f64, Complex32, Complex64);

#[cfg(test)]
mod tests;
