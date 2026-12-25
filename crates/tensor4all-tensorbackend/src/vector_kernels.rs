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

/// Scalar types with host vector kernels: `f32`, `f64`, `Complex32` and
/// `Complex64`. The trait is sealed.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::HostVectorScalar;
///
/// assert_eq!(f64::dot_conj(&[1.0, 2.0], &[3.0, 4.0]), 11.0);
/// let mut y = [1.0, 1.0];
/// f64::add_scaled(&mut y, 2.0, &[1.0, 3.0]);
/// assert_eq!(y, [3.0, 7.0]);
/// ```
pub trait HostVectorScalar: sealed::Sealed + Copy {
    /// `sum_i conj(a[i]) * b[i]`.
    ///
    /// # Panics
    ///
    /// Panics if the lengths differ.
    fn dot_conj(a: &[Self], b: &[Self]) -> Self;

    /// `y[i] += coefficient * x[i]`.
    ///
    /// # Panics
    ///
    /// Panics if the lengths differ.
    fn add_scaled(y: &mut [Self], coefficient: Self, x: &[Self]);
}

macro_rules! impl_host_vector_scalar {
    ($($scalar:ty),*) => {$(
        impl HostVectorScalar for $scalar {
            fn dot_conj(a: &[Self], b: &[Self]) -> Self {
                inner_prod(
                    ColRef::from_slice(a).transpose(),
                    Conj::Yes,
                    ColRef::from_slice(b),
                    Conj::No,
                )
            }

            fn add_scaled(y: &mut [Self], coefficient: Self, x: &[Self]) {
                let len = y.len();
                matmul(
                    MatMut::from_column_major_slice_mut(y, len, 1),
                    Accum::Add,
                    MatRef::from_column_major_slice(x, len, 1),
                    MatRef::from_column_major_slice(&[coefficient], 1, 1),
                    <$scalar as num_traits::One>::one(),
                    Par::Seq,
                );
            }
        }
    )*};
}

impl_host_vector_scalar!(f32, f64, Complex32, Complex64);

#[cfg(test)]
mod tests;
