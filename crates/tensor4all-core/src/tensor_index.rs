//! TensorIndex trait for index operations on tensor-like objects.
//!
//! This trait provides a minimal interface for objects that have external indices
//! and support index replacement operations. It is a subset of `TensorLike` that
//! can be implemented by both dense tensors and tensor networks (like TreeTN).

use crate::IndexLike;
use std::fmt::Debug;

/// The error type and marker bounds shared by [`TensorIndex`] and
/// [`TensorVectorSpace`](crate::TensorVectorSpace).
///
/// Both traits extend this one, so a type implementing both has exactly one
/// `Error` and `T::Error` is unambiguous for `T: TensorVectorSpace + TensorIndex`.
/// A type used only as a Krylov vector implements this trait and
/// `TensorVectorSpace`, without index operations.
///
/// # Examples
///
/// A scalar vector, with no indices, solved by GMRES:
///
/// ```
/// use tensor4all_core::krylov::{gmres_with_truncation, GmresOptions};
/// use tensor4all_core::{AnyScalar, TensorErrorType, TensorVectorSpace, TensorVectorSpaceError};
///
/// #[derive(Clone, Debug)]
/// struct Scalar(f64);
///
/// impl TensorErrorType for Scalar {
///     type Error = TensorVectorSpaceError;
/// }
///
/// impl TensorVectorSpace for Scalar {
///     fn norm_squared(&self) -> Result<f64, Self::Error> {
///         Ok(self.0 * self.0)
///     }
///     fn axpby(&self, a: AnyScalar, other: &Self, b: AnyScalar) -> Result<Self, Self::Error> {
///         Ok(Self(a.real() * self.0 + b.real() * other.0))
///     }
///     fn scale(&self, scalar: AnyScalar) -> Result<Self, Self::Error> {
///         Ok(Self(scalar.real() * self.0))
///     }
///     fn inner_product(&self, other: &Self) -> Result<AnyScalar, Self::Error> {
///         Ok(AnyScalar::new_real(self.0 * other.0))
///     }
///     fn maxabs(&self) -> Result<f64, Self::Error> {
///         Ok(self.0.abs())
///     }
///     fn is_single_precision(&self) -> bool {
///         false
///     }
///     fn is_complex(&self) -> bool {
///         false
///     }
/// }
///
/// // Solve 2 x = 6.
/// let apply_a = |x: &Scalar| Ok(Scalar(2.0 * x.0));
/// let options = GmresOptions::default();
/// let result =
///     gmres_with_truncation(apply_a, &Scalar(6.0), &Scalar(0.0), &options, |_| Ok(())).unwrap();
/// assert!(result.converged);
/// assert!((result.solution.0 - 3.0).abs() < 1e-12);
/// ```
pub trait TensorErrorType: Sized + Clone + Debug + Send + Sync {
    /// Error type for fallible index and vector-space operations.
    ///
    /// Implementations map their internal diagnostics into a typed,
    /// source-preserving error; callers propagating into `anyhow::Result`
    /// keep working through `From`.
    type Error: std::error::Error + Send + Sync + 'static + From<anyhow::Error>;
}

/// Trait for objects that have external indices and support index operations.
///
/// This is a minimal trait that can be implemented by:
/// - Dense tensors (`IdxTensor`)
/// - Tensor networks (`TreeTN`)
/// - Any other structure that organizes tensors with indices
///
/// Its error type is [`TensorErrorType::Error`].
///
/// # Design
///
/// This trait is separate from `TensorLike` to allow tensor networks to implement
/// index operations without needing to implement contraction/factorization operations.
pub trait TensorIndex: TensorErrorType {
    /// The index type used by this object.
    type Index: IndexLike;

    /// Return flattened external indices for this object.
    ///
    /// # Ordering
    ///
    /// The ordering MUST be stable (deterministic). Implementations should:
    /// - Sort indices by their full index identity, or
    /// - Use insertion-ordered storage
    ///
    /// This ensures consistent behavior for hashing, serialization, and comparison.
    fn external_indices(&self) -> Vec<Self::Index>;

    /// Borrow the external indices when the tensor stores them contiguously, or
    /// fall back to [`Self::external_indices`].
    ///
    /// # Returns
    ///
    /// `Cow::Borrowed` when the implementing tensor stores its external indices
    /// as a contiguous slice, or `Cow::Owned` otherwise.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::borrow::Cow;
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorIndex};
    ///
    /// let i = DynIndex::new_dyn(2);
    /// let t = IdxTensor::from_dense(vec![i.clone()], vec![1.0_f64, 2.0]).unwrap();
    /// let indices = t.external_indices_cow();
    /// assert!(matches!(indices, Cow::Borrowed(_)));
    /// assert_eq!(indices.as_ref(), &[i]);
    /// ```
    fn external_indices_cow(&self) -> std::borrow::Cow<'_, [Self::Index]> {
        std::borrow::Cow::Owned(self.external_indices())
    }

    /// Number of external indices.
    ///
    /// Default implementation calls `external_indices().len()`, but implementations
    /// SHOULD override this for efficiency when the count can be computed without
    /// allocating the full index list.
    fn num_external_indices(&self) -> usize {
        self.external_indices().len()
    }

    /// Replace an index in this object.
    ///
    /// This replaces the index equal to `old_index` (including dimension,
    /// prime level, tags, and other identity metadata) with `new_index`.
    /// The storage data is not modified, only the index metadata is changed.
    ///
    /// # Arguments
    ///
    /// * `old_index` - The full index identity to replace
    /// * `new_index` - The new index to use
    ///
    /// # Returns
    ///
    /// A new object with the index replaced.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when `old_index` is not present (a
    /// missing-index failure) or the replacement violates an index identity
    /// invariant (an invalid replacement).
    fn replaceind(
        &self,
        old_index: &Self::Index,
        new_index: &Self::Index,
    ) -> std::result::Result<Self, Self::Error>;

    /// Replace multiple indices in this object.
    ///
    /// This replaces each full index identity in `old_indices` with the
    /// corresponding index in `new_indices`. The storage data is not modified.
    ///
    /// # Arguments
    ///
    /// * `old_indices` - The full index identities to replace
    /// * `new_indices` - The new indices to use
    ///
    /// # Returns
    ///
    /// A new object with the indices replaced.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when an `old_indices` entry is not present
    /// (a missing-index failure), when `old_indices` and `new_indices` differ
    /// in length (a length mismatch), or when the replacement violates an
    /// index identity invariant (an invalid replacement).
    fn replace_indices(
        &self,
        old_indices: &[Self::Index],
        new_indices: &[Self::Index],
    ) -> std::result::Result<Self, Self::Error>;

    /// Replace indices using pairs of (old, new).
    ///
    /// This is a convenience method that wraps `replace_indices`.
    ///
    /// # Arguments
    ///
    /// * `pairs` - Pairs of (old_index, new_index) to replace
    ///
    /// # Returns
    ///
    /// A new object with the indices replaced.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when an `old` entry is not present (a
    /// missing-index failure) or when the replacement violates an index
    /// identity invariant (an invalid replacement); propagates failures from
    /// [`Self::replace_indices`].
    fn replace_indices_pairs(
        &self,
        pairs: &[(Self::Index, Self::Index)],
    ) -> std::result::Result<Self, Self::Error> {
        let (old, new): (Vec<_>, Vec<_>) = pairs.iter().cloned().unzip();
        self.replace_indices(&old, &new)
    }
}
