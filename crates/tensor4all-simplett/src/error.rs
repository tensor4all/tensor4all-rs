//! Error types for tensor train operations

use thiserror::Error;

/// Result type for tensor train operations
pub type Result<T> = std::result::Result<T, SimpleTensorTrainError>;

/// Errors that can occur during tensor train operations
///
/// # Examples
///
/// ```
/// use tensor4all_simplett::{SimpleTensorTrainError, SimpleTensorTrain, AbstractTensorTrain};
///
/// // Empty index set triggers IndexLengthMismatch
/// let tt = SimpleTensorTrain::<f64>::constant(&[2, 3], 1.0);
/// let err = tt.evaluate(&[0]).unwrap_err();
/// assert!(matches!(err, SimpleTensorTrainError::IndexLengthMismatch { expected: 2, got: 1 }));
///
/// // DimensionMismatch can be constructed directly
/// let err = SimpleTensorTrainError::DimensionMismatch { site: 3 };
/// assert!(err.to_string().contains("site 3"));
///
/// // InvalidOperation carries an arbitrary message
/// let err = SimpleTensorTrainError::InvalidOperation {
///     message: "test error".to_string(),
/// };
/// assert!(err.to_string().contains("test error"));
/// ```
/// Error type for [`SimpleTensorTrain`](crate::SimpleTensorTrain) operations.
#[derive(Error, Debug)]
pub enum SimpleTensorTrainError {
    /// Dimension mismatch between tensors
    #[error("Dimension mismatch: tensor at site {site} has incompatible dimensions")]
    DimensionMismatch {
        /// The site index where the mismatch occurred
        site: usize,
    },

    /// Invalid index provided
    #[error("Index out of bounds: index {index} at site {site} (max: {max})")]
    IndexOutOfBounds {
        /// The site index where the error occurred
        site: usize,
        /// The invalid index value
        index: usize,
        /// Exclusive upper bound: the number of sites (`len`) of the train.
        /// For a link position `i` the largest valid value is `len - 2`, but
        /// `max` still reports `len`.
        max: usize,
    },

    /// Length mismatch in index set
    #[error("Index set length mismatch: expected {expected}, got {got}")]
    IndexLengthMismatch {
        /// The expected length
        expected: usize,
        /// The actual length provided
        got: usize,
    },

    /// Empty tensor train
    #[error("Tensor train is empty")]
    Empty,

    /// Flat tensor data did not match the requested shape.
    #[error("Tensor data length mismatch: expected {expected} elements, got {got}")]
    DataLengthMismatch {
        /// The element count implied by the requested shape.
        expected: usize,
        /// The number of elements supplied by the caller.
        got: usize,
    },

    /// Invalid operation
    #[error("Invalid operation: {message}")]
    InvalidOperation {
        /// Description of the invalid operation
        message: String,
    },

    /// The caller requested an algorithm unsupported by session compression.
    #[error("session compression does not support {method:?}; use CompressionMethod::SVD")]
    UnsupportedCompressionMethod {
        /// Requested decomposition algorithm.
        method: crate::CompressionMethod,
    },

    /// Matrix CI error
    #[error("Matrix CI error: {0}")]
    MatrixCI(#[from] tensor4all_core::MatrixCIError),
}

/// Validate a site position `i` against a train of `len` sites.
///
/// # Errors
///
/// Returns [`SimpleTensorTrainError::IndexOutOfBounds`] when `i >= len`
/// (including every `i` for an empty train).
///
/// # Examples
///
/// ```
/// use tensor4all_simplett::error::checked_site_index;
///
/// assert_eq!(checked_site_index(1, 2).unwrap(), 1);
/// assert!(checked_site_index(2, 2).is_err());
/// ```
pub fn checked_site_index(i: usize, len: usize) -> Result<usize> {
    if i < len {
        Ok(i)
    } else {
        Err(SimpleTensorTrainError::IndexOutOfBounds {
            site: i,
            index: i,
            max: len,
        })
    }
}

/// Validate a link position `i` (the link between sites `i` and `i + 1`)
/// against a train of `len` sites, and return the site `i + 1` to its right.
///
/// A train of `len` sites has links `0..len - 1`; `i == len - 1` is a valid
/// site but not a valid link. The addition uses `checked_add`, so
/// `i == usize::MAX` is rejected rather than overflowing.
///
/// # Errors
///
/// Returns [`SimpleTensorTrainError::IndexOutOfBounds`] when `i + 1 >= len`
/// or `i + 1` overflows (including every `i` for an empty train).
///
/// # Examples
///
/// ```
/// use tensor4all_simplett::error::checked_link_right_site;
///
/// assert_eq!(checked_link_right_site(0, 2).unwrap(), 1);
/// assert!(checked_link_right_site(1, 2).is_err());
/// assert!(checked_link_right_site(usize::MAX, 2).is_err());
/// assert!(checked_link_right_site(0, 0).is_err());
/// ```
pub fn checked_link_right_site(i: usize, len: usize) -> Result<usize> {
    match i.checked_add(1) {
        Some(right) if right < len => Ok(right),
        _ => Err(SimpleTensorTrainError::IndexOutOfBounds {
            site: i,
            index: i,
            max: len,
        }),
    }
}

#[cfg(test)]
mod tests;
