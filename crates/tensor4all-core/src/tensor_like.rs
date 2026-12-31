//! TensorLike trait for unifying tensor types.
//!
//! This module provides a fully generic trait for tensor-like objects that expose
//! external indices and support contraction operations.
//!
//! # Design
//!
//! The trait is **fully generic** (monomorphic), meaning:
//! - No trait objects (`dyn TensorLike`)
//! - Uses associated type for `Index`
//! - All methods return `Self` instead of concrete types
//!
//! For heterogeneous tensor collections, use an enum wrapper.

use crate::any_scalar::AnyScalar;
use crate::index_like::IndexLike;
use crate::tensor_index::{TensorErrorType, TensorIndex};
use crate::truncation::{
    validate_svd_truncation_options, DiscardedNorm, SvdTruncationOptionsError, SvdTruncationPolicy,
};
use crate::TensorElement;
use std::collections::HashSet;
use std::fmt::Debug;
use std::sync::Arc;

// ============================================================================
// Factorization types (non-generic, algorithm-specific)
// ============================================================================

use thiserror::Error;

/// Error type for factorize operations.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{
///     factorize, Canonical, DynIndex, FactorizeOptions, TensorContractionLike, IdxTensor,
/// };
///
/// let i = DynIndex::new_dyn(3);
/// let j = DynIndex::new_dyn(3);
/// let data: Vec<f64> = (0..9).map(|x| x as f64).collect();
/// let tensor = IdxTensor::from_dense(vec![i.clone(), j.clone()], data).unwrap();
///
/// // QR with Canonical::Right is not supported
/// let result = factorize(
///     &tensor,
///     &[i],
///     &FactorizeOptions::qr().with_canonical(Canonical::Right),
/// );
/// assert!(result.is_err());
/// ```
#[derive(Debug, Error)]
pub enum FactorizeError {
    /// RSVD cannot certify a threshold-based truncation policy.
    #[error("RSVD does not support truncation policy {0:?}; specify a fixed max_bond_dim, or select deterministic SVD for rtol/cutoff")]
    UnsupportedTruncationPolicy(
        /// The rejected policy; no deterministic fallback was attempted.
        SvdTruncationPolicy,
    ),
    /// Factorization computation failed.
    ///
    /// The underlying error is preserved as an `anyhow` source, so a typed
    /// cause such as
    /// [`IdxTensorError::UnsupportedExecutionContext`](crate::IdxTensorError::UnsupportedExecutionContext)
    /// stays reachable through `downcast_ref`.
    #[error("Factorization failed: {0}")]
    ComputationError(
        /// The underlying error
        #[from]
        anyhow::Error,
    ),
    /// Invalid relative tolerance value (must be finite and non-negative).
    #[error("Invalid rtol value: {0}. rtol must be finite and non-negative.")]
    InvalidRtol(
        /// The invalid rtol value
        f64,
    ),
    /// Invalid algorithm-specific option combination.
    #[error("Invalid factorize options: {0}")]
    InvalidOptions(
        /// Description of the invalid option combination
        &'static str,
    ),
    /// The storage type is not supported for this operation.
    #[error("Unsupported storage type: {0}")]
    UnsupportedStorage(
        /// Description of the unsupported storage type
        &'static str,
    ),
    /// The canonical direction is not supported for this algorithm.
    #[error("Unsupported canonical direction for this algorithm: {0}")]
    UnsupportedCanonical(
        /// Description of the unsupported canonical direction
        &'static str,
    ),
    /// Error from SVD operation.
    #[error("SVD error: {0}")]
    SvdError(
        /// The underlying SVD error
        #[from]
        crate::svd::SvdError,
    ),
    /// Error from QR operation.
    #[error("QR error: {0}")]
    QrError(
        /// The underlying QR error
        #[from]
        crate::qr::QrError,
    ),
    /// Error from matrix CI operation.
    #[error("Matrix CI error: {0}")]
    MatrixCIError(
        /// The underlying matrix CI error
        #[from]
        crate::MatrixCIError,
    ),
}

/// Factorization algorithm.
///
/// Determines which matrix decomposition is used by [`TensorFactorizationLike::factorize`].
///
/// # Examples
///
/// ```
/// use tensor4all_core::FactorizeAlg;
///
/// // Default is SVD
/// assert_eq!(FactorizeAlg::default(), FactorizeAlg::SVD);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FactorizeAlg {
    /// Singular Value Decomposition.
    #[default]
    SVD,
    /// Fixed-rank randomized SVD; requires a positive rank cap and dense
    /// `f64`/`Complex64`. `f32`/`Complex32` are unsupported.
    RSVD,
    /// QR decomposition.
    QR,
    /// Rank-revealing LU decomposition.
    LU,
    /// Cross Interpolation (LU-based).
    CI,
}

/// Canonical direction for factorization.
///
/// This determines which factor is "canonical" (orthogonal for SVD/QR,
/// or unit-diagonal for LU/CI).
///
/// # Examples
///
/// ```
/// use tensor4all_core::{
///     factorize, Canonical, DynIndex, FactorizeOptions, TensorContractionLike, IdxTensor,
/// };
///
/// let i = DynIndex::new_dyn(3);
/// let j = DynIndex::new_dyn(3);
/// let data: Vec<f64> = (0..9).map(|x| x as f64).collect();
/// let tensor = IdxTensor::from_dense(vec![i.clone(), j.clone()], data).unwrap();
///
/// // Left canonical: left factor has orthonormal columns
/// let left_result = factorize(
///     &tensor,
///     &[i.clone()],
///     &FactorizeOptions::svd().with_canonical(Canonical::Left),
/// ).unwrap();
///
/// // Right canonical: right factor has orthonormal rows
/// let right_result = factorize(
///     &tensor,
///     &[i.clone()],
///     &FactorizeOptions::svd().with_canonical(Canonical::Right),
/// ).unwrap();
///
/// // Both recover the same tensor
/// let recovered_left = left_result.left.contract_pair(&left_result.right).unwrap();
/// let recovered_right = right_result.left.contract_pair(&right_result.right).unwrap();
/// assert!(recovered_left.distance(&recovered_right).unwrap() < 1e-12);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Canonical {
    /// Left factor is canonical.
    /// - SVD: L=U (orthogonal), R=S*V
    /// - QR: L=Q (orthogonal), R=R
    /// - LU/CI: L has unit diagonal
    #[default]
    Left,
    /// Right factor is canonical.
    /// - SVD: L=U*S, R=V (orthogonal)
    /// - QR: Not supported (would need LQ)
    /// - LU/CI: U has unit diagonal
    Right,
}

/// Options for tensor factorization.
///
/// Controls the algorithm, canonical direction, and truncation parameters
/// for [`TensorFactorizationLike::factorize`].
///
/// # Defaults
///
/// - Algorithm: SVD
/// - Canonical: Left (left factor is orthogonal)
/// - max_bond_dim: `None` (no rank limit)
/// - svd_policy: `None` (uses the SVD global default policy)
/// - qr_rtol: `None` (uses the QR global default tolerance)
///
/// # Field Interactions
///
/// - `svd_policy` is only valid for `FactorizeAlg::SVD`.
/// - `qr_rtol` is only valid for `FactorizeAlg::QR`.
/// - `max_bond_dim` is independent of the algorithm-specific tolerance settings.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{
///     factorize, Canonical, DynIndex, FactorizeOptions, IdxTensor,
/// };
///
/// let i = DynIndex::new_dyn(4);
/// let j = DynIndex::new_dyn(4);
/// let mut data = vec![0.0_f64; 16];
/// data[0] = 1.0;  // rank-1 matrix
/// let tensor = IdxTensor::from_dense(vec![i.clone(), j.clone()], data).unwrap();
///
/// // SVD with an explicit policy
/// let opts = FactorizeOptions::svd()
///     .with_svd_policy(tensor4all_core::SvdTruncationPolicy::new(1e-10));
/// let result = factorize(&tensor, &[i.clone()], &opts).unwrap();
/// assert_eq!(result.rank, 1);
///
/// // QR with max-rank truncation
/// let opts = FactorizeOptions::qr().with_qr_rtol(1e-8).with_max_bond_dim(2);
/// let result = factorize(&tensor, &[i.clone()], &opts).unwrap();
/// assert!(result.rank <= 2);
/// ```
#[derive(Debug, Clone)]
pub struct FactorizeOptions {
    /// Factorization algorithm to use.
    pub alg: FactorizeAlg,
    /// Canonical direction.
    pub canonical: Canonical,
    /// Maximum rank for truncation.
    /// If `None`, no rank limit is applied to deterministic methods; RSVD
    /// requires a positive rank cap.
    pub max_bond_dim: Option<usize>,
    /// SVD truncation policy.
    /// If `None`, deterministic SVD uses its global default. RSVD ignores
    /// global defaults and rejects every explicit threshold policy.
    pub svd_policy: Option<SvdTruncationPolicy>,
    /// QR-specific relative tolerance.
    /// If `None`, uses the QR global default.
    pub qr_rtol: Option<f64>,
    /// Gaussian sketch options for RSVD; ignored by deterministic algorithms.
    pub randomized: crate::RangeOptions,
    /// Seed for convenience RSVD calls. Caller-RNG entries ignore this field.
    pub rsvd_seed: u64,
}

impl Default for FactorizeOptions {
    fn default() -> Self {
        Self {
            alg: FactorizeAlg::SVD,
            canonical: Canonical::Left,
            max_bond_dim: None,
            svd_policy: None,
            qr_rtol: None,
            randomized: crate::RangeOptions::default(),
            rsvd_seed: 0,
        }
    }
}

impl FactorizeOptions {
    /// Create fixed-rank RSVD options with the default sketch and seed zero.
    ///
    /// `max_bond_dim` must be positive. Global truncation defaults are ignored;
    /// an explicit `svd_policy` or `qr_rtol` is rejected.
    /// Only dense `f64`/`Complex64` inputs are supported, not `f32`/`Complex32`.
    ///
    /// # Examples
    /// ```
    /// use tensor4all_core::{FactorizeAlg, FactorizeOptions};
    /// let options = FactorizeOptions::rsvd(3);
    /// assert_eq!(options.alg, FactorizeAlg::RSVD);
    /// assert_eq!(options.max_bond_dim, Some(3));
    /// ```
    pub fn rsvd(max_bond_dim: usize) -> Self {
        Self {
            alg: FactorizeAlg::RSVD,
            max_bond_dim: Some(max_bond_dim),
            ..Self::default()
        }
    }

    /// Create options for SVD factorization.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{FactorizeAlg, FactorizeOptions};
    ///
    /// let opts = FactorizeOptions::svd();
    /// assert_eq!(opts.alg, FactorizeAlg::SVD);
    /// ```
    pub fn svd() -> Self {
        Self {
            alg: FactorizeAlg::SVD,
            ..Default::default()
        }
    }

    /// Create options for QR factorization.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{FactorizeAlg, FactorizeOptions};
    ///
    /// let opts = FactorizeOptions::qr();
    /// assert_eq!(opts.alg, FactorizeAlg::QR);
    /// ```
    pub fn qr() -> Self {
        Self {
            alg: FactorizeAlg::QR,
            ..Default::default()
        }
    }

    /// Create options for LU factorization.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{FactorizeAlg, FactorizeOptions};
    ///
    /// let opts = FactorizeOptions::lu();
    /// assert_eq!(opts.alg, FactorizeAlg::LU);
    /// ```
    pub fn lu() -> Self {
        Self {
            alg: FactorizeAlg::LU,
            ..Default::default()
        }
    }

    /// Create options for CI factorization.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{FactorizeAlg, FactorizeOptions};
    ///
    /// let opts = FactorizeOptions::ci();
    /// assert_eq!(opts.alg, FactorizeAlg::CI);
    /// ```
    pub fn ci() -> Self {
        Self {
            alg: FactorizeAlg::CI,
            ..Default::default()
        }
    }

    /// Set canonical direction.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{Canonical, FactorizeOptions};
    ///
    /// let opts = FactorizeOptions::svd().with_canonical(Canonical::Right);
    /// assert_eq!(opts.canonical, Canonical::Right);
    /// ```
    pub fn with_canonical(mut self, canonical: Canonical) -> Self {
        self.canonical = canonical;
        self
    }

    /// Set the SVD truncation policy.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{FactorizeOptions, SvdTruncationPolicy};
    ///
    /// let opts = FactorizeOptions::svd().with_svd_policy(SvdTruncationPolicy::new(1e-8));
    /// assert_eq!(opts.svd_policy, Some(SvdTruncationPolicy::new(1e-8)));
    /// ```
    pub fn with_svd_policy(mut self, policy: SvdTruncationPolicy) -> Self {
        self.svd_policy = Some(policy);
        self
    }

    /// Set the QR-specific relative tolerance.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::FactorizeOptions;
    ///
    /// let opts = FactorizeOptions::qr().with_qr_rtol(1e-8);
    /// assert_eq!(opts.qr_rtol, Some(1e-8));
    /// ```
    pub fn with_qr_rtol(mut self, rtol: f64) -> Self {
        self.qr_rtol = Some(rtol);
        self
    }

    /// Set maximum rank.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::FactorizeOptions;
    ///
    /// let opts = FactorizeOptions::svd().with_max_bond_dim(10);
    /// assert_eq!(opts.max_bond_dim, Some(10));
    /// ```
    pub fn with_max_bond_dim(mut self, max_bond_dim: usize) -> Self {
        self.max_bond_dim = Some(max_bond_dim);
        self
    }

    /// Validate that the selected fields make sense for the chosen algorithm.
    ///
    /// Validates max bond dimension and explicit SVD policy thresholds through
    /// the shared [`validate_svd_truncation_options`] seam, then checks the
    /// algorithm/option compatibility rules.
    ///
    /// # Errors
    ///
    /// Returns [`FactorizeError::InvalidOptions`] if an algorithm is paired with
    /// unsupported algorithm-specific truncation settings, or if `max_bond_dim`
    /// is zero or an SVD policy threshold is non-finite/negative. Returns
    /// [`FactorizeError::UnsupportedTruncationPolicy`] for every RSVD threshold
    /// policy; specify a fixed rank or select deterministic SVD instead.
    pub fn validate(&self) -> std::result::Result<(), FactorizeError> {
        if self.alg == FactorizeAlg::RSVD {
            if let Some(policy) = self.svd_policy {
                return Err(FactorizeError::UnsupportedTruncationPolicy(policy));
            }
        }
        validate_svd_truncation_options(self.max_bond_dim, self.svd_policy).map_err(|error| {
            FactorizeError::InvalidOptions(match error {
                SvdTruncationOptionsError::ZeroMaxBondDim => "max_bond_dim must be at least 1",
                SvdTruncationOptionsError::InvalidThreshold(_) => {
                    "SVD truncation threshold must be finite and non-negative"
                }
            })
        })?;

        match self.alg {
            FactorizeAlg::RSVD => {
                if self.max_bond_dim.is_none() {
                    return Err(FactorizeError::InvalidOptions("RSVD requires max_bond_dim"));
                }
                if self.qr_rtol.is_some() {
                    return Err(FactorizeError::InvalidOptions(
                        "RSVD does not accept qr_rtol; specify a fixed max_bond_dim",
                    ));
                }
                self.max_bond_dim
                    .and_then(|rank| rank.checked_add(self.randomized.oversampling))
                    .ok_or(FactorizeError::InvalidOptions(
                        "rank + oversampling overflows usize",
                    ))?;
            }
            FactorizeAlg::SVD => {
                if self.qr_rtol.is_some() {
                    return Err(FactorizeError::InvalidOptions(
                        "SVD factorization does not accept qr_rtol",
                    ));
                }
            }
            FactorizeAlg::QR => {
                if self.svd_policy.is_some() {
                    return Err(FactorizeError::InvalidOptions(
                        "QR factorization does not accept svd_policy",
                    ));
                }
            }
            FactorizeAlg::LU | FactorizeAlg::CI => {
                if self.svd_policy.is_some() {
                    return Err(FactorizeError::InvalidOptions(
                        "LU/CI factorization does not accept svd_policy",
                    ));
                }
                if self.qr_rtol.is_some() {
                    return Err(FactorizeError::InvalidOptions(
                        "LU/CI factorization does not accept qr_rtol",
                    ));
                }
            }
        }

        Ok(())
    }
}

/// Result of tensor factorization.
///
/// Contains the two factors, the bond index connecting them, and metadata
/// about the decomposition. The original tensor can be recovered (up to
/// truncation error) by contracting `left` and `right` along `bond_index`.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{
///     factorize, DynIndex, FactorizeOptions, TensorContractionLike, IdxTensor,
/// };
///
/// let i = DynIndex::new_dyn(3);
/// let j = DynIndex::new_dyn(4);
/// let data: Vec<f64> = (0..12).map(|x| x as f64).collect();
/// let tensor = IdxTensor::from_dense(vec![i.clone(), j.clone()], data).unwrap();
///
/// let result = factorize(&tensor, &[i.clone()], &FactorizeOptions::svd()).unwrap();
///
/// // Contracting left * right recovers the original tensor
/// let recovered = result.left.contract_pair(&result.right).unwrap();
/// assert!(tensor.distance(&recovered).unwrap() < 1e-12);
///
/// // SVD provides singular values
/// assert!(result.singular_values.is_some());
/// assert_eq!(result.singular_values.as_ref().unwrap().len(), result.rank);
/// ```
///
/// This struct is `#[non_exhaustive]`: it carries a private
/// algorithm-internal field (`incremental_qr_state`) that downstream crates
/// cannot see or set, so external construction always goes through
/// [`FactorizeResult::new`] rather than struct-literal syntax.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct FactorizeResult<T: TensorIndex> {
    /// Left factor tensor.
    pub left: T,
    /// Right factor tensor.
    pub right: T,
    /// Bond index connecting left and right factors.
    pub bond_index: T::Index,
    /// Retained singular values (SVD or the projected matrix for RSVD).
    pub singular_values: Option<Vec<f64>>,
    /// Retained bond dimension of the factorization.
    ///
    /// Tensor LU/CI factorization represents a rank-zero matrix selection
    /// with a dimension-one bond and an exactly zero product. The selected
    /// canonical factor keeps its unit diagonal; the other factor is zero.
    pub rank: usize,
    /// Norm that a truncated SVD discarded, from the singular values it dropped.
    ///
    /// `None` for every other algorithm, for a full-rank SVD, for a rank chosen
    /// by the caller, and for the Gram-matrix route of
    /// [`TensorFactorizationLike::factorize_auto`]: it takes square roots of
    /// eigenvalues, so its small singular values are rounding noise.
    pub discarded_norm: Option<DiscardedNorm>,
    #[cfg(feature = "global-defaults")]
    incremental_qr_state: Option<IncrementalQrState>,
}

#[cfg(feature = "global-defaults")]
#[derive(Debug, Clone)]
pub(crate) enum IncrementalQrState {
    F64(tensor4all_tensorbackend::IncrementalQr<f64>),
    C64(tensor4all_tensorbackend::IncrementalQr<num_complex::Complex64>),
}

impl<T: TensorIndex> FactorizeResult<T> {
    /// Construct a factorization result without an algorithm-private update
    /// state.
    ///
    /// # Arguments
    /// * `left` - Left factor tensor.
    /// * `right` - Right factor tensor.
    /// * `bond_index` - Index connecting the two factors.
    /// * `singular_values` - Singular values when the result came from SVD.
    /// * `rank` - Number of columns in the factorization.
    ///
    /// # Returns
    /// A factorization result suitable for public factorization APIs, with
    /// `discarded_norm` unset. Native incremental QR callers attach their
    /// private update state afterward.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, FactorizeResult, IdxTensor};
    ///
    /// let left_index = DynIndex::new_dyn(1);
    /// let bond = DynIndex::new_bond(1).unwrap();
    /// let left = IdxTensor::from_dense(vec![left_index.clone(), bond.clone()], vec![1.0]).unwrap();
    /// let right = IdxTensor::from_dense(vec![bond.clone()], vec![2.0]).unwrap();
    /// let result = FactorizeResult::new(left, right, bond, None, 1);
    /// assert_eq!(result.rank, 1);
    /// ```
    pub fn new(
        left: T,
        right: T,
        bond_index: T::Index,
        singular_values: Option<Vec<f64>>,
        rank: usize,
    ) -> Self {
        Self {
            left,
            right,
            bond_index,
            singular_values,
            rank,
            discarded_norm: None,
            #[cfg(feature = "global-defaults")]
            incremental_qr_state: None,
        }
    }

    #[cfg(feature = "global-defaults")]
    pub(crate) fn with_incremental_qr_state(mut self, state: IncrementalQrState) -> Self {
        self.incremental_qr_state = Some(state);
        self
    }

    #[cfg(feature = "global-defaults")]
    pub(crate) fn incremental_qr_state(&self) -> Option<&IncrementalQrState> {
        self.incremental_qr_state.as_ref()
    }

    #[cfg(feature = "global-defaults")]
    pub(crate) fn take_incremental_qr_state(mut self) -> (Self, Option<IncrementalQrState>) {
        let state = self.incremental_qr_state.take();
        (self, state)
    }
}

mod probe_growth;
pub use probe_growth::ProbeBatchGrowth;
pub(crate) use probe_growth::{BasisValues, InverseAdjoint, SessionBasis};

// ============================================================================
// Contraction types
// ============================================================================

/// Linearization order used when fusing or unfusing multiple logical indices
/// into one physical index.
///
/// This matters for exact reshape-style operations such as replacing one fused
/// index with several unfused indices.
///
/// # Examples
///
/// ```
/// use tensor4all_core::LinearizationOrder;
///
/// assert_eq!(LinearizationOrder::ColumnMajor.as_str(), "column-major");
/// assert_eq!(LinearizationOrder::RowMajor.as_str(), "row-major");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearizationOrder {
    /// First index changes fastest.
    ColumnMajor,
    /// Last index changes fastest.
    RowMajor,
}

impl LinearizationOrder {
    /// Return a short human-readable description.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::LinearizationOrder;
    ///
    /// assert_eq!(LinearizationOrder::ColumnMajor.as_str(), "column-major");
    /// ```
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ColumnMajor => "column-major",
            Self::RowMajor => "row-major",
        }
    }
}

// ============================================================================
// Capability traits (fully generic)
// ============================================================================

/// Generic adapter error used by vector-space implementations whose concrete
/// backend error is not part of their public API.
///
/// # Examples
///
/// ```
/// use tensor4all_core::TensorVectorSpaceError;
///
/// let error = TensorVectorSpaceError::from(anyhow::anyhow!("backend failed"));
/// assert!(error.to_string().contains("backend failed"));
/// ```
#[derive(Debug, thiserror::Error)]
#[error("tensor vector-space operation failed: {source}")]
pub struct TensorVectorSpaceError {
    #[source]
    source: Arc<dyn std::error::Error + Send + Sync + 'static>,
}

impl From<anyhow::Error> for TensorVectorSpaceError {
    fn from(source: anyhow::Error) -> Self {
        Self {
            source: Arc::from(source.into_boxed_dyn_error()),
        }
    }
}

/// Vector-space operations for iterative linear algebra over tensor-like values.
///
/// This trait intentionally does not require tensor contraction/einsum,
/// factorization, or tensor-network construction. Krylov solvers should depend
/// on this trait instead of [`TensorLike`] so block vectors and other abstract
/// state types do not have to provide unrelated tensor-network operations,
/// index operations ([`TensorIndex`]) included. Its error type is
/// [`TensorErrorType::Error`].
pub trait TensorVectorSpace: TensorErrorType {
    /// Compute the squared Frobenius norm of the tensor.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when the norm cannot be evaluated (a materialization
    /// or backend failure).
    ///
    /// # Examples
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorVectorSpace};
    ///
    /// let index = DynIndex::new_dyn(2);
    /// let tensor = IdxTensor::from_dense(vec![index], vec![3.0_f64, 4.0])?;
    /// assert!((TensorVectorSpace::norm_squared(&tensor)? - 25.0).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    fn norm_squared(&self) -> std::result::Result<f64, Self::Error>;

    /// Compute a linear combination: `a * self + b * other`.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when the operands have incompatible index spaces
    /// (an index-space mismatch) or the underlying arithmetic or backend
    /// computation reports a failure.
    fn axpby(
        &self,
        a: AnyScalar,
        other: &Self,
        b: AnyScalar,
    ) -> std::result::Result<Self, Self::Error>;

    /// Scalar multiplication.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when the scalar coefficient is invalid for the
    /// tensor's scalar type or the underlying backend computation reports a
    /// failure.
    fn scale(&self, scalar: AnyScalar) -> std::result::Result<Self, Self::Error>;

    /// Real scalar multiplication in a caller-owned execution context.
    ///
    /// Context-scoped counterpart of [`Self::scale`] for real factors: the
    /// scalar is constructed in the tensor's owning runtime (explicit upload
    /// for CUDA), so explicit-context tensors never enter the process-global
    /// default context.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` with an `UnsupportedStorage` failure when scoped
    /// scaling is unsupported for this tensor type; other failures report a
    /// missing tensor context, an invalid payload, or a backend failure.
    fn scale_in(
        &self,
        _factor: f64,
        _context: &tensor4all_tensorbackend::ExecutionContext,
    ) -> std::result::Result<Self, Self::Error> {
        Err(anyhow::anyhow!("context-scoped scaling is not supported for this tensor type").into())
    }

    /// Inner product (dot product) of two tensors.
    ///
    /// Computes `⟨self, other⟩ = Σ conj(self)_i * other_i`.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when the operands have incompatible index spaces
    /// (an index-space mismatch) or the underlying contraction or backend
    /// computation reports a failure.
    fn inner_product(&self, other: &Self) -> std::result::Result<AnyScalar, Self::Error>;

    /// Compute inner products `⟨basis[i], vector⟩` for each vector in `basis`.
    ///
    /// Entry `i` of the returned vector equals `basis[i].inner_product(vector)`.
    /// The default implementation calls [`Self::inner_product`] one basis vector
    /// at a time; dense implementors such as [`IdxTensor`](crate::IdxTensor)
    /// override this with a batched pass over contiguous host payloads.
    ///
    /// # Arguments
    ///
    /// * `basis` - Left-hand vectors (conjugated in the inner product).
    /// * `vector` - Right-hand vector.
    ///
    /// # Returns
    ///
    /// A vector of length `basis.len()` containing `⟨basis[i], vector⟩` for each
    /// basis vector, or an empty vector when `basis` is empty.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when any basis vector fails [`Self::inner_product`]
    /// against `vector` (for example an index-dimension mismatch, duplicate
    /// indices, an unsupported storage layout, or a contraction or backend
    /// computation failure).
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorVectorSpace};
    ///
    /// let i = DynIndex::new_dyn(2);
    /// let e0 = IdxTensor::from_dense(vec![i.clone()], vec![1.0_f64, 0.0])?;
    /// let e1 = IdxTensor::from_dense(vec![i.clone()], vec![0.0_f64, 1.0])?;
    /// let w = IdxTensor::from_dense(vec![i], vec![3.0_f64, -4.0])?;
    /// let dots = IdxTensor::inner_products(&[&e0, &e1], &w)?;
    /// assert!((dots[0].real() - 3.0).abs() < 1e-12);
    /// assert!((dots[1].real() - (-4.0)).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    fn inner_products(
        basis: &[&Self],
        vector: &Self,
    ) -> std::result::Result<Vec<AnyScalar>, Self::Error> {
        let mut results = Vec::with_capacity(basis.len());
        for basis_vector in basis {
            results.push(basis_vector.inner_product(vector)?);
        }
        Ok(results)
    }

    /// Compute a linear combination `Σ_i coefficients[i] * vectors[i]`.
    ///
    /// The default implementation calls [`Self::scale`] on the first vector and
    /// [`Self::axpby`] for each remaining term; dense implementors such as
    /// [`IdxTensor`](crate::IdxTensor) override this with a single-allocation
    /// batched pass over contiguous host payloads.
    ///
    /// # Arguments
    ///
    /// * `vectors` - Non-empty slice of vectors with compatible index spaces.
    /// * `coefficients` - Scalar coefficients, one per vector in `vectors`.
    ///
    /// # Returns
    ///
    /// The combined vector `Σ_i coefficients[i] * vectors[i]`.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when `vectors` is empty, when `vectors.len() !=
    /// coefficients.len()` (an input length mismatch), when any operand has an
    /// index-space mismatch, or when the underlying [`Self::scale`],
    /// [`Self::axpby`], or backend computation reports a failure.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use tensor4all_core::{AnyScalar, DynIndex, IdxTensor, TensorVectorSpace};
    ///
    /// let i = DynIndex::new_dyn(2);
    /// let e0 = IdxTensor::from_dense(vec![i.clone()], vec![1.0_f64, 0.0])?;
    /// let e1 = IdxTensor::from_dense(vec![i], vec![0.0_f64, 1.0])?;
    /// let combined = IdxTensor::linear_combination(
    ///     &[&e0, &e1],
    ///     &[AnyScalar::new_real(3.0), AnyScalar::new_real(-4.0)],
    /// )?;
    /// assert_eq!(combined.to_vec::<f64>()?, vec![3.0, -4.0]);
    /// # Ok(())
    /// # }
    /// ```
    fn linear_combination(
        vectors: &[&Self],
        coefficients: &[AnyScalar],
    ) -> std::result::Result<Self, Self::Error> {
        if vectors.is_empty() {
            return Err(anyhow::anyhow!("linear_combination requires at least one vector").into());
        }
        if vectors.len() != coefficients.len() {
            return Err(anyhow::anyhow!(
                "linear_combination: vector count {} does not match coefficient count {}",
                vectors.len(),
                coefficients.len()
            )
            .into());
        }
        let mut acc = vectors[0].scale(coefficients[0].clone())?;
        for (vector, coefficient) in vectors[1..].iter().zip(&coefficients[1..]) {
            acc = acc.axpby(AnyScalar::new_real(1.0), vector, coefficient.clone())?;
        }
        Ok(acc)
    }

    /// Compute `self - Σ_i coefficients[i] * vectors[i]`.
    ///
    /// The default implementation subtracts each term sequentially via
    /// [`Self::axpby`]; dense implementors such as
    /// [`IdxTensor`](crate::IdxTensor) override this with a single-allocation
    /// batched pass over contiguous host payloads.
    ///
    /// # Arguments
    ///
    /// * `vectors` - Vectors to subtract from `self`.
    /// * `coefficients` - Scalar coefficients, one per vector in `vectors`.
    ///
    /// # Returns
    ///
    /// The updated vector `self - Σ_i coefficients[i] * vectors[i]`. Returns a
    /// clone of `self` when `vectors` is empty.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when `vectors.len() != coefficients.len()` (an
    /// input length mismatch), when any operand has an index-space mismatch
    /// with `self`, or when the underlying [`Self::axpby`] or backend
    /// computation reports a failure.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use tensor4all_core::{AnyScalar, DynIndex, IdxTensor, TensorVectorSpace};
    ///
    /// let i = DynIndex::new_dyn(2);
    /// let e0 = IdxTensor::from_dense(vec![i.clone()], vec![1.0_f64, 0.0])?;
    /// let w = IdxTensor::from_dense(vec![i], vec![3.0_f64, 4.0])?;
    /// let residual = w.subtract_linear_combination(&[&e0], &[AnyScalar::new_real(3.0)])?;
    /// assert_eq!(residual.to_vec::<f64>()?, vec![0.0, 4.0]);
    /// # Ok(())
    /// # }
    /// ```
    fn subtract_linear_combination(
        &self,
        vectors: &[&Self],
        coefficients: &[AnyScalar],
    ) -> std::result::Result<Self, Self::Error> {
        if vectors.len() != coefficients.len() {
            return Err(anyhow::anyhow!(
                "subtract_linear_combination: vector count {} does not match coefficient count {}",
                vectors.len(),
                coefficients.len()
            )
            .into());
        }
        let Some((first_vector, rest_vectors)) = vectors.split_first() else {
            return Ok(self.clone());
        };
        let mut acc = self.axpby(
            AnyScalar::new_real(1.0),
            first_vector,
            AnyScalar::new_real(0.0) - coefficients[0].clone(),
        )?;
        for (vector, coefficient) in rest_vectors.iter().zip(&coefficients[1..]) {
            acc = acc.axpby(
                AnyScalar::new_real(1.0),
                vector,
                AnyScalar::new_real(0.0) - coefficient.clone(),
            )?;
        }
        Ok(acc)
    }

    /// Orthogonalize `self` against `basis` using two-pass classical
    /// Gram-Schmidt (CGS2).
    ///
    /// Computes `h1 = ⟨basis, self⟩`, `w1 = self - Σ_i h1[i] * basis[i]`, then
    /// a second reorthogonalization pass `h2 = ⟨basis, w1⟩`,
    /// `w2 = w1 - Σ_i h2[i] * basis[i]`, returning `(w2, h1 + h2)`.
    ///
    /// For a well-conditioned orthonormal `basis` and a candidate vector `self`
    /// with a non-negligible orthogonal component, two-pass CGS achieves
    /// residual orthogonality to working precision. On a severely
    /// ill-conditioned basis or a candidate vector `self` that is nearly
    /// linearly dependent on `basis` (severe cancellation near breakdown),
    /// finite-precision roundoff can still degrade orthogonality even when
    /// `basis` itself is well conditioned.
    ///
    /// The default implementation delegates to [`Self::inner_products`] and
    /// [`Self::subtract_linear_combination`], accumulating the two passes with
    /// `AnyScalar` addition. Dense implementors such as
    /// [`IdxTensor`](crate::IdxTensor) override this to perform both passes
    /// in place in a single output buffer without intermediate tensor
    /// allocations, accumulating untracked projection sums in the operands'
    /// scalar dtype and owning execution runtime on both fast and fallback
    /// paths (widening a single-precision sum to `f64`/`Complex64` in the same
    /// runtime if finite pass projections overflow single precision), while
    /// keeping tracked scalars on their autodiff path.
    ///
    /// # Arguments
    ///
    /// * `basis` - Well-conditioned orthonormal basis vectors to project out of
    ///   `self`.
    ///
    /// # Returns
    ///
    /// `(residual, projections)` where `residual` is the result of the two
    /// projection passes and `projections` has length `basis.len()` with the
    /// accumulated projection coefficients across both passes.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when any basis vector has an index-space mismatch
    /// with `self` or when an underlying inner-product, linear-combination, or
    /// backend computation reports a failure.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorVectorSpace};
    ///
    /// let i = DynIndex::new_dyn(2);
    /// let e0 = IdxTensor::from_dense(vec![i.clone()], vec![1.0_f64, 0.0])?;
    /// let w = IdxTensor::from_dense(vec![i], vec![3.0_f64, 4.0])?;
    /// let (residual, projections) = w.orthogonalize_cgs2(&[&e0])?;
    /// assert!((projections[0].real() - 3.0).abs() < 1e-12);
    /// assert!((residual.to_vec::<f64>()?[0]).abs() < 1e-12);
    /// assert!((residual.to_vec::<f64>()?[1] - 4.0).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    fn orthogonalize_cgs2(
        &self,
        basis: &[&Self],
    ) -> std::result::Result<(Self, Vec<AnyScalar>), Self::Error> {
        if basis.is_empty() {
            return Ok((self.clone(), Vec::new()));
        }
        let mut projections = Self::inner_products(basis, self)?;
        let w1 = self.subtract_linear_combination(basis, &projections)?;
        let corrections = Self::inner_products(basis, &w1)?;
        let w2 = w1.subtract_linear_combination(basis, &corrections)?;
        for (h_i, correction) in projections.iter_mut().zip(corrections) {
            *h_i = h_i.clone() + correction;
        }
        Ok((w2, projections))
    }

    /// Attempt two-pass classical Gram-Schmidt (CGS2) orthogonalization against
    /// `basis` with projections accumulated in `Complex64`, returning
    /// `Ok(None)` when no batched dense fast path applies.
    ///
    /// Hermitian Krylov solvers and GMRES call this method to use an admitted dense
    /// fast path, with two-pass modified Gram-Schmidt (MGS2) as the generic fallback
    /// for all other vector types and non-admitted operands. Near a breakdown,
    /// where cancellation makes CGS2 less accurate than MGS2, an implementation
    /// has to run MGS2 itself or return `Ok(None)`. The default implementation
    /// always returns `Ok(None)`.
    ///
    /// An implementation may restrict the first pass to the last two vectors of
    /// `basis`, the only ones to which the next vector of a Hermitian Krylov
    /// space is not already orthogonal up to rounding, if it detects other
    /// operands and orthogonalizes them equally well.
    ///
    /// # Arguments
    ///
    /// * `basis` - Orthonormal basis vectors to project out of `self`.
    ///
    /// # Returns
    ///
    /// `Ok(Some((residual, projections)))` when a batched dense fast path ran,
    /// with `projections.len() == basis.len()` (one entry per basis vector in
    /// order, widened to `Complex64` before summing the passes);
    /// `Ok(None)` when the caller should run its generic MGS2 fallback (for
    /// example on unsupported layouts, nonfinite intermediates, or severe
    /// cancellation near breakdown). Callers validate `projections.len() ==
    /// basis.len()` and report a typed operation error if an override violates
    /// this invariant.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` if an admitted dense fast-path operation
    /// encounters a shape, storage, or backend publication failure.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorVectorSpace};
    ///
    /// let i = DynIndex::new_dyn(2);
    /// let e0 = IdxTensor::from_dense(vec![i.clone()], vec![1.0_f64, 0.0])?;
    /// let w = IdxTensor::from_dense(vec![i], vec![3.0_f64, 4.0])?;
    /// let (residual, projections) = w.try_orthogonalize_cgs2_complex(&[&e0])?.unwrap();
    /// assert!((projections[0].re - 3.0).abs() < 1e-12);
    /// assert!(projections[0].im.abs() < 1e-12);
    /// assert!((residual.to_vec::<f64>()?[1] - 4.0).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    fn try_orthogonalize_cgs2_complex(
        &self,
        _basis: &[&Self],
    ) -> std::result::Result<Option<(Self, Vec<num_complex::Complex64>)>, Self::Error> {
        Ok(None)
    }

    /// Returns whether entries are stored in single precision (`f32` or
    /// `Complex32`).
    ///
    /// [`scale`](Self::scale) converts its scalar to the storage precision,
    /// so a scalar component outside the `f32` range becomes zero or infinite
    /// before the multiplication. Callers that apply `f64` factors check them
    /// with [`AnyScalar::is_in_single_precision_range`] when this is `true`.
    /// A container reports `true` when any of its parts is single precision.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorVectorSpace};
    ///
    /// let i = DynIndex::new_dyn(2);
    /// let single = IdxTensor::from_dense(vec![i.clone()], vec![1.0_f32, 2.0]).unwrap();
    /// let double = IdxTensor::from_dense(vec![i], vec![1.0_f64, 2.0]).unwrap();
    /// assert!(single.is_single_precision());
    /// assert!(!double.is_single_precision());
    /// ```
    fn is_single_precision(&self) -> bool;

    /// Returns whether entries are stored as complex numbers (`Complex32` or
    /// `Complex64`).
    ///
    /// Code that builds new tensors to combine with existing ones, such as
    /// identity factors, uses this to choose a matching scalar type: scaling a
    /// real tensor by a complex one with [`scale`](Self::scale) makes it
    /// complex. A container reports `true` when any of its parts is complex.
    ///
    /// # Examples
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorVectorSpace};
    ///
    /// let i = DynIndex::new_dyn(2);
    /// let real = IdxTensor::from_dense(vec![i.clone()], vec![1.0_f64, 2.0]).unwrap();
    /// let complex =
    ///     IdxTensor::from_dense(vec![i], vec![Complex64::new(1.0, 0.0), Complex64::new(0.0, 1.0)])
    ///         .unwrap();
    /// assert!(!real.is_complex());
    /// assert!(complex.is_complex());
    /// ```
    fn is_complex(&self) -> bool;

    /// Compute the Frobenius norm of the tensor.
    ///
    /// The default takes the square root of [`Self::norm_squared`]. Override
    /// it with scaled accumulation when a representable norm must survive
    /// underflow or overflow of its square, as `IdxTensor` and `BlockTensor` do.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when the norm cannot be evaluated (a materialization
    /// or backend failure).
    ///
    /// # Examples
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorVectorSpace};
    ///
    /// let index = DynIndex::new_dyn(2);
    /// let tensor = IdxTensor::from_dense(vec![index], vec![3.0_f64, 4.0])?;
    /// assert!((TensorVectorSpace::norm(&tensor)? - 5.0).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    fn norm(&self) -> std::result::Result<f64, Self::Error> {
        Ok(self.norm_squared()?.sqrt())
    }

    /// Frobenius norm in a caller-owned execution context.
    ///
    /// Context-scoped counterpart of [`Self::norm`]: reductions run in the
    /// tensor's owning runtime and only the scalar result crosses the
    /// explicit readback boundary on CUDA. CPU contexts delegate to
    /// [`Self::norm`] unchanged.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` with an `UnsupportedStorage` failure when scoped
    /// norm evaluation is unsupported for this tensor type; other failures
    /// report a missing tensor context or a backend failure.
    fn norm_in(
        &self,
        _context: &tensor4all_tensorbackend::ExecutionContext,
    ) -> std::result::Result<f64, Self::Error> {
        Err(anyhow::anyhow!("context-scoped norm is not supported for this tensor type").into())
    }

    /// The largest and the smallest nonzero absolute value among the real and
    /// imaginary parts of all elements.
    ///
    /// Unlike [`maxabs`](Self::maxabs) and
    /// [`min_nonzero_abs`](Self::min_nonzero_abs), which take the modulus of a
    /// complex element, this reads each part separately, so a tiny part next to
    /// a large one is reported. That is what decides whether the products of a
    /// contraction stay normal and whether a power-of-two rescaling is exact.
    ///
    /// # Returns
    ///
    /// The largest part, and the smallest nonzero part (`None` for a zero
    /// tensor).
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` with an unsupported-operation failure for tensor
    /// types without element-wise access;
    /// [`IdxTensor`](crate::IdxTensor) reports a NaN element or unreadable
    /// storage.
    ///
    /// # Examples
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use num_complex::Complex64;
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorVectorSpace};
    ///
    /// let index = DynIndex::new_dyn(2);
    /// let data = vec![Complex64::new(-3.0, 0.25), Complex64::new(0.0, 0.0)];
    /// let tensor = IdxTensor::from_dense(vec![index], data)?;
    /// assert_eq!(tensor.component_range()?, (3.0, Some(0.25)));
    /// # Ok(())
    /// # }
    /// ```
    fn component_range(&self) -> std::result::Result<(f64, Option<f64>), Self::Error> {
        Err(anyhow::anyhow!("component_range is not supported by this tensor type").into())
    }

    /// [`component_range`](Self::component_range) in a caller-owned execution
    /// context: a CPU context reads the host entries, and a CUDA context
    /// downloads them explicitly first.
    ///
    /// # Arguments
    ///
    /// * `context` - The execution context that owns the tensor.
    ///
    /// # Returns
    ///
    /// The largest real or imaginary part in absolute value, and the smallest
    /// nonzero one (`None` for a zero tensor).
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` with an unsupported-operation failure for tensor
    /// types without element-wise access; other failures report a tensor
    /// outside the context, a NaN entry, or a failed download.
    ///
    /// # Examples
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use tensor4all_core::legacy::default_cpu_execution_context;
    /// use tensor4all_core::{DynIndex, ExecutionContext, IdxTensor, TensorVectorSpace};
    ///
    /// let context = ExecutionContext::Cpu(default_cpu_execution_context()?);
    /// let index = DynIndex::new_dyn(3);
    /// let tensor = IdxTensor::from_dense_in(&context, vec![index], vec![-3.0_f64, 0.0, 0.5])?;
    /// assert_eq!(tensor.component_range_in(&context)?, (3.0, Some(0.5)));
    /// # Ok(())
    /// # }
    /// ```
    fn component_range_in(
        &self,
        _context: &tensor4all_tensorbackend::ExecutionContext,
    ) -> std::result::Result<(f64, Option<f64>), Self::Error> {
        Err(
            anyhow::anyhow!("context-scoped component range is not supported for this tensor type")
                .into(),
        )
    }

    /// Compute the maximum absolute value of all tensor elements.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when the maximum cannot be evaluated (a
    /// materialization or backend failure).
    ///
    /// # Examples
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorVectorSpace};
    ///
    /// let index = DynIndex::new_dyn(2);
    /// let tensor = IdxTensor::from_dense(vec![index], vec![-3.0_f64, 2.0])?;
    /// assert!((TensorVectorSpace::maxabs(&tensor)? - 3.0).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    fn maxabs(&self) -> std::result::Result<f64, Self::Error>;

    /// Smallest modulus among the nonzero elements, or `None` when every
    /// element is zero. With [`maxabs`](Self::maxabs) it gives the dynamic
    /// range of the elements, which decides whether one power-of-two
    /// rescaling can keep every nonzero element a normal `f64`. Implementors
    /// return the exact modulus of a real element; for a complex element
    /// they may return a lower bound within a few ulps (`hypot` rounds), but
    /// never a value above the true modulus, so `floor(log2)` of the result
    /// never exceeds that of the true smallest modulus.
    ///
    /// The provided implementation reports an unsupported operation; dense
    /// implementors such as [`IdxTensor`](crate::IdxTensor) override it.
    ///
    /// # Errors
    ///
    /// - The provided implementation always returns an unsupported-operation
    ///   error (message `min_nonzero_abs is not supported by this tensor
    ///   type`), for types without element-wise access.
    /// - [`IdxTensor`](crate::IdxTensor) returns `IdxTensorError::NaNInput`
    ///   when an element is NaN, and `IdxTensorError::Storage` or a
    ///   materialization error when its storage cannot be read.
    /// - `BlockTensor` propagates the first error of its blocks.
    ///
    /// # Examples
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorVectorSpace};
    ///
    /// let index = DynIndex::new_dyn(3);
    /// let tensor = IdxTensor::from_dense(vec![index.clone()], vec![-3.0_f64, 0.0, 0.5])?;
    /// assert_eq!(TensorVectorSpace::min_nonzero_abs(&tensor)?, Some(0.5));
    /// let zero = IdxTensor::from_dense(vec![index], vec![0.0_f64; 3])?;
    /// assert_eq!(TensorVectorSpace::min_nonzero_abs(&zero)?, None);
    /// # Ok(())
    /// # }
    /// ```
    fn min_nonzero_abs(&self) -> std::result::Result<Option<f64>, Self::Error> {
        Err(anyhow::anyhow!("min_nonzero_abs is not supported by this tensor type").into())
    }

    /// Returns whether every stored real and imaginary component is finite,
    /// with neither NaN nor infinity.
    ///
    /// Use it to tell a non-finite value, such as an operator image that
    /// overflowed (including an `inf - inf = NaN` formed by the overflow),
    /// from a backend failure: a NaN entry gives `Ok(false)`, not an error.
    /// The default derives the answer from [`Self::maxabs`], which takes the
    /// modulus of a complex entry (so finite components whose modulus
    /// overflows count as non-finite) and may report a NaN entry as an error;
    /// `IdxTensor` and `BlockTensor` check each component instead.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when the entries cannot be inspected (a
    /// materialization or backend failure), or, for the default
    /// implementation, whatever [`Self::maxabs`] reports.
    ///
    /// # Examples
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use num_complex::Complex64;
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorVectorSpace};
    ///
    /// let index = DynIndex::new_dyn(2);
    /// let finite = IdxTensor::from_dense(vec![index.clone()], vec![f64::MAX, -1.0])?;
    /// assert!(finite.is_all_finite()?);
    /// let nan = IdxTensor::from_dense(vec![index.clone()], vec![f64::NAN, 1.0])?;
    /// assert!(!nan.is_all_finite()?);
    /// // Both components are finite although the modulus overflows.
    /// let big = 0.75 * f64::MAX;
    /// let complex = IdxTensor::from_dense(
    ///     vec![index],
    ///     vec![Complex64::new(big, big), Complex64::new(0.0, 0.0)],
    /// )?;
    /// assert!(complex.is_all_finite()?);
    /// # Ok(())
    /// # }
    /// ```
    fn is_all_finite(&self) -> std::result::Result<bool, Self::Error> {
        Ok(self.maxabs()?.is_finite())
    }

    /// Element-wise subtraction: `self - other`.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when the operand index spaces are incompatible
    /// (an index-space mismatch) or the underlying arithmetic or backend
    /// computation reports a failure; propagates failures from [`Self::axpby`].
    fn sub(&self, other: &Self) -> std::result::Result<Self, Self::Error> {
        self.axpby(AnyScalar::new_real(1.0), other, AnyScalar::new_real(-1.0))
    }

    /// Negate all elements: `-self`.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when scaling reports a failure (an invalid
    /// scalar coefficient or a backend computation failure); propagates
    /// failures from [`Self::scale`].
    fn neg(&self) -> std::result::Result<Self, Self::Error> {
        self.scale(AnyScalar::new_real(-1.0))
    }

    /// Approximate equality check (Julia `isapprox` semantics).
    ///
    /// # Errors
    /// Returns `Self::Error` when the operands have incompatible index spaces
    /// (an index-space mismatch) or when norm evaluation reports a failure;
    /// propagates failures from subtraction and norm evaluation.
    fn isapprox(
        &self,
        other: &Self,
        atol: f64,
        rtol: f64,
    ) -> std::result::Result<bool, Self::Error> {
        let diff = self.sub(other)?;
        let diff_norm = diff.norm()?;
        let self_norm = self.norm()?;
        let other_norm = other.norm()?;
        Ok(diff_norm <= atol.max(rtol * self_norm.max(other_norm)))
    }

    /// Validate structural consistency of this tensor-like vector.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when the tensor's index space or shape is
    /// structurally inconsistent (for example index-space or dimension
    /// mismatches, or an invalid internal state). The default implementation
    /// always returns `Ok(())`.
    fn validate(&self) -> std::result::Result<(), Self::Error> {
        Ok(())
    }
}

/// Contraction/einsum-style operations for tensor-like values.
///
/// Types that only need vector-space algebra should not implement or require
/// this trait. Tree tensor-network algorithms should use this trait when they
/// truly need index-based contraction.
pub trait TensorContractionLike: TensorIndex {
    /// Tensor conjugate operation.
    fn conj(&self) -> Self;

    /// Direct sum of two tensors along specified index pairs.
    ///
    /// Each pair `(a_index, b_index)` becomes one new index of dimension
    /// `dim(a_index) + dim(b_index)`; `self` occupies the first block and
    /// `other` the second. For more than two operands use
    /// [`direct_sum_many`](Self::direct_sum_many).
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when the summed index spaces are incompatible
    /// (an index-space mismatch) or the underlying construction reports a
    /// failure. Implementations whose scalar storage supports mixed operands
    /// promote them to their common type instead of refusing the sum;
    /// `IdxTensor`, and so every `TreeTN` over it, promotes `f32`, `f64`,
    /// `Complex32` and `Complex64` as the eager arithmetic does.
    fn direct_sum(
        &self,
        other: &Self,
        pairs: &[(<Self as TensorIndex>::Index, <Self as TensorIndex>::Index)],
    ) -> std::result::Result<DirectSumResult<Self>, Self::Error>;

    /// Direct sum of any number of tensors.
    ///
    /// Each entry of `groups` lists one index per operand, in operand order,
    /// and becomes one new index whose dimension is the sum of the group's
    /// dimensions. Operand `i` occupies its own diagonal block, after the
    /// blocks of operands `0..i`; all other entries are zero. The indices that
    /// belong to no group must be the same for every operand. The result
    /// lists those common indices in `operands[0]`'s order, followed by the
    /// new indices in `groups` order.
    ///
    /// The provided implementation folds [`direct_sum`](Self::direct_sum)
    /// from the left, `((t0 (+) t1) (+) t2) ...`, which copies the growing
    /// partial result at every step. Implementors with a dense layout should
    /// override it with a one-pass construction, as `IdxTensor` does.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when `operands` or `groups` is empty, when a
    /// group does not have one index per operand, when the index spaces are
    /// incompatible (an index-space mismatch), or when the underlying
    /// construction reports a failure. Types without a block construction
    /// return an unsupported-operation error.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor, IndexLike, TensorContractionLike};
    ///
    /// let (b0, b1, b2) = (DynIndex::new_dyn(1), DynIndex::new_dyn(1), DynIndex::new_dyn(2));
    /// let t0 = IdxTensor::from_dense(vec![b0.clone()], vec![1.0_f64]).unwrap();
    /// let t1 = IdxTensor::from_dense(vec![b1.clone()], vec![2.0_f64]).unwrap();
    /// let t2 = IdxTensor::from_dense(vec![b2.clone()], vec![3.0_f64, 4.0]).unwrap();
    ///
    /// let result = IdxTensor::direct_sum_many(&[&t0, &t1, &t2], &[vec![b0, b1, b2]]).unwrap();
    ///
    /// assert_eq!(result.new_indices[0].dim(), 4);
    /// assert_eq!(result.tensor.to_vec::<f64>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    /// ```
    fn direct_sum_many(
        operands: &[&Self],
        groups: &[Vec<<Self as TensorIndex>::Index>],
    ) -> std::result::Result<DirectSumResult<Self>, Self::Error> {
        let (first, rest) = operands
            .split_first()
            .ok_or_else(|| anyhow::anyhow!("direct_sum_many requires at least one operand"))?;
        if groups.is_empty() {
            return Err(
                anyhow::anyhow!("direct_sum_many requires at least one index group").into(),
            );
        }
        if let Some((g, group)) = groups
            .iter()
            .enumerate()
            .find(|(_, group)| group.len() != operands.len())
        {
            return Err(anyhow::anyhow!(
                "index group {g} has {} entries, expected one per operand ({})",
                group.len(),
                operands.len()
            )
            .into());
        }
        let Some((second, later)) = rest.split_first() else {
            // One operand: rename each grouped index to a fresh link and move
            // the new indices after the common ones.
            let old: Vec<<Self as TensorIndex>::Index> =
                groups.iter().map(|group| group[0].clone()).collect();
            let new_indices = old
                .iter()
                .map(|index| <<Self as TensorIndex>::Index as IndexLike>::new_link(index.dim()))
                .collect::<anyhow::Result<Vec<_>>>()?;
            let mut order: Vec<<Self as TensorIndex>::Index> = first
                .external_indices()
                .into_iter()
                .filter(|index| !old.contains(index))
                .collect();
            order.extend(new_indices.iter().cloned());
            let tensor = first
                .replace_indices(&old, &new_indices)?
                .permuteinds(&order)?;
            return Ok(DirectSumResult {
                tensor,
                new_indices,
            });
        };
        let pairs: Vec<_> = groups
            .iter()
            .map(|group| (group[0].clone(), group[1].clone()))
            .collect();
        let mut sum = first.direct_sum(second, &pairs)?;
        for (offset, operand) in later.iter().enumerate() {
            let pairs: Vec<_> = sum
                .new_indices
                .iter()
                .cloned()
                .zip(groups.iter().map(|group| group[offset + 2].clone()))
                .collect();
            sum = sum.tensor.direct_sum(operand, &pairs)?;
        }
        Ok(sum)
    }

    /// Outer product (tensor product) of two tensors.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when the two tensors share contractable indices
    /// (a shared-index mismatch) or the underlying construction reports a
    /// failure.
    fn outer_product(&self, other: &Self) -> std::result::Result<Self, Self::Error>;

    /// Permute tensor indices to match the specified order.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when `new_order` does not contain exactly the
    /// tensor's external indices (an index-set mismatch or a missing-index
    /// failure).
    fn permuteinds(
        &self,
        new_order: &[<Self as TensorIndex>::Index],
    ) -> std::result::Result<Self, Self::Error>;

    /// Fuse local tensor indices into one replacement index.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when `old_indices` is not a subset of the
    /// tensor's external indices (a missing-index failure) or the fused
    /// dimension product overflows (an overflow failure).
    fn fuse_indices(
        &self,
        old_indices: &[<Self as TensorIndex>::Index],
        new_index: <Self as TensorIndex>::Index,
        order: LinearizationOrder,
    ) -> std::result::Result<Self, Self::Error>;

    /// Contract a connected tensor network over its contractable indices.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when the network is disconnected (a
    /// disconnected-network failure), when indices are incompatible (an
    /// index-space mismatch), or when the underlying contraction reports a
    /// failure.
    fn contract(tensors: &[&Self]) -> std::result::Result<Self, Self::Error>;

    /// Contract tensors while preserving selected shared indices as batch axes.
    ///
    /// This seam was introduced for the batched SRC sketch. The paper basis is
    /// Algorithm 1's independent probe columns; the retained-index execution
    /// and fallback contract are tensor4all-specific `[AI-Supplied]` plumbing.
    ///
    /// A retained index is matched elementwise across operands instead of being
    /// summed. This is useful for evaluating several independent contractions
    /// in one backend call, such as a batch of SRC probe columns. Implementations
    /// that do not support retained batch axes may return an operation error.
    ///
    /// # Arguments
    /// * `tensors` - Connected tensor operands to contract.
    /// * `retained_indices` - Shared indices to preserve as output batch axes.
    ///
    /// # Returns
    /// The contracted tensor with each retained index present once in its output
    /// index list. An empty `retained_indices` list has the same meaning as
    /// [`Self::contract`].
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when the operands are disconnected, an operand
    /// index is missing or incompatible, or the retained-index operation is
    /// unsupported by the tensor type.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorContractionLike};
    ///
    /// let batch = DynIndex::new_dyn(2);
    /// let contracted = DynIndex::new_dyn(2);
    /// let left = IdxTensor::from_dense(
    ///     vec![batch.clone(), contracted.clone()],
    ///     vec![1.0_f64, 2.0, 3.0, 4.0],
    /// )
    /// .unwrap();
    /// let right = IdxTensor::from_dense(
    ///     vec![batch.clone(), contracted],
    ///     vec![2.0_f64, 3.0, 4.0, 5.0],
    /// )
    /// .unwrap();
    /// let result = IdxTensor::contract_retaining_indices(&[&left, &right], &[batch]).unwrap();
    /// assert_eq!(result.dims(), vec![2]);
    /// assert_eq!(result.to_vec::<f64>().unwrap(), vec![14.0, 26.0]);
    /// ```
    fn contract_retaining_indices(
        tensors: &[&Self],
        retained_indices: &[<Self as TensorIndex>::Index],
    ) -> std::result::Result<Self, Self::Error> {
        if retained_indices.is_empty() {
            return Self::contract(tensors);
        }
        Err(anyhow::anyhow!(
            "{} does not support retained contraction indices",
            std::any::type_name::<Self>()
        )
        .into())
    }

    /// Contract this tensor with one other tensor using default pairwise semantics.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when the pair is disconnected or has
    /// incompatible indices (an index-space mismatch); propagates failures
    /// from [`Self::contract`].
    fn contract_pair(&self, other: &Self) -> std::result::Result<Self, Self::Error> {
        Self::contract(&[self, other])
    }

    /// Validate structural consistency of this tensor.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when the tensor's index space or shape is
    /// structurally inconsistent (an index-space mismatch or an invalid
    /// internal state). The default implementation always returns `Ok(())`.
    fn validate(&self) -> std::result::Result<(), Self::Error> {
        Ok(())
    }
}

/// Factorization operations for tensor-like values.
pub trait TensorFactorizationLike: TensorIndex {
    /// Factorize this tensor into left and right factors.
    /// # Errors
    ///
    /// Returns `FactorizeError` when the factorization fails (a non-convergence,
    /// singular, or unsupported-storage failure).
    ///
    fn factorize(
        &self,
        left_inds: &[<Self as TensorIndex>::Index],
        options: &FactorizeOptions,
    ) -> std::result::Result<FactorizeResult<Self>, FactorizeError>;

    /// Factorize using a caller-owned RNG consumed directly by randomized algorithms.
    ///
    /// Deterministic algorithms leave `rng` untouched. The default refuses RSVD;
    /// concrete tensor implementations can override it without exposing storage.
    ///
    /// # Errors
    /// Returns [`FactorizeError`] for unsupported randomized factorization,
    /// invalid options, or an underlying factorization failure.
    ///
    /// # Examples
    /// ```
    /// use rand::SeedableRng;
    /// use rand_chacha::ChaCha8Rng;
    /// use tensor4all_core::{DynIndex, FactorizeOptions, IdxTensor, TensorContractionLike, TensorFactorizationLike};
    /// let i = DynIndex::new_dyn(2);
    /// let j = DynIndex::new_dyn(2);
    /// let a = IdxTensor::from_dense(vec![i.clone(), j], vec![3., 0., 0., 0.])?;
    /// let mut rng = ChaCha8Rng::seed_from_u64(11);
    /// let result = a.factorize_with_rng(&[i], &FactorizeOptions::rsvd(1), &mut rng)?;
    /// assert!(a.sub(&result.left.contract_pair(&result.right)?)?.maxabs()? < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn factorize_with_rng(
        &self,
        left_inds: &[<Self as TensorIndex>::Index],
        options: &FactorizeOptions,
        rng: &mut dyn rand::RngCore,
    ) -> std::result::Result<FactorizeResult<Self>, FactorizeError> {
        let _ = rng;
        if options.alg == FactorizeAlg::RSVD {
            return Err(FactorizeError::UnsupportedStorage(
                "this tensor type does not support randomized factorization",
            ));
        }
        self.factorize(left_inds, options)
    }

    /// Factorize this tensor in a caller-owned execution context.
    ///
    /// Context-scoped counterpart of [`Self::factorize`]: the input must
    /// belong to `context`, and factors, truncation, and results stay in
    /// `context` with only bounded decision payloads crossing the explicit
    /// readback boundary on device-resident inputs.
    ///
    /// # Errors
    ///
    /// Returns `FactorizeError` when scoped factorization is unsupported for
    /// this tensor type, when the tensor does not belong to `context`, or
    /// when the factorization fails.
    fn factorize_in(
        &self,
        _left_inds: &[<Self as TensorIndex>::Index],
        _options: &FactorizeOptions,
        _context: &tensor4all_tensorbackend::ExecutionContext,
    ) -> std::result::Result<FactorizeResult<Self>, FactorizeError> {
        Err(FactorizeError::UnsupportedStorage(
            "context-scoped factorization is not supported for this tensor type",
        ))
    }

    /// Factorize this tensor using policy-aware automatic SVD/eigen selection.
    ///
    /// Implementations may use Hermitian Gram eigendecomposition when the
    /// requested SVD policy is numerically suitable. The default delegates to
    /// [`Self::factorize`], preserving the existing behavior for tensor types
    /// without an automatic eigendecomposition path.
    ///
    /// # Arguments
    /// * `left_inds` - Indices to place on the left side of the split.
    /// * `options` - Ordinary SVD factorization options, including canonical
    ///   direction, truncation policy, and maximum bond dimension.
    ///
    /// # Returns
    /// The same factorization result as [`Self::factorize`], with singular
    /// values populated for SVD-compatible implementations.
    ///
    /// # Errors
    /// Returns [`FactorizeError::InvalidOptions`] when `options.alg` is not
    /// [`FactorizeAlg::SVD`], or another [`FactorizeError`] when factorization
    /// fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{
    ///     DynIndex, FactorizeOptions, IdxTensor, SvdTruncationPolicy,
    ///     TensorFactorizationLike,
    /// };
    ///
    /// let left = DynIndex::new_dyn(2);
    /// let right = DynIndex::new_dyn(2);
    /// let tensor = IdxTensor::from_dense(
    ///     vec![left.clone(), right],
    ///     vec![1.0_f64, 0.0, 0.0, 1.0e-3],
    /// )?;
    /// let options = FactorizeOptions::svd()
    ///     .with_svd_policy(SvdTruncationPolicy::new(1.0e-2));
    /// let result = tensor.factorize_auto(&[left], &options)?;
    /// assert_eq!(result.rank, 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn factorize_auto(
        &self,
        left_inds: &[<Self as TensorIndex>::Index],
        options: &FactorizeOptions,
    ) -> std::result::Result<FactorizeResult<Self>, FactorizeError> {
        if options.alg != FactorizeAlg::SVD {
            return Err(FactorizeError::InvalidOptions(
                "automatic factorization only supports SVD options",
            ));
        }
        self.factorize(left_inds, options)
    }

    /// Factorize this tensor without applying truncation controls.
    /// # Errors
    ///
    /// Returns `FactorizeError` when the factorization fails (a non-convergence,
    /// singular, or unsupported-storage failure).
    ///
    fn factorize_full_rank(
        &self,
        left_inds: &[<Self as TensorIndex>::Index],
        alg: FactorizeAlg,
        canonical: Canonical,
    ) -> std::result::Result<FactorizeResult<Self>, FactorizeError>;

    /// Full-rank factorization in a caller-owned execution context.
    ///
    /// Context-scoped counterpart of [`Self::factorize_full_rank`] with the
    /// same algorithm coverage as the scoped free functions: QR and SVD
    /// execute in `context`; other algorithms return a typed error.
    ///
    /// # Errors
    ///
    /// Returns `FactorizeError` when scoped factorization is unsupported for
    /// this tensor type, when the tensor does not belong to `context`, or
    /// when the factorization fails.
    fn factorize_full_rank_in(
        &self,
        _left_inds: &[<Self as TensorIndex>::Index],
        _alg: FactorizeAlg,
        _canonical: Canonical,
        _context: &tensor4all_tensorbackend::ExecutionContext,
    ) -> std::result::Result<FactorizeResult<Self>, FactorizeError> {
        Err(FactorizeError::UnsupportedStorage(
            "context-scoped full-rank factorization is not supported for this tensor type",
        ))
    }

    /// Factorize a probe prefix, optionally extending an existing QR prefix.
    ///
    /// The append semantics are based on Appendix C of
    /// Camaño--Epperly--Tropp and the author's `IncrementalQR.append`; the
    /// generic trait/default implementation is repository plumbing and is
    /// labelled `[AI-Supplied]` in the audit.
    ///
    /// `all_columns` contains the complete prefix requested by the caller;
    /// `appended_columns` contains only the newly added columns when
    /// `previous` is present. Native dense implementations may use the
    /// previous factors and append only the new block. The default is a
    /// correctness fallback that factorizes the complete prefix from scratch.
    ///
    /// # Arguments
    /// * `previous` - Factors for the preceding prefix, or `None` for the first
    ///   prefix.
    /// * `all_columns` - All probe-column tensors in the new prefix.
    /// * `appended_columns` - Only the columns appended since `previous`.
    /// * `left_inds` - Tensor indices that form the matrix rows.
    ///
    /// # Returns
    /// A full-rank left-canonical QR factorization of the requested prefix.
    ///
    /// # Errors
    /// Returns [`FactorizeError`] when the prefix cannot be stacked or QR
    /// factorized.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorFactorizationLike};
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let row = DynIndex::new_dyn(2);
    /// let first = IdxTensor::from_dense(
    ///     vec![row.clone()],
    ///     vec![1.0, 0.0],
    /// )?;
    /// let second = IdxTensor::from_dense(
    ///     vec![row.clone()],
    ///     vec![0.0, 1.0],
    /// )?;
    /// let result = <IdxTensor as TensorFactorizationLike>::factorize_probe_columns_incremental(
    ///     None,
    ///     &[&first, &second],
    ///     &[&first, &second],
    ///     &[row],
    /// )?;
    /// assert_eq!(result.rank, 2);
    /// assert_eq!(result.left.indices().len(), 2);
    /// # Ok(())
    /// # }
    /// ```
    fn factorize_probe_columns_incremental(
        _previous: Option<&FactorizeResult<Self>>,
        all_columns: &[&Self],
        _appended_columns: &[&Self],
        left_inds: &[<Self as TensorIndex>::Index],
    ) -> std::result::Result<FactorizeResult<Self>, FactorizeError>
    where
        Self: TensorVectorSpace + TensorConstructionLike,
    {
        let batch = <Self as TensorIndex>::Index::new_link(all_columns.len())
            .map_err(FactorizeError::ComputationError)?;
        let sketch = Self::stack_along_new_index(all_columns, batch, -1)
            .map_err(|error| FactorizeError::ComputationError(anyhow::Error::new(error)))?;
        sketch.factorize_full_rank(left_inds, FactorizeAlg::QR, Canonical::Left)
    }

    /// Batch-native variant of [`Self::factorize_probe_columns_incremental`]:
    /// `batch_tensor` carries a batch axis (`batch_index`) instead of being
    /// split into separate column tensors, letting an implementation avoid
    /// splitting an already-computed batch into columns and re-stacking them
    /// only to feed this call.
    ///
    /// The default implementation only supports the from-scratch case
    /// (`previous.is_none()`); it returns
    /// [`FactorizeError::UnsupportedStorage`] when asked to extend a
    /// previous factorization, exactly like this trait's
    /// [`Self::src_error_estimate`] default does for a capability a generic
    /// implementation cannot provide. `IdxTensor` overrides this with a true
    /// incremental implementation.
    ///
    /// Unlike [`Self::factorize_probe_columns_incremental`], whose default
    /// can always fall back to re-stacking `all_columns` and factorizing
    /// from scratch, this method's default has no such fallback once growth
    /// is needed: `tensor4all-treetn`'s adaptive SRC path
    /// (`factorize_probe_batches` in
    /// `crates/tensor4all-treetn/src/treetn/contraction/src_probe.rs`) calls
    /// this method with `previous.is_some()` on every growth step after the
    /// first, and always passes only the newly appended batch slice, never
    /// the cumulative range from the start. A backend that does not override
    /// this method therefore cannot use adaptive SRC at all once a second
    /// growth step is needed, even though the column-based path would have
    /// kept working (just less efficiently). This is a deliberate trade-off
    /// of the batch interface, not an oversight: a correct from-scratch
    /// re-derivation is not possible from an appended-only slice, so no
    /// generic default can close this gap.
    ///
    /// # Errors
    /// Returns [`FactorizeError`] when the batch cannot be factorized, or
    /// (default implementation only) when asked to extend a previous
    /// factorization.
    fn factorize_probe_batch_incremental(
        previous: Option<&FactorizeResult<Self>>,
        batch_tensor: &Self,
        batch_index: &<Self as TensorIndex>::Index,
        left_inds: &[<Self as TensorIndex>::Index],
    ) -> std::result::Result<FactorizeResult<Self>, FactorizeError>
    where
        Self: TensorVectorSpace + TensorConstructionLike,
    {
        if previous.is_some() {
            return Err(FactorizeError::UnsupportedStorage(
                "incremental probe-batch growth is not supported for this tensor type",
            ));
        }
        let _ = batch_index;
        batch_tensor.factorize_full_rank(left_inds, FactorizeAlg::QR, Canonical::Left)
    }

    /// Evaluate the SRC adaptive stopping estimator for a small QR factor.
    ///
    /// The tensor must represent a square upper-triangular `R` matrix in
    /// column-major order. Implementations that do not expose their small
    /// matrix storage return an unsupported-storage error.
    ///
    /// # Errors
    ///
    /// Returns [`FactorizeError`] when the tensor is not a supported QR factor,
    /// when its storage cannot be read as a dense matrix, or when the backend
    /// estimator rejects the matrix.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorFactorizationLike};
    ///
    /// let row = DynIndex::new_dyn(2);
    /// let column = DynIndex::new_dyn(2);
    /// let r = IdxTensor::from_dense(
    ///     vec![row, column],
    ///     vec![2.0_f64, 0.0, 1.0, 3.0],
    /// ).unwrap();
    /// let estimate = r.src_error_estimate().unwrap();
    /// assert!(estimate.error.is_finite());
    /// assert!(estimate.norm.is_finite());
    /// ```
    fn src_error_estimate(
        &self,
    ) -> std::result::Result<tensor4all_tensorbackend::SrcErrorEstimate, FactorizeError> {
        Err(FactorizeError::UnsupportedStorage(
            "SRC adaptive estimation is not supported for this tensor type",
        ))
    }

    /// Evaluate the Appendix-C adaptive SRC error estimate in a caller-owned
    /// execution context.
    ///
    /// Context-scoped counterpart of [`Self::src_error_estimate`]: all
    /// arithmetic executes in `context`, with only bounded decision scalars
    /// crossing the explicit readback boundary on device-resident inputs.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    /// use tensor4all_core::{DynIndex, ExecutionContext, IdxTensor, TensorFactorizationLike};
    /// use tensor4all_tensorbackend::CpuExecutionContext;
    /// use tensor4all_tensorbackend::CpuBackend;
    ///
    /// let context = ExecutionContext::Cpu(Arc::new(
    ///     CpuExecutionContext::from_backend(CpuBackend::new()),
    /// ));
    /// let cap = DynIndex::new_dyn(2);
    /// let batch = DynIndex::new_dyn(2);
    /// let r = IdxTensor::from_dense_in(
    ///     &context,
    ///     vec![cap, batch],
    ///     vec![2.0_f64, 0.0, 0.0, 3.0],
    /// )?;
    /// let estimate = r.src_error_estimate_in(&context)?;
    /// // error = sqrt(mean(1/||x_col||^2)) with x = R^{-T}: (4 + 9)/2 -> sqrt.
    /// let expected = ((4.0_f64 + 9.0) / 2.0).sqrt();
    /// assert!((estimate.error - expected).abs() < 1e-12, "got {}", estimate.error);
    /// assert!((estimate.norm - (13.0_f64 / 2.0).sqrt()).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `FactorizeError` when the estimate is unsupported for this
    /// tensor type, when the factor does not belong to `context`, or when the
    /// solve, reductions, or explicit decision readback fail.
    fn src_error_estimate_in(
        &self,
        _context: &tensor4all_tensorbackend::ExecutionContext,
    ) -> std::result::Result<tensor4all_tensorbackend::SrcErrorEstimate, FactorizeError> {
        Err(FactorizeError::UnsupportedStorage(
            "context-scoped SRC adaptive estimation is not supported for this tensor type",
        ))
    }

    /// [`Self::src_error_estimate_in`] for a sketch with `rows` rows whose
    /// factorization may have dropped dependent columns.
    ///
    /// With fewer rows than columns, the estimate includes a bound for the
    /// dropped remainders, which depends on `rows`. The default implementation
    /// ignores `rows` and so rejects such a factor.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    /// use tensor4all_core::{DynIndex, ExecutionContext, IdxTensor, TensorFactorizationLike};
    /// use tensor4all_tensorbackend::{CpuBackend, CpuExecutionContext};
    ///
    /// let context = ExecutionContext::Cpu(Arc::new(
    ///     CpuExecutionContext::from_backend(CpuBackend::new()),
    /// ));
    /// // Two probes of a range of dimension one.
    /// let indices = vec![DynIndex::new_dyn(1), DynIndex::new_dyn(2)];
    /// let right = IdxTensor::from_dense_in(&context, indices, vec![3.0_f64, 3.0])?;
    /// assert!(right.src_error_estimate_in(&context).is_err());
    /// let estimate = right.src_error_estimate_with_rows_in(4, &context)?;
    /// assert!(estimate.error < 1e-12);
    /// assert!((estimate.norm - 3.0).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::src_error_estimate_in`]; an implementation
    /// that uses `rows` accepts more columns than rows, but not a zero factor.
    fn src_error_estimate_with_rows_in(
        &self,
        _rows: usize,
        context: &tensor4all_tensorbackend::ExecutionContext,
    ) -> std::result::Result<tensor4all_tensorbackend::SrcErrorEstimate, FactorizeError> {
        self.src_error_estimate_in(context)
    }

    /// Batch-native incremental probe factorization in a caller-owned context.
    ///
    /// Context-scoped counterpart of
    /// [`Self::factorize_probe_batch_incremental`]: sketch columns, QR factors,
    /// and results all stay in `context` with no host round-trip.
    ///
    /// # Errors
    ///
    /// Returns `FactorizeError` when the factorization is unsupported for this
    /// tensor type, when an input does not belong to `context`, or when the
    /// resident factorization fails.
    fn factorize_probe_batch_incremental_in(
        _previous: Option<&FactorizeResult<Self>>,
        _batch_tensor: &Self,
        _batch_index: &<Self as TensorIndex>::Index,
        _left_inds: &[<Self as TensorIndex>::Index],
        _context: &tensor4all_tensorbackend::ExecutionContext,
    ) -> std::result::Result<FactorizeResult<Self>, FactorizeError>
    where
        Self: TensorVectorSpace + TensorConstructionLike,
    {
        Err(FactorizeError::UnsupportedStorage(
            "context-scoped incremental probe factorization is not supported for this tensor type",
        ))
    }

    /// Owned-state variant of [`Self::factorize_probe_batch_incremental`] for
    /// adaptive SRC loops.
    ///
    /// Consumes the previous step's [`ProbeBatchGrowth`] instead of borrowing
    /// a [`FactorizeResult`], so an implementation can extend its private
    /// update state in place rather than copying it, and may defer
    /// materializing the left (`Q`) factor until
    /// [`Self::finish_probe_batch`]. The represented factorization is the
    /// same as the borrowed method's.
    ///
    /// The default implementation materializes `previous` with
    /// [`Self::finish_probe_batch`] and delegates to
    /// [`Self::factorize_probe_batch_incremental`].
    ///
    /// # Arguments
    /// * `previous` - Growth state of the preceding prefix, or `None` for the
    ///   first batch.
    /// * `batch_tensor` - Only the probe columns appended since `previous`,
    ///   stacked along `batch_index`.
    /// * `batch_index` - Batch axis of `batch_tensor`.
    /// * `left_inds` - Tensor indices that form the matrix rows.
    ///
    /// # Returns
    /// The grown factorization; read [`ProbeBatchGrowth::right`] and
    /// [`ProbeBatchGrowth::rank`] between steps and call
    /// [`Self::finish_probe_batch`] for the left factor.
    ///
    /// # Errors
    /// Returns [`FactorizeError`] when the batch cannot be factorized or the
    /// previous state cannot be extended.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{
    ///     DynIndex, IdxTensor, TensorContractionLike, TensorFactorizationLike,
    /// };
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let row = DynIndex::new_dyn(3);
    /// let first_batch = DynIndex::new_dyn(1);
    /// let first = IdxTensor::from_dense(
    ///     vec![row.clone(), first_batch.clone()],
    ///     vec![1.0_f64, 0.0, 0.0],
    /// )?;
    /// let growth = IdxTensor::grow_probe_batch(None, &first, &first_batch, &[row.clone()])?;
    /// assert_eq!(growth.rank, 1);
    ///
    /// let second_batch = DynIndex::new_dyn(1);
    /// let second = IdxTensor::from_dense(
    ///     vec![row.clone(), second_batch.clone()],
    ///     vec![0.0_f64, 2.0, 0.0],
    /// )?;
    /// let growth =
    ///     IdxTensor::grow_probe_batch(Some(growth), &second, &second_batch, &[row.clone()])?;
    /// assert_eq!(growth.rank, 2);
    ///
    /// let result = IdxTensor::finish_probe_batch(growth, &[row.clone()])?;
    /// // Q R reproduces the two appended columns.
    /// let product = result.left.contract_pair(&result.right)?;
    /// let values = product.to_vec::<f64>()?;
    /// let expected = [1.0, 0.0, 0.0, 0.0, 2.0, 0.0];
    /// assert!(values.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-12));
    /// # Ok(())
    /// # }
    /// ```
    fn grow_probe_batch(
        previous: Option<ProbeBatchGrowth<Self>>,
        batch_tensor: &Self,
        batch_index: &<Self as TensorIndex>::Index,
        left_inds: &[<Self as TensorIndex>::Index],
    ) -> std::result::Result<ProbeBatchGrowth<Self>, FactorizeError>
    where
        Self: TensorVectorSpace + TensorConstructionLike,
    {
        let previous = previous
            .map(|growth| Self::finish_probe_batch(growth, left_inds))
            .transpose()?;
        Self::factorize_probe_batch_incremental(
            previous.as_ref(),
            batch_tensor,
            batch_index,
            left_inds,
        )
        .map(ProbeBatchGrowth::from_factorization)
    }

    /// Error estimate of the current step of a [`ProbeBatchGrowth`].
    ///
    /// The estimate is the one of [`Self::src_error_estimate`] for
    /// [`ProbeBatchGrowth::right`]. An implementation may keep what it computed in
    /// `growth`, so that the estimate of the next step costs less. The default
    /// implementation keeps nothing. [`ProbeBatchGrowth::right`] must be the one
    /// that the growth step returned.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::src_error_estimate`]. `IdxTensor` also accepts a
    /// rank below the number of probe columns and then includes a bound for the
    /// dropped columns; a zero sketch is an error.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorFactorizationLike};
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let row = DynIndex::new_dyn(2);
    /// let batch = DynIndex::new_dyn(1);
    /// let column = IdxTensor::from_dense(vec![row.clone(), batch.clone()], vec![0.0_f64, 2.0])?;
    /// let mut growth = IdxTensor::grow_probe_batch(None, &column, &batch, &[row])?;
    /// let estimate = IdxTensor::probe_batch_error_estimate(&mut growth)?;
    /// assert!((estimate.error - 2.0).abs() < 1e-12);
    /// assert!((estimate.norm - 2.0).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    fn probe_batch_error_estimate(
        growth: &mut ProbeBatchGrowth<Self>,
    ) -> std::result::Result<tensor4all_tensorbackend::SrcErrorEstimate, FactorizeError> {
        growth.right.src_error_estimate()
    }

    /// Turn a [`ProbeBatchGrowth`] into a complete [`FactorizeResult`],
    /// materializing the left (`Q`) factor if it was deferred.
    ///
    /// # Arguments
    /// * `growth` - Growth state returned by [`Self::grow_probe_batch`] (or
    ///   wrapped with [`ProbeBatchGrowth::from_factorization`]).
    /// * `left_inds` - The same row indices passed to the growth steps; the
    ///   left factor is indexed by `left_inds` followed by
    ///   `growth.bond_index`.
    ///
    /// # Errors
    /// Returns [`FactorizeError`] when the left factor cannot be materialized.
    /// The default implementation only supports growth values whose left
    /// factor is already materialized.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorFactorizationLike};
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let row = DynIndex::new_dyn(2);
    /// let batch = DynIndex::new_dyn(1);
    /// let column = IdxTensor::from_dense(vec![row.clone(), batch.clone()], vec![0.0_f64, 2.0])?;
    /// let growth = IdxTensor::grow_probe_batch(None, &column, &batch, &[row.clone()])?;
    /// let result = IdxTensor::finish_probe_batch(growth, &[row.clone()])?;
    /// assert_eq!(result.rank, 1);
    /// assert_eq!(result.left.indices()[0], row);
    /// let q = result.left.to_vec::<f64>()?;
    /// assert!(q[0].abs() < 1e-12 && (q[1].abs() - 1.0).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    fn finish_probe_batch(
        growth: ProbeBatchGrowth<Self>,
        left_inds: &[<Self as TensorIndex>::Index],
    ) -> std::result::Result<FactorizeResult<Self>, FactorizeError> {
        let _ = left_inds;
        growth.into_materialized()
    }
}

/// Constructors, scalar conversion, and selection helpers for index-labelled tensors.
pub trait TensorConstructionLike: TensorContractionLike {
    /// Create a diagonal (Kronecker delta) tensor for a single index pair.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when the input and output indices have unequal
    /// dimensions (a shape mismatch) or the underlying construction
    /// reports a failure.
    fn diagonal(
        input_index: &<Self as TensorIndex>::Index,
        output_index: &<Self as TensorIndex>::Index,
    ) -> std::result::Result<Self, Self::Error>;

    /// Create a delta (identity) tensor as outer product of diagonals.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when the input and output index lists differ in
    /// length (a length mismatch) or when a constituent diagonal or outer
    /// product reports a failure; propagates failures from [`Self::diagonal`],
    /// [`Self::scalar_one`], and [`TensorContractionLike::outer_product`].
    fn delta(
        input_indices: &[<Self as TensorIndex>::Index],
        output_indices: &[<Self as TensorIndex>::Index],
    ) -> std::result::Result<Self, Self::Error> {
        if input_indices.len() != output_indices.len() {
            return Err(anyhow::anyhow!(
                "Number of input indices ({}) must match output indices ({})",
                input_indices.len(),
                output_indices.len()
            )
            .into());
        }

        if input_indices.is_empty() {
            return Self::scalar_one();
        }

        let mut result = Self::diagonal(&input_indices[0], &output_indices[0])?;
        for (inp, out) in input_indices[1..].iter().zip(output_indices[1..].iter()) {
            let diag = Self::diagonal(inp, out)?;
            result = result.outer_product(&diag)?;
        }
        Ok(result)
    }

    /// Create a scalar tensor with value 1.0.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when the scalar type does not support the
    /// required construction (an invalid scalar dtype or a backend
    /// construction failure).
    fn scalar_one() -> std::result::Result<Self, Self::Error>;

    /// Extract a rank-zero tensor's value as an `AnyScalar`.
    ///
    /// The default pairs `scalar_one()` with this tensor. Implementations with
    /// runtime-owned storage should override it to extract the value in its
    /// existing runtime, preserving automatic differentiation metadata.
    ///
    /// # Returns
    /// The rank-zero value, retaining tracked state where the implementation
    /// supports it.
    ///
    /// # Errors
    /// Returns `Self::Error` when external indices remain or scalar
    /// construction, contraction, or value extraction fails.
    /// `IdxTensor` reports `IdxTensorError::ShapeMismatch` for a nonzero rank
    /// and preserves storage or backend failures during scalar extraction.
    ///
    /// # Examples
    /// ```
    /// use tensor4all_core::{IdxTensor, TensorConstructionLike};
    /// # fn main() -> anyhow::Result<()> {
    /// let tensor = IdxTensor::from_dense(vec![], vec![3.0_f64])?;
    /// assert_eq!(tensor.to_scalar()?.real(), 3.0);
    /// # Ok(())
    /// # }
    /// ```
    fn to_scalar(&self) -> std::result::Result<AnyScalar, Self::Error>
    where
        Self: TensorVectorSpace,
    {
        if self.num_external_indices() != 0 {
            return Err(anyhow::anyhow!(
                "to_scalar requires a rank-zero tensor; contract the remaining external indices first"
            ).into());
        }
        Self::scalar_one()?.inner_product(self)
    }

    /// Create a tensor filled with 1.0 for the given indices.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when an index dimension product overflows (an
    /// overflow failure) or the underlying construction reports a failure.
    fn ones(indices: &[<Self as TensorIndex>::Index]) -> std::result::Result<Self, Self::Error>;

    /// Create an all-ones tensor in a caller-owned execution context.
    ///
    /// Context-scoped counterpart of [`Self::ones`]: the result belongs to
    /// `context`, with an explicit host-to-device transfer for CUDA contexts.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    /// use tensor4all_core::{DynIndex, ExecutionContext, TensorConstructionLike};
    /// use tensor4all_core::IdxTensor;
    /// use tensor4all_tensorbackend::CpuExecutionContext;
    /// use tensor4all_tensorbackend::CpuBackend;
    ///
    /// let context = ExecutionContext::Cpu(Arc::new(
    ///     CpuExecutionContext::from_backend(CpuBackend::new()),
    /// ));
    /// let tensor = <IdxTensor as TensorConstructionLike>::ones_in(
    ///     &context,
    ///     &[DynIndex::new_dyn(2)],
    /// )?;
    /// assert_eq!(tensor.to_vec::<f64>()?, vec![1.0, 1.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` with an `UnsupportedStorage` failure when
    /// construction is unsupported for this tensor type; other failures
    /// report an invalid payload or a backend transfer failure.
    fn ones_in(
        _context: &tensor4all_tensorbackend::ExecutionContext,
        _indices: &[<Self as TensorIndex>::Index],
    ) -> std::result::Result<Self, Self::Error> {
        Err(anyhow::anyhow!(
            "context-scoped ones construction is not supported for this tensor type"
        )
        .into())
    }

    /// Validate that this tensor belongs to the supplied execution context.
    ///
    /// Generic SRC entries call this on every input tensor before RNG
    /// advancement or contraction, so mixed host/CUDA inputs and foreign CUDA
    /// contexts fail at the boundary with typed errors.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` with an `UnsupportedStorage` failure when
    /// validation is unsupported for this tensor type, or a backend failure
    /// when tensor placement does not belong to `context`.
    fn validate_context(
        &self,
        _context: &tensor4all_tensorbackend::ExecutionContext,
    ) -> std::result::Result<(), Self::Error> {
        Err(anyhow::anyhow!("context validation is not supported for this tensor type").into())
    }

    /// Re-publish this tensor in a caller-owned execution context.
    ///
    /// Context-scoped algorithms that take a whole tensor network adopt every
    /// input tensor this way; the context-scoped truncation entry does, so a
    /// network loaded from disk or materialised by TCI works without a
    /// caller-side rebuild.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` with an `UnsupportedStorage` failure when adoption
    /// is unsupported for this tensor type, and a backend failure when the
    /// stored payload cannot be re-published or the tensor already belongs to a
    /// *different* execution context than `context`.
    fn adopt_into(
        &self,
        _context: &tensor4all_tensorbackend::ExecutionContext,
    ) -> std::result::Result<Self, Self::Error> {
        Err(anyhow::anyhow!("context adoption is not supported for this tensor type").into())
    }

    /// Construct a tensor from a column-major dense payload.
    ///
    /// Implementations with a native dense storage path should override this
    /// method. The default preserves compatibility for tensor types that only
    /// expose one-hot construction, at the cost of constructing a sparse sum
    /// of one-hot tensors.
    ///
    /// # Arguments
    /// * `indices` - External indices in the intended column-major axis order.
    /// * `data` - Dense values in column-major order; its length must equal the
    ///   product of the index dimensions.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when the input payload length does not match the
    /// product of the index dimensions, that index-dimension product would
    /// overflow `usize`, or an underlying tensor construction operation fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{AnyScalar, DynIndex, IdxTensor, TensorConstructionLike};
    ///
    /// let index = DynIndex::new_dyn(2);
    /// let tensor = <IdxTensor as TensorConstructionLike>::from_dense_any(
    ///     vec![index],
    ///     vec![AnyScalar::new_real(2.0), AnyScalar::new_real(3.0)],
    /// )
    /// .unwrap();
    /// assert_eq!(tensor.to_vec::<f64>().unwrap(), vec![2.0, 3.0]);
    /// ```
    fn from_dense_any(
        indices: Vec<<Self as TensorIndex>::Index>,
        data: Vec<AnyScalar>,
    ) -> std::result::Result<Self, Self::Error>
    where
        Self: TensorVectorSpace,
    {
        let expected_len = indices.iter().try_fold(1usize, |size, index| {
            size.checked_mul(index.dim())
                .ok_or_else(|| anyhow::anyhow!("dense tensor shape product overflows usize"))
        })?;
        if data.len() != expected_len {
            return Err(anyhow::anyhow!(
                "dense tensor payload has length {}, expected {}",
                data.len(),
                expected_len
            )
            .into());
        }

        let mut result = Self::ones(&indices)?.scale(AnyScalar::new_real(0.0))?;
        let one = AnyScalar::new_real(1.0);
        for (linear, value) in data.into_iter().enumerate() {
            if value.is_zero() {
                continue;
            }
            let mut remainder = linear;
            let mut index_vals = Vec::with_capacity(indices.len());
            for index in &indices {
                let dim = index.dim();
                let position = remainder % dim;
                remainder /= dim;
                index_vals.push((index.clone(), position));
            }
            let basis = Self::onehot(&index_vals)?;
            let term = basis.scale(value)?;
            result = result.axpby(one.clone(), &term, one.clone())?;
        }
        Ok(result)
    }

    /// Construct a tensor directly from a typed column-major dense payload.
    ///
    /// Implementations with native typed storage should override this method to
    /// avoid converting every element through [`AnyScalar`].
    ///
    /// # Arguments
    ///
    /// * `indices` - External indices in the intended column-major axis order.
    /// * `data` - Typed dense values in column-major order; its length must equal
    ///   the product of the index dimensions.
    ///
    /// # Returns
    ///
    /// A tensor whose dtype is selected from `T` by the implementation.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when the index-dimension product overflows, the
    /// data length does not match that product, the scalar dtype is unsupported,
    /// or [`Self::from_dense_any`] otherwise rejects construction.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorConstructionLike};
    ///
    /// let index = DynIndex::new_dyn(2);
    /// let tensor = <IdxTensor as TensorConstructionLike>::from_dense(
    ///     vec![index],
    ///     vec![2.0_f64, 3.0],
    /// )
    /// .unwrap();
    /// assert_eq!(tensor.to_vec::<f64>().unwrap(), vec![2.0, 3.0]);
    /// ```
    fn from_dense<T>(
        indices: Vec<<Self as TensorIndex>::Index>,
        data: Vec<T>,
    ) -> std::result::Result<Self, Self::Error>
    where
        Self: TensorVectorSpace,
        T: TensorElement + Into<AnyScalar>,
    {
        Self::from_dense_any(indices, data.into_iter().map(Into::into).collect())
    }

    /// Construct a tensor from a column-major dense payload in a caller-owned
    /// execution context.
    ///
    /// Context-scoped counterpart of [`Self::from_dense`]: host-originated
    /// data takes one explicit construction transfer for CUDA contexts, and
    /// the result belongs to `context`.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    /// use tensor4all_core::{DynIndex, ExecutionContext, TensorConstructionLike};
    /// use tensor4all_core::IdxTensor;
    /// use tensor4all_tensorbackend::CpuExecutionContext;
    /// use tensor4all_tensorbackend::CpuBackend;
    ///
    /// let context = ExecutionContext::Cpu(Arc::new(
    ///     CpuExecutionContext::from_backend(CpuBackend::new()),
    /// ));
    /// let tensor = <IdxTensor as TensorConstructionLike>::from_dense_in(
    ///     &context,
    ///     vec![DynIndex::new_dyn(2)],
    ///     vec![2.0_f64, 3.0],
    /// )?;
    /// assert_eq!(tensor.to_vec::<f64>()?, vec![2.0, 3.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` with an `UnsupportedStorage` failure when
    /// construction is unsupported for this tensor type; other failures
    /// report an invalid payload or a backend transfer failure.
    fn from_dense_in<T>(
        _context: &tensor4all_tensorbackend::ExecutionContext,
        _indices: Vec<<Self as TensorIndex>::Index>,
        _data: Vec<T>,
    ) -> std::result::Result<Self, Self::Error>
    where
        Self: TensorVectorSpace,
        T: TensorElement + Into<AnyScalar>,
    {
        Err(anyhow::anyhow!(
            "context-scoped dense construction is not supported for this tensor type"
        )
        .into())
    }

    /// Stack tensors along a newly created batch index.
    ///
    /// Implementations with a native batch stack should override this method.
    /// The default constructs the batch by outer products with one-hot batch
    /// vectors, which is correct but intended only as a compatibility path.
    ///
    /// # Arguments
    /// * `tensors` - Non-empty tensors with identical external index order.
    /// * `new_index` - Fresh index whose dimension equals `tensors.len()`.
    /// * `axis` - Insertion axis; negative axes count from the end, so `-1`
    ///   appends the batch axis.
    ///
    /// # Errors
    /// Returns `Self::Error` when tensors are empty, their index orders differ,
    /// the batch dimension is wrong, the axis is invalid, or construction
    /// fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorConstructionLike};
    ///
    /// let index = DynIndex::new_dyn(2);
    /// let batch = DynIndex::new_dyn(2);
    /// let first = IdxTensor::from_dense(vec![index.clone()], vec![1.0, 2.0]).unwrap();
    /// let second = IdxTensor::from_dense(vec![index.clone()], vec![3.0, 4.0]).unwrap();
    /// let stacked = <IdxTensor as TensorConstructionLike>::stack_along_new_index(
    ///     &[&first, &second],
    ///     batch.clone(),
    ///     -1,
    /// )
    /// .unwrap();
    /// assert_eq!(stacked.indices(), &[index, batch]);
    /// assert_eq!(stacked.to_vec::<f64>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    /// ```
    fn stack_along_new_index(
        tensors: &[&Self],
        new_index: <Self as TensorIndex>::Index,
        axis: isize,
    ) -> std::result::Result<Self, Self::Error>
    where
        Self: TensorVectorSpace,
    {
        let first = tensors
            .first()
            .ok_or_else(|| anyhow::anyhow!("stack_along_new_index requires at least one tensor"))?;
        if new_index.dim() != tensors.len() {
            return Err(anyhow::anyhow!(
                "stack_along_new_index batch dimension {} does not match tensor count {}",
                new_index.dim(),
                tensors.len()
            )
            .into());
        }
        let base_indices = first.external_indices();
        for tensor in tensors.iter().skip(1) {
            if tensor.external_indices() != base_indices {
                return Err(anyhow::anyhow!(
                    "stack_along_new_index tensors must have identical index order"
                )
                .into());
            }
        }

        let result_rank = base_indices.len() + 1;
        let insertion_axis = if axis < 0 {
            result_rank as isize + axis
        } else {
            axis
        };
        if !(0..=base_indices.len() as isize).contains(&insertion_axis) {
            return Err(anyhow::anyhow!(
                "stack_along_new_index axis {} is invalid for rank {}",
                axis,
                base_indices.len()
            )
            .into());
        }

        let batch_one = AnyScalar::new_real(1.0);
        let mut result: Option<Self> = None;
        for (position, tensor) in tensors.iter().enumerate() {
            let batch = Self::onehot(&[(new_index.clone(), position)])?;
            let term = tensor.outer_product(&batch)?;
            result = Some(match result {
                Some(current) => current.axpby(batch_one.clone(), &term, batch_one.clone())?,
                None => term,
            });
        }
        let mut desired = base_indices;
        desired.insert(insertion_axis as usize, new_index);
        let result = result
            .ok_or_else(|| anyhow::anyhow!("stack_along_new_index requires at least one tensor"))?;
        if result.external_indices() == desired {
            Ok(result)
        } else {
            result.permuteinds(&desired)
        }
    }

    /// Concatenate tensors whose selected axes are replaced by one new index.
    ///
    /// The tensors must have the same index order away from the selected axis.
    /// Each tensor may use a distinct source index at that axis; the source
    /// axes are copied in tensor order into `new_index`. This is the batched
    /// counterpart to appending column blocks without recomputing the old
    /// columns.
    ///
    /// # Arguments
    /// * `tensors` - Non-empty tensors with matching non-concatenated axes.
    /// * `source_indices` - One axis to concatenate for each tensor.
    /// * `new_index` - Fresh output axis whose dimension is the sum of source
    ///   dimensions.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when the input list is empty; the tensor and
    /// source-index counts do not match; a source index is missing; source axes
    /// occupy incompatible positions; non-concatenated indices are
    /// incompatible; the source-dimension sum overflows; or the new index
    /// dimension does not match that sum.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorConstructionLike};
    ///
    /// let row = DynIndex::new_dyn(2);
    /// let first_batch = DynIndex::new_link(1).unwrap();
    /// let second_batch = DynIndex::new_link(2).unwrap();
    /// let combined = DynIndex::new_link(3).unwrap();
    /// let first = IdxTensor::from_dense(
    ///     vec![row.clone(), first_batch.clone()],
    ///     vec![1.0_f64, 2.0],
    /// ).unwrap();
    /// let second = IdxTensor::from_dense(
    ///     vec![row.clone(), second_batch.clone()],
    ///     vec![3.0, 4.0, 5.0, 6.0],
    /// ).unwrap();
    /// let result = <IdxTensor as TensorConstructionLike>::concatenate_along_new_index(
    ///     &[&first, &second],
    ///     &[first_batch, second_batch],
    ///     combined.clone(),
    /// ).unwrap();
    /// assert_eq!(result.indices(), &[row, combined]);
    /// assert_eq!(result.to_vec::<f64>().unwrap(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    /// ```
    fn concatenate_along_new_index(
        tensors: &[&Self],
        source_indices: &[<Self as TensorIndex>::Index],
        new_index: <Self as TensorIndex>::Index,
    ) -> std::result::Result<Self, Self::Error>
    where
        Self: TensorVectorSpace,
    {
        let first = tensors
            .first()
            .ok_or_else(|| anyhow::anyhow!("concatenate requires at least one tensor"))?;
        if tensors.len() != source_indices.len() {
            return Err(anyhow::anyhow!(
                "concatenate tensor count {} does not match source-index count {}",
                tensors.len(),
                source_indices.len()
            )
            .into());
        }
        let first_axis = first
            .external_indices()
            .iter()
            .position(|index| index == &source_indices[0])
            .ok_or_else(|| anyhow::anyhow!("concatenate source index is not present"))?;
        let mut total_dim = 0usize;
        for (tensor, source) in tensors.iter().zip(source_indices) {
            let axis = tensor
                .external_indices()
                .iter()
                .position(|index| index == source)
                .ok_or_else(|| anyhow::anyhow!("concatenate source index is not present"))?;
            if axis != first_axis {
                return Err(
                    anyhow::anyhow!("concatenate source axes must have the same position").into(),
                );
            }
            let indices = tensor.external_indices();
            let first_indices = first.external_indices();
            if indices.len() != first_indices.len()
                || indices.iter().zip(first_indices).enumerate().any(
                    |(position, (actual, expected))| position != first_axis && *actual != expected,
                )
            {
                return Err(anyhow::anyhow!(
                    "concatenate tensors must match away from the source axis"
                )
                .into());
            }
            total_dim = total_dim
                .checked_add(source.dim())
                .ok_or_else(|| anyhow::anyhow!("concatenate dimension overflow"))?;
        }
        if new_index.dim() != total_dim {
            return Err(anyhow::anyhow!(
                "concatenate output dimension {} does not match source dimension sum {}",
                new_index.dim(),
                total_dim
            )
            .into());
        }

        let mut slices = Vec::with_capacity(total_dim);
        for (tensor, source) in tensors.iter().zip(source_indices) {
            for position in 0..source.dim() {
                slices.push(tensor.select_indices(std::slice::from_ref(source), &[position])?);
            }
        }
        let slice_refs = slices.iter().collect::<Vec<_>>();
        Self::stack_along_new_index(&slice_refs, new_index, first_axis as isize)
    }

    /// Select fixed coordinates for a subset of this tensor's external indices.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when `selected_indices` and `positions` differ in
    /// length (a length mismatch), when an index is selected more than once
    /// (a duplicate-index failure), when a coordinate is out of range (an
    /// out of bounds failure), or when the underlying one-hot construction or
    /// contraction reports a failure; propagates failures from
    /// [`Self::onehot`] and [`TensorContractionLike::contract`].
    fn select_indices(
        &self,
        selected_indices: &[<Self as TensorIndex>::Index],
        positions: &[usize],
    ) -> std::result::Result<Self, Self::Error> {
        if selected_indices.len() != positions.len() {
            return Err(anyhow::anyhow!(
                "selected_indices length {} does not match positions length {}",
                selected_indices.len(),
                positions.len()
            )
            .into());
        }
        if selected_indices.is_empty() {
            return Ok(self.clone());
        }

        let mut seen = HashSet::with_capacity(selected_indices.len());
        for (index, &position) in selected_indices.iter().zip(positions.iter()) {
            if !seen.insert(index.clone()) {
                return Err(anyhow::anyhow!("selected index appears more than once").into());
            }
            if position >= index.dim() {
                return Err(anyhow::anyhow!(
                    "selected coordinate {} is out of range for index {:?} with dim {}",
                    position,
                    index,
                    index.dim()
                )
                .into());
            }
        }

        let index_vals = selected_indices
            .iter()
            .cloned()
            .zip(positions.iter().copied())
            .collect::<Vec<_>>();
        let onehot = Self::onehot(&index_vals)?;
        Self::contract(&[self, &onehot])
    }

    /// Select positions along one index and replace it with a new index.
    ///
    /// The retained-axis counterpart of [`Self::select_indices`]: the axis stays
    /// where it is, carries `target_index`, and holds the listed positions in
    /// order. Use it to take several columns of a batch in one operation.
    ///
    /// The default selects and stacks one position at a time. A type that can
    /// copy the positions together should override it.
    ///
    /// # Arguments
    /// * `source_index` - Index of this tensor to select along.
    /// * `target_index` - New index; its dimension is `positions.len()`.
    /// * `positions` - Coordinates along `source_index`; repeats are allowed.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when `target_index` does not have dimension
    /// `positions.len()` (a dimension mismatch), when `source_index` is missing
    /// from this tensor, when a position is out of range (an out of bounds
    /// failure), or when the underlying selection or stacking reports a
    /// failure. The default also refuses an empty list of positions.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorConstructionLike};
    ///
    /// let row = DynIndex::new_dyn(2);
    /// let batch = DynIndex::new_dyn(3);
    /// let tensor = IdxTensor::from_dense(
    ///     vec![row.clone(), batch.clone()],
    ///     vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0],
    /// ).unwrap();
    /// let tail = DynIndex::new_dyn(2);
    /// let result = <IdxTensor as TensorConstructionLike>::index_select(
    ///     &tensor, &batch, tail.clone(), &[1, 2],
    /// ).unwrap();
    /// assert_eq!(result.indices(), &[row, tail]);
    /// assert_eq!(result.to_vec::<f64>().unwrap(), vec![3.0, 4.0, 5.0, 6.0]);
    /// ```
    fn index_select(
        &self,
        source_index: &<Self as TensorIndex>::Index,
        target_index: <Self as TensorIndex>::Index,
        positions: &[usize],
    ) -> std::result::Result<Self, Self::Error>
    where
        Self: TensorVectorSpace,
    {
        if target_index.dim() != positions.len() {
            return Err(anyhow::anyhow!(
                "index_select: target index dim {} does not match position count {}",
                target_index.dim(),
                positions.len()
            )
            .into());
        }
        let axis = self
            .external_indices()
            .iter()
            .position(|index| index == source_index)
            .ok_or_else(|| anyhow::anyhow!("index_select: source index is not present"))?;
        let slices = positions
            .iter()
            .map(|&position| self.select_indices(std::slice::from_ref(source_index), &[position]))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let slice_refs = slices.iter().collect::<Vec<_>>();
        Self::stack_along_new_index(&slice_refs, target_index, axis as isize)
    }

    /// Create a one-hot tensor with value 1.0 at the specified index positions.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when a position is out of range for its index
    /// (an out of bounds failure) or the underlying construction reports a
    /// failure.
    fn onehot(
        index_vals: &[(<Self as TensorIndex>::Index, usize)],
    ) -> std::result::Result<Self, Self::Error>;
}

// ============================================================================
// TensorLike trait (fully generic composite)
// ============================================================================

/// Trait for tensor-like objects that expose external indices and support contraction.
///
/// This trait is **fully generic** (monomorphic), meaning it does not support
/// trait objects (`dyn TensorLike`). For heterogeneous tensor collections,
/// use an enum wrapper instead.
///
/// # Design Principles
///
/// - **Capability composition**: combines vector-space, factorization, construction, and contraction traits
/// - **Fully generic**: Uses associated type for `Index`, returns `Self`
/// - **Stable ordering**: `external_indices()` returns indices in deterministic order
/// - **No trait objects**: Requires `Sized`, cannot use `dyn TensorLike`
///
/// # Example
///
/// ```
/// use tensor4all_core::{DynIndex, TensorContractionLike, IdxTensor};
///
/// fn contract_pair(a: &IdxTensor, b: &IdxTensor) -> anyhow::Result<IdxTensor> {
///     Ok(<IdxTensor as TensorContractionLike>::contract(&[a, b])?)
/// }
///
/// # fn main() -> anyhow::Result<()> {
/// let i = DynIndex::new_dyn(2);
/// let j = DynIndex::new_dyn(2);
/// let a = IdxTensor::from_dense(
///     vec![i.clone(), j.clone()],
///     vec![1.0, 0.0, 0.0, 1.0],
/// )?;
/// let b = IdxTensor::from_dense(vec![j.clone()], vec![2.0, 3.0])?;
///
/// let result = contract_pair(&a, &b)?;
/// assert_eq!(result.to_vec::<f64>()?, vec![2.0, 3.0]);
/// # Ok(())
/// # }
/// ```
///
/// # Heterogeneous Collections
///
/// For mixing different tensor types, define an enum:
///
/// ```
/// use tensor4all_core::{block_tensor::BlockTensor, DynIndex, IdxTensor};
///
/// let i = DynIndex::new_dyn(2);
/// let dense = IdxTensor::from_dense(vec![i.clone()], vec![1.0, 2.0]).unwrap();
/// let block = BlockTensor::new(vec![dense.clone()], (1, 1)).unwrap();
///
/// enum TensorNetwork {
///     Dense(IdxTensor),
///     Block(BlockTensor<IdxTensor>),
/// }
///
/// let network = TensorNetwork::Block(block);
/// assert!(matches!(network, TensorNetwork::Block(_)));
/// ```
///
/// # Supertrait
///
/// `TensorLike` extends several capability traits. Through those traits it provides:
/// - `external_indices()` - Get all external indices
/// - `num_external_indices()` - Count external indices
/// - `replaceind()` / `replace_indices()` - Replace indices
/// - vector-space operations such as `axpby`, `inner_product`, and `norm`
/// - tensor-network operations such as contraction, construction, and factorization
///
/// Use narrower traits such as [`TensorVectorSpace`] or
/// [`TensorContractionLike`] when an algorithm does not need the full surface.
pub trait TensorLike: TensorVectorSpace + TensorFactorizationLike + TensorConstructionLike {}

impl<T> TensorLike for T where
    T: TensorVectorSpace + TensorFactorizationLike + TensorConstructionLike
{
}

/// Result of direct sum operation.
///
/// Contains the resulting tensor and the new indices created for the summed
/// dimensions (one new index per pair in the input).
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IndexLike, TensorContractionLike, IdxTensor};
///
/// let i = DynIndex::new_dyn(2);
/// let j = DynIndex::new_dyn(3);
///
/// let a = IdxTensor::from_dense(vec![i.clone()], vec![1.0, 2.0]).unwrap();
/// let b = IdxTensor::from_dense(vec![j.clone()], vec![3.0, 4.0, 5.0]).unwrap();
///
/// let result = a.direct_sum(&b, &[(i.clone(), j.clone())]).unwrap();
///
/// // New index has dimension = 2 + 3 = 5
/// assert_eq!(result.new_indices.len(), 1);
/// assert_eq!(result.new_indices[0].dim(), 5);
/// assert_eq!(result.tensor.to_vec::<f64>().unwrap(), vec![1.0, 2.0, 3.0, 4.0, 5.0]);
/// ```
#[derive(Debug, Clone)]
pub struct DirectSumResult<T: TensorIndex> {
    /// The resulting tensor from direct sum.
    pub tensor: T,
    /// New indices created for the summed dimensions (one per pair).
    pub new_indices: Vec<T::Index>,
}

#[cfg(test)]
mod tests;
