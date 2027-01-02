//! Local truncation reports for zip-up and fit contractions (#1937).
//!
//! Neither zip-up nor fit produces an upper bound on `||A B - result||_F`.
//! This module intentionally exposes no `error_bound()` method on either
//! report type.
//!
//! - [`LocalTruncationReport`] (returned by zip-up `_with_report` methods)
//!   records each local SVD loss and carries neither an upper nor a lower
//!   bound, because the uncontracted part of the network is not isometric even
//!   when both operands are unitary-canonical.
//! - [`FitContractionReport`] (returned by fit `_with_report` functions)
//!   records each two-site SVD loss and provides
//!   [`FitContractionReport::error_lower_bound`], which returns the discarded
//!   norm of the last step of the last sweep. Because the surroundings of the
//!   final two-site update are orthonormal and the network is not modified
//!   afterwards, that number is a lower bound on `||A B - result||_F` up to
//!   floating-point rounding.

use tensor4all_core::DiscardedNorm;

/// What one local factorization step of a zip-up or fit contraction discarded.
///
/// Unlike [`TruncationStep`](crate::TruncationStep), this step is **not**
/// guaranteed to be the Frobenius distance added to the whole product network.
///
/// # Examples
///
/// ```
/// use tensor4all_core::DiscardedNorm;
/// use tensor4all_treetn::LocalTruncationStep;
///
/// let _ = std::any::type_name::<LocalTruncationStep<usize>>();
/// let _ = DiscardedNorm::default();
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct LocalTruncationStep<V> {
    /// The two nodes associated with the factorized bond.
    ///
    /// For zip-up, this is `[source, destination]` in sweep order (for the
    /// final two-site block of a chain, `[penultimate, last]` for SVD and
    /// `[last, penultimate]` for exact QR). For fit, this is the ordered pair
    /// updated by the two-site step.
    pub region: [V; 2],
    /// Frobenius norm discarded by this local factorization, with the share
    /// forced by `max_bond_dim`. At threshold 0, `by_max_bond_dim` also counts
    /// round-off singular values.
    pub discarded_norm: DiscardedNorm,
}

/// Local factorization losses recorded during a zip-up contraction.
///
/// Returned by [`TreeTN::contract_zipup_with_report`](crate::TreeTN::contract_zipup_with_report).
///
/// # Why there is no bound
///
/// In a zip-up contraction, each intermediate factorization truncates a
/// partially contracted block whose uncontracted complement is generally not
/// isometric, even when both input networks are unitary-canonical. Constructive
/// interference across the contracted internal indices can amplify a dropped
/// singular value: for example, two isometric right cores `A[1][a, k] = δ_{a,k}`
/// and `B[1][b, k] = δ_{b,k}` contract to `W_R` with singular value `√2 > 1`, so
/// a local drop of `√2` on `(|00⟩ + |11⟩) / √2` produces a true error of `2`.
///
/// Consequently this type provides no `error_bound()` and no
/// `error_lower_bound()`.
///
/// When `factorize_auto` selects the Gram-matrix route (relative cutoff squared
/// above `1e-12` on untracked `f64`/`Complex64` chain blocks), the discarded
/// norm is computed from the square roots of the dropped eigenvalues at no
/// extra cost, so its accuracy is about `√ε · ‖block‖`.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_treetn::TreeTN;
///
/// let s = DynIndex::new_dyn(2);
/// let k = DynIndex::new_dyn(2);
/// let a = TreeTN::from_tensors(
///     vec![IdxTensor::from_dense(vec![s, k.clone()], vec![1.0_f64, 0.0, 0.0, 1.0])?],
///     vec![0usize],
/// )?;
/// let b = TreeTN::from_tensors(
///     vec![IdxTensor::from_dense(vec![k], vec![3.0_f64, 4.0])?],
///     vec![0usize],
/// )?;
/// let (product, report) = a.contract_zipup_with_report(&b, &0, None, None)?;
/// assert_eq!(product.to_dense()?.to_vec::<f64>()?, vec![3.0, 4.0]);
/// assert!(report.steps.is_empty());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct LocalTruncationReport<V> {
    /// Local factorization losses in execution order.
    ///
    /// Exact QR steps report `DiscardedNorm::default()`. Under
    /// [`ContractionTopology::PruneScalarSubtrees`](crate::contraction::ContractionTopology::PruneScalarSubtrees)
    /// on a chain, steps from the final unitary truncation sweep are appended
    /// in sweep order. Empty for a single-node network.
    pub steps: Vec<LocalTruncationStep<V>>,
}

impl<V> LocalTruncationReport<V> {
    /// Create an empty report.
    pub(in crate::treetn) fn new() -> Self {
        Self { steps: Vec::new() }
    }
}

/// Local factorization losses recorded during a variational fit contraction.
///
/// Returned by [`contract_fit_with_report`](crate::contract_fit_with_report),
/// [`contract_fit_from_initial_with_report`](crate::contract_fit_from_initial_with_report),
/// and [`contract_fit_from_initial_with_report_on_session`](crate::contract_fit_from_initial_with_report_on_session).
///
/// # What the numbers mean
///
/// Each entry in [`Self::steps`] records what one two-site SVD step discarded
/// from its local optimum. Because earlier sweeps are not finalized, the sum of
/// step losses is **not** an upper bound on `‖A B - result‖_F`, so this type
/// provides no `error_bound()`.
///
/// However, at the last step of the last sweep, the environment around the
/// updated pair of nodes is orthonormal, so the local optimum is the orthogonal
/// projection `P(A B)` of the exact product onto the span of the surroundings,
/// and the returned network is not modified afterwards. By Pythagoras,
/// `‖A B - X‖_F² = ‖(I - P)(A B)‖_F² + ‖local_optimum - left · right‖_F²`, so
/// [`Self::error_lower_bound`] is a lower bound on `‖A B - X‖_F` up to
/// floating-point rounding.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_treetn::{contract_fit_with_report, FitOptions, TreeTN};
///
/// let s = DynIndex::new_dyn(2);
/// let a = TreeTN::from_tensors(
///     vec![IdxTensor::from_dense(vec![s.clone()], vec![1.0_f64, 2.0])?],
///     vec![0usize],
/// )?;
/// let b = TreeTN::from_tensors(
///     vec![IdxTensor::from_dense(vec![s], vec![3.0_f64, 4.0])?],
///     vec![0usize],
/// )?;
/// let (product, report) = contract_fit_with_report(&a, &b, &0, FitOptions::new(0))?;
/// assert_eq!(product.to_dense()?.to_vec::<f64>()?, vec![11.0]);
/// assert_eq!(report.error_lower_bound(), None);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct FitContractionReport<V> {
    /// Local two-site SVD losses in sweep order. Empty when `nfullsweeps == 0`
    /// or when the network has a single node.
    pub steps: Vec<LocalTruncationStep<V>>,
}

impl<V> FitContractionReport<V> {
    /// Create an empty report.
    pub(in crate::treetn) fn new() -> Self {
        Self { steps: Vec::new() }
    }

    /// Lower bound on the Frobenius error `‖A B - result‖_F` from the last
    /// two-site step of the last sweep (up to floating-point rounding).
    ///
    /// Returns `None` when no sweep step executed (`nfullsweeps == 0` or a
    /// single-node network). This is a **lower** bound, never an upper bound:
    /// the error orthogonal to the final two-site subspace is not measured.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor, SvdTruncationPolicy};
    /// use tensor4all_treetn::{contract_fit_with_report, FitOptions, TreeTN};
    ///
    /// let s = DynIndex::new_dyn(2);
    /// let a = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![s.clone()], vec![1.0_f64, 2.0])?],
    ///     vec![0usize],
    /// )?;
    /// let b = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![s], vec![3.0_f64, 4.0])?],
    ///     vec![0usize],
    /// )?;
    /// let options = FitOptions::new(1).with_svd_policy(SvdTruncationPolicy::new(1e-12));
    /// let (_, report) = contract_fit_with_report(&a, &b, &0, options)?;
    /// assert_eq!(report.error_lower_bound(), None);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn error_lower_bound(&self) -> Option<f64> {
        self.steps.last().map(|step| step.discarded_norm.total)
    }
}
