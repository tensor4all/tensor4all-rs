//! What an adaptive truncation of a partition discarded, patch by patch.

use tensor4all_core::DiscardedNorm;
use tensor4all_treetn::TruncationReport;

use crate::projector::Projector;

/// What an adaptive truncation did to one input patch.
///
/// Unlike [`PatchCapRecord`](crate::PatchCapRecord), which flags the patches
/// whose rank the cap set, this record holds the norm that was discarded.
///
/// # Examples
///
/// See [`PartitionTruncationReport`], which holds one record per input patch.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct PatchTruncation<V> {
    /// Projector of the patch.
    pub projector: Projector,
    /// Frobenius norm of the patch before the truncation.
    ///
    /// Taken from [`TruncationReport::input_norm`] when the patch is swept,
    /// avoiding `norm_squared.sqrt()` underflow on tiny patches. For a dropped
    /// or bondless patch it falls back to `norm_squared.sqrt()`, which
    /// underflows to `0.0` below roughly `1e-162`; `relative_error_bound()`
    /// still returns zero rather than `inf` or `NaN`.
    pub input_norm: f64,
    /// Report of the patch's truncation sweep. `None` when the whole patch fell
    /// below its budget and was dropped.
    pub truncation: Option<TruncationReport<V>>,
}

impl<V> PatchTruncation<V> {
    /// Upper bound on the Frobenius distance between the patch before and after
    /// the truncation.
    ///
    /// This is [`TruncationReport::error_bound`] for a truncated patch, and the
    /// norm of the patch for a dropped one: the budget dropped it, not the cap.
    ///
    /// # Examples
    ///
    /// See [`PartitionTruncationReport`].
    #[must_use]
    pub fn error_bound(&self) -> DiscardedNorm {
        match &self.truncation {
            Some(report) => report.error_bound(),
            None => DiscardedNorm {
                total: self.input_norm,
                by_max_bond_dim: 0.0,
            },
        }
    }

    /// [`Self::error_bound`] divided by the norm of the patch.
    ///
    /// # Examples
    ///
    /// See [`PartitionTruncationReport`].
    #[must_use]
    pub fn relative_error_bound(&self) -> DiscardedNorm {
        self.error_bound().relative_to(self.input_norm)
    }
}

/// What an adaptive truncation of a partition discarded.
///
/// Returned by
/// [`truncate_adaptive_with_report_on_lanes`](crate::truncate_adaptive_with_report_on_lanes)
/// and
/// [`truncate_adaptive_with_report_on_session`](crate::truncate_adaptive_with_report_on_session).
///
/// Within one patch the bounds of the sweep steps add up, see
/// [`TruncationReport`]. Different patches have disjoint supports, so their
/// errors are orthogonal and the squares of their bounds add up.
///
/// # Examples
///
/// ```
/// use tenferro_cpu::CpuEngine;
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{
///     truncate_adaptive_with_report_on_session, BudgetAllocation, PartitionedTreeTN, Projector,
///     SubDomainTreeTN,
/// };
/// use tensor4all_tensorbackend::explicit::Session;
/// use tensor4all_treetn::TreeTN;
///
/// // Two patches in `p`, each a 2 x 2 matrix over (a, b) with given singular values.
/// let (p, a, b) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2), DynIndex::new_dyn(2));
/// let patch = |singular_values: [f64; 2], coordinate: usize| {
///     let bond = DynIndex::new_dyn(2);
///     let left = IdxTensor::from_dense(
///         vec![p.clone(), a.clone(), bond.clone()],
///         vec![1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
///     )?;
///     let [first, second] = singular_values;
///     let right = IdxTensor::from_dense(vec![bond, b.clone()], vec![first, 0.0, 0.0, second])?;
///     let tree = TreeTN::from_tensors(vec![left, right], vec![0usize, 1])?;
///     let projector = Projector::from_pairs([(p.clone(), coordinate)])?;
///     Ok::<_, Box<dyn std::error::Error>>(SubDomainTreeTN::new(tree, projector)?)
/// };
/// let partition =
///     PartitionedTreeTN::from_subdomains(vec![patch([4.0, 3.0], 0)?, patch([12.0, 0.0], 1)?])?;
///
/// // The cap of 1 cuts the first patch. The second one has rank 1.
/// let mut engine = CpuEngine::serial();
/// let mut session = Session::new(&mut engine);
/// let (truncated, report) = truncate_adaptive_with_report_on_session(
///     &mut session,
///     &partition,
///     &0,
///     1e-20,
///     BudgetAllocation::Norm,
///     Some(1),
///     None,
/// )?;
/// assert_eq!(truncated.len(), 2);
///
/// let cut: Vec<_> = report
///     .patches
///     .iter()
///     .filter(|patch| patch.error_bound().by_max_bond_dim > 0.0)
///     .collect();
/// assert_eq!(cut.len(), 1);
/// assert_eq!(cut[0].projector, Projector::from_pairs([(p, 0)])?);
/// assert!((cut[0].relative_error_bound().by_max_bond_dim - 0.6).abs() < 1e-14);
///
/// // The norm of the partition is sqrt(4^2 + 3^2 + 12^2) = 13.
/// assert!((report.error_bound().total - 3.0).abs() < 1e-14);
/// assert!((report.relative_error_bound().total - 3.0 / 13.0).abs() < 1e-14);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct PartitionTruncationReport<V> {
    /// One record per input patch, dropped patches included, in the logical
    /// `(node_name, axis, coordinate)` order of the projectors.
    pub patches: Vec<PatchTruncation<V>>,
}

impl<V> PartitionTruncationReport<V> {
    /// Upper bound on the Frobenius distance between the input and the
    /// truncated partition: the root of the summed squares of
    /// [`PatchTruncation::error_bound`].
    ///
    /// # Examples
    ///
    /// See [`PartitionTruncationReport`].
    #[must_use]
    pub fn error_bound(&self) -> DiscardedNorm {
        let mut bound = DiscardedNorm::default();
        for patch in &self.patches {
            let patch = patch.error_bound();
            bound.total = bound.total.hypot(patch.total);
            bound.by_max_bond_dim = bound.by_max_bond_dim.hypot(patch.by_max_bond_dim);
        }
        bound
    }

    /// [`Self::error_bound`] divided by the norm of the input partition.
    ///
    /// # Examples
    ///
    /// See [`PartitionTruncationReport`].
    #[must_use]
    pub fn relative_error_bound(&self) -> DiscardedNorm {
        let input_norm = self
            .patches
            .iter()
            .fold(0.0, |norm: f64, patch| norm.hypot(patch.input_norm));
        self.error_bound().relative_to(input_norm)
    }
}
