//! What the truncation of a tree tensor network discarded.
//!
//! [`TreeTN::truncate`] and its siblings return the network alone. The
//! `truncate_with_report*` functions run the same sweep and return a
//! [`TruncationReport`] beside the network. The numbers come from the singular
//! values of the sweep's own SVDs, so a report costs no factorization.

use std::hash::Hash;

use tensor4all_core::{DiscardedNorm, TensorLike};

use super::super::localupdate::{LocalUpdateStep, LocalUpdater, StepSpectrum, TruncateStep};
use super::super::TreeTN;
use crate::error::TreeTNOperationError;

/// What one step of a truncation sweep discarded.
///
/// [`FitTruncation`](crate::FitTruncation) is the counterpart for a step of a
/// variational sum fit, where the bond cap has no separate share.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_treetn::{TreeTN, TruncationOptions};
///
/// // The matrix diag(4, 3); a cap of 1 drops the singular value 3.
/// let (s0, s1, bond) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2), DynIndex::new_dyn(2));
/// let left = IdxTensor::from_dense(vec![s0, bond.clone()], vec![1.0, 0.0, 0.0, 1.0])?;
/// let right = IdxTensor::from_dense(vec![bond, s1], vec![4.0, 0.0, 0.0, 3.0])?;
/// let tn = TreeTN::<_, usize>::from_tensors(vec![left, right], vec![0, 1])?;
///
/// let options = TruncationOptions::default().with_max_bond_dim(1);
/// let (_, report) = tn.truncate_with_report([0], options)?;
/// // The sweep visits the edge from 0 to 1, where the cap cuts, and back.
/// let [outbound, back] = report.steps.as_slice() else { panic!("one edge, two steps") };
/// assert_eq!((outbound.region, back.region), ([0, 1], [1, 0]));
/// assert!((outbound.discarded_norm.by_max_bond_dim - 3.0).abs() < 1e-14);
/// assert_eq!(back.discarded_norm.total, 0.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct TruncationStep<V> {
    /// The two ends of the truncated edge; the sweep moves from the first to
    /// the second.
    pub region: [V; 2],
    /// Frobenius distance between the whole network before and after this
    /// step, with the share of the bond cap.
    pub discarded_norm: DiscardedNorm,
}

/// What a truncation of a [`TreeTN`] discarded, in total and per bond.
///
/// Returned by [`TreeTN::truncate_with_report`] and
/// [`TreeTN::truncate_with_report_on_session`].
///
/// # What the numbers mean
///
/// The sweep moves the centre of the unitary gauge along the tree. The
/// singular values of a step are therefore those of the whole network across
/// the step's edge, and discarding some of them is an orthogonal projection of
/// the whole network. The discarded norm of one step is exactly the Frobenius
/// distance that this step adds.
///
/// Over several steps, [`Self::error_bound`] is the sum of these distances. By
/// the triangle inequality it is at least the Frobenius distance between the
/// input and the truncated network, up to rounding. The root of the sum of
/// squares is usually closer to the distance, but it is not a bound: steps on
/// different branches and return visits act on overlapping parts of the tree.
///
/// The share of the bond cap is attributed step by step: it is what
/// `max_bond_dim` discarded and the SVD policy would have kept at that step. A
/// cut at one bond changes the singular values at the next one, so the share is
/// not the distance to the result of a truncation without the cap.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor, SvdTruncationPolicy};
/// use tensor4all_treetn::{TreeTN, TruncationOptions};
///
/// // Two sites with the singular values 1, 0.5, 0.25 and 1e-6 between them.
/// let (s0, s1, bond) = (DynIndex::new_dyn(4), DynIndex::new_dyn(4), DynIndex::new_dyn(4));
/// let diagonal = |values: [f64; 4]| {
///     let mut data = vec![0.0; 16];
///     for (i, value) in values.into_iter().enumerate() {
///         data[5 * i] = value;
///     }
///     data
/// };
/// let left = IdxTensor::from_dense(vec![s0, bond.clone()], diagonal([1.0; 4]))?;
/// let right = IdxTensor::from_dense(vec![bond, s1], diagonal([1.0, 0.5, 0.25, 1e-6]))?;
/// let exact = TreeTN::<_, usize>::from_tensors(vec![left, right], vec![0, 1])?;
///
/// // The cutoff drops 1e-6. The cap of 2 also drops 0.25.
/// let options = TruncationOptions::default()
///     .with_svd_policy(SvdTruncationPolicy::new(1e-3))
///     .with_max_bond_dim(2);
/// let (truncated, report) = exact.clone().truncate_with_report([0], options)?;
///
/// let bound = report.error_bound();
/// assert!((bound.total - 0.25_f64.hypot(1e-6)).abs() < 1e-14);
/// assert!((bound.by_max_bond_dim - 0.25).abs() < 1e-14);
/// let distance = exact.to_dense()?.sub(&truncated.to_dense()?)?.norm()?;
/// assert!((bound.total - distance).abs() < 1e-14);
///
/// let norm = exact.to_dense()?.norm()?;
/// assert!((report.relative_error_bound().total - distance / norm).abs() < 1e-14);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct TruncationReport<V> {
    /// One entry per sweep step, in sweep order, so every edge appears twice.
    /// Empty for a network without edges and for an empty centre.
    pub steps: Vec<TruncationStep<V>>,
    /// Frobenius norm of the network before the truncation, from the singular
    /// values of the first step. `None` when there is no step.
    pub input_norm: Option<f64>,
}

impl<V> TruncationReport<V> {
    /// A report of no steps.
    pub(in crate::treetn) fn new() -> Self {
        Self {
            steps: Vec::new(),
            input_norm: None,
        }
    }

    /// Upper bound on the Frobenius distance between the input and the
    /// truncated network: the sum over [`Self::steps`].
    ///
    /// `by_max_bond_dim` is the sum of the cap's shares. It is zero when the cap
    /// did not bind, also when a rank equals the cap.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_treetn::{TreeTN, TruncationOptions};
    ///
    /// // The product state (1, 0) ⊗ (3, 4) on a bond of dimension 2 has rank 1.
    /// let (s0, s1, bond) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2), DynIndex::new_dyn(2));
    /// let left = IdxTensor::from_dense(vec![s0, bond.clone()], vec![1.0, 0.0, 0.0, 0.0])?;
    /// let right = IdxTensor::from_dense(vec![bond, s1], vec![3.0, 0.0, 4.0, 0.0])?;
    /// let tn = TreeTN::<_, usize>::from_tensors(vec![left, right], vec![0, 1])?;
    ///
    /// let options = TruncationOptions::default().with_max_bond_dim(1);
    /// let (truncated, report) = tn.truncate_with_report([0], options)?;
    /// // The bond sits at the cap, and the cap cut nothing.
    /// assert_eq!(truncated.link_dims(), vec![1]);
    /// assert_eq!(report.error_bound().by_max_bond_dim, 0.0);
    /// assert!(report.error_bound().total < 1e-14);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn error_bound(&self) -> DiscardedNorm {
        let mut bound = DiscardedNorm::default();
        for step in &self.steps {
            bound.total += step.discarded_norm.total;
            bound.by_max_bond_dim += step.discarded_norm.by_max_bond_dim;
        }
        bound
    }

    /// [`Self::error_bound`] divided by the norm of the input network.
    ///
    /// Zero when nothing was discarded, also for a network of norm zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_treetn::{TreeTN, TruncationOptions};
    ///
    /// // The matrix diag(4, 3) has norm 5; a cap of 1 drops the singular value 3.
    /// let (s0, s1, bond) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2), DynIndex::new_dyn(2));
    /// let left = IdxTensor::from_dense(vec![s0, bond.clone()], vec![1.0, 0.0, 0.0, 1.0])?;
    /// let right = IdxTensor::from_dense(vec![bond, s1], vec![4.0, 0.0, 0.0, 3.0])?;
    /// let tn = TreeTN::<_, usize>::from_tensors(vec![left, right], vec![0, 1])?;
    ///
    /// let options = TruncationOptions::default().with_max_bond_dim(1);
    /// let (_, report) = tn.truncate_with_report([0], options)?;
    /// assert!((report.relative_error_bound().by_max_bond_dim - 0.6).abs() < 1e-14);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn relative_error_bound(&self) -> DiscardedNorm {
        self.input_norm.map_or_else(DiscardedNorm::default, |norm| {
            self.error_bound().relative_to(norm)
        })
    }
}

/// Runs the truncation step of `updater` and records what each step discards.
pub(super) struct ReportingUpdater<'r, U, V> {
    pub(super) updater: U,
    pub(super) report: &'r mut TruncationReport<V>,
}

impl<T, V, U> LocalUpdater<T, V> for ReportingUpdater<'_, U, V>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
    U: TruncateStep<T, V>,
{
    fn update(
        &mut self,
        subtree: TreeTN<T, V>,
        step: &LocalUpdateStep<V>,
        _full_treetn: &TreeTN<T, V>,
    ) -> Result<TreeTN<T, V>, TreeTNOperationError> {
        let (subtree, spectrum) = self.updater.truncate_step(subtree, step)?;
        let StepSpectrum {
            retained: Some(retained),
            discarded_norm: Some(discarded_norm),
        } = spectrum
        else {
            return Err(anyhow::anyhow!(
                "the SVD of this tensor type reports no discarded norm; truncate without a report"
            )
            .into());
        };
        let [from, to] = step.nodes.as_slice() else {
            return Err(anyhow::anyhow!(
                "a truncation step updates 2 nodes, got {}",
                step.nodes.len()
            )
            .into());
        };
        if self.report.input_norm.is_none() {
            let norm = retained
                .into_iter()
                .rev()
                .fold(discarded_norm.total, f64::hypot);
            self.report.input_norm = Some(norm);
        }
        self.report.steps.push(TruncationStep {
            region: [from.clone(), to.clone()],
            discarded_norm,
        });
        Ok(subtree)
    }
}

#[cfg(test)]
mod tests;
