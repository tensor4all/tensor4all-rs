//! Selected-output contraction whose Fit starts from an earlier result (#1832).

use rustc_hash::FxHashSet;
use std::fmt::Debug;
use std::hash::Hash;

use hataori_tenferro::TenferroLanes;
use tensor4all_core::DynIndex;
use tensor4all_tensorbackend::explicit::Session;
use tensor4all_treetn::contraction::{ContractionMethod, ContractionOptions};

use super::lanes_map::PatchRunner;
use super::{PartitionedContractionOptions, PartitionedTreeTN};
use crate::error::{PartitionedTreeTNError, Result};
use crate::projector::Projector;
use crate::subdomain_tree_tn::SubDomainTreeTN;

/// Refuse a warm start for any method but Fit, the only one that sweeps from a start.
pub(super) fn ensure_fit_method(options: &ContractionOptions) -> Result<()> {
    if options.method == ContractionMethod::Fit {
        Ok(())
    } else {
        Err(PartitionedTreeTNError::InvalidOptions {
            operation: "contract_selected_from_initial",
            reason: "a warm start requires ContractionMethod::Fit",
        })
    }
}

impl<V> PartitionedTreeTN<V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    /// Contract two partitions, forming only the output patches whose
    /// projector is in `wanted`, and start the Fit of each output from its
    /// patch in `initial` instead of the zip-up start.
    ///
    /// Use it when an earlier result for the same outputs is at hand, for
    /// example the previous iteration of an outer loop: a Fit started near
    /// its answer needs fewer sweeps than one started from the zip-up
    /// contraction, and it skips that contraction. Everything else is
    /// [`Self::contract_selected`]: the same pairs, validation, group sums and
    /// result layout.
    ///
    /// A wanted output takes its seed, the patch of `initial` under the same
    /// projector key, only when one pair forms it and that pair's contraction
    /// runs a Fit. Every other output starts as in [`Self::contract_selected`]
    /// and gets its patch bit for bit:
    ///
    /// - an output with no patch in `initial`;
    /// - an output summed from several pairs, because its patch approximates
    ///   the sum and not any one pair's contribution;
    /// - an output whose pair is contracted exactly (an operand whose bonds all
    ///   have dimension one, or an implicit-identity pair), which runs no Fit.
    ///
    /// A patch of `initial` is checked only where a Fit starts from it: under
    /// an output summed from several pairs or contracted exactly it is neither
    /// used nor checked.
    ///
    /// The seed's bond dimensions are free. Before the sweeps it is brought to
    /// canonical form at `center`, a change of gauge that leaves the network it
    /// represents unchanged. `options` sets the sweeps as for a cold
    /// start (`nfullsweeps`, `convergence_tol`, truncation). Patches of
    /// `initial` that no wanted output uses are ignored.
    ///
    /// # Arguments
    ///
    /// * `other` - Second operand, with the same named topology.
    /// * `center` - Existing node used as the contraction and truncation center.
    /// * `options` - TreeTN contraction method, rank policy, and group-sum
    ///   options; the method must be
    ///   [`ContractionMethod::Fit`](tensor4all_treetn::contraction::ContractionMethod::Fit).
    /// * `wanted` - Exact output projector keys to form, as in
    ///   [`Self::contract_selected`].
    /// * `initial` - Earlier output patches keyed by their output projector,
    ///   such as an earlier result of [`Self::contract_selected`] or of this
    ///   method on operands with the same site indices.
    ///
    /// # Returns
    ///
    /// A new partition holding at most one patch per wanted key.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::InvalidOptions`] when the method is
    /// not Fit. A seed that is used must have the pair's topology and dtype
    /// ([`PartitionedTreeTNError::TopologyMismatch`],
    /// [`PartitionedTreeTNError::DTypeMismatch`]) and carry exactly the pair's
    /// output site indices on every node ([`PartitionedTreeTNError::TreeTN`]).
    /// Returns [`PartitionedTreeTNError::FitResidualCheckFailed`] when the Fit
    /// of a pair, seeded or not, fails its residual check. Otherwise returns the
    /// errors of [`Self::contract_selected`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor, SvdTruncationPolicy};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::{contraction::ContractionOptions, TreeTN};
    ///
    /// // Two-node chains A (sites x, k) and B (sites k, y), contracted over k.
    /// let index = || DynIndex::new_dyn(2);
    /// let (x0, x1, k0, k1, y0, y1, bond_a, bond_b) =
    ///     (index(), index(), index(), index(), index(), index(), index(), index());
    /// let values = |shift: f64| (0..8).map(|v| (v as f64 + shift).sin()).collect::<Vec<f64>>();
    /// let a = TreeTN::from_tensors(
    ///     vec![
    ///         IdxTensor::from_dense(vec![x0.clone(), k0.clone(), bond_a.clone()], values(0.0))?,
    ///         IdxTensor::from_dense(vec![bond_a, x1, k1.clone()], values(1.0))?,
    ///     ],
    ///     vec![0usize, 1],
    /// )?;
    /// let b = TreeTN::from_tensors(
    ///     vec![
    ///         IdxTensor::from_dense(vec![k0, y0, bond_b.clone()], values(2.0))?,
    ///         IdxTensor::from_dense(vec![bond_b, k1, y1], values(3.0))?,
    ///     ],
    ///     vec![0usize, 1],
    /// )?;
    /// let rows = PartitionedTreeTN::from_subdomains(vec![
    ///     SubDomainTreeTN::new(a.clone(), Projector::from_pairs([(x0.clone(), 0)])?)?,
    ///     SubDomainTreeTN::new(a, Projector::from_pairs([(x0.clone(), 1)])?)?,
    /// ])?;
    /// let whole = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(b)?)?;
    /// let wanted = [Projector::from_pairs([(x0, 1)])?];
    /// let options = ContractionOptions::fit()
    ///     .with_nfullsweeps(2)
    ///     .with_svd_policy(SvdTruncationPolicy::new(1e-12));
    ///
    /// let first = rows.contract_selected(&whole, &0, options.clone(), &wanted)?;
    /// // The next call starts from the first result.
    /// let next = rows.contract_selected_from_initial(&whole, &0, options, &wanted, &first)?;
    /// let first_dense = first.get(&wanted[0]).ok_or("missing")?.data().to_dense()?;
    /// let next_dense = next.get(&wanted[0]).ok_or("missing")?.data().to_dense()?;
    /// assert!(next_dense.distance(&first_dense)? < 1e-10);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn contract_selected_from_initial(
        &self,
        other: &Self,
        center: &V,
        options: impl Into<PartitionedContractionOptions>,
        wanted: &[Projector],
        initial: &Self,
    ) -> Result<Self> {
        let wanted: FxHashSet<Projector> = wanted.iter().cloned().collect();
        self.contract_with_selection(other, center, options.into(), Some(&wanted), Some(initial))
    }

    /// [`Self::contract_selected_from_initial`] on the caller's `session`, one
    /// output after another.
    ///
    /// This is the warm-started counterpart of
    /// [`Self::contract_selected_on_session`]: the same seeds as
    /// [`Self::contract_selected_from_initial`], with every contraction, Fit,
    /// group sum and truncation on `session`, so no stage enters the
    /// process-global execution backend. It returns the same patches as
    /// [`Self::contract_selected_from_initial_on_lanes`], bit for bit.
    ///
    /// # Arguments
    ///
    /// * `other`, `center`, `options`, `wanted`, `initial` - As in
    ///   [`Self::contract_selected_from_initial`].
    /// * `session` - Explicit session every output runs on.
    ///
    /// # Returns
    ///
    /// A new partition holding at most one patch per wanted key.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::contract_selected_from_initial`], including
    /// [`PartitionedTreeTNError::FitResidualCheckFailed`], and of
    /// [`Self::contract_selected_on_session`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::CpuEngine;
    /// use tensor4all_core::{DynIndex, IdxTensor, SvdTruncationPolicy};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_tensorbackend::explicit::Session;
    /// use tensor4all_treetn::{contraction::ContractionOptions, TreeTN};
    ///
    /// let index = || DynIndex::new_dyn(2);
    /// let (x0, x1, k0, k1, y0, y1, bond_a, bond_b) =
    ///     (index(), index(), index(), index(), index(), index(), index(), index());
    /// let values = |shift: f64| (0..8).map(|v| (v as f64 + shift).sin()).collect::<Vec<f64>>();
    /// let a = TreeTN::from_tensors(
    ///     vec![
    ///         IdxTensor::from_dense(vec![x0.clone(), k0.clone(), bond_a.clone()], values(0.0))?,
    ///         IdxTensor::from_dense(vec![bond_a, x1, k1.clone()], values(1.0))?,
    ///     ],
    ///     vec![0usize, 1],
    /// )?;
    /// let b = TreeTN::from_tensors(
    ///     vec![
    ///         IdxTensor::from_dense(vec![k0, y0, bond_b.clone()], values(2.0))?,
    ///         IdxTensor::from_dense(vec![bond_b, k1, y1], values(3.0))?,
    ///     ],
    ///     vec![0usize, 1],
    /// )?;
    /// let rows = PartitionedTreeTN::from_subdomains(vec![
    ///     SubDomainTreeTN::new(a.clone(), Projector::from_pairs([(x0.clone(), 0)])?)?,
    ///     SubDomainTreeTN::new(a, Projector::from_pairs([(x0.clone(), 1)])?)?,
    /// ])?;
    /// let whole = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(b)?)?;
    /// let wanted = [Projector::from_pairs([(x0, 0)])?];
    /// let options = ContractionOptions::fit()
    ///     .with_nfullsweeps(2)
    ///     .with_svd_policy(SvdTruncationPolicy::new(1e-12));
    ///
    /// let mut engine = CpuEngine::serial();
    /// let mut session = Session::new(&mut engine);
    /// let first =
    ///     rows.contract_selected_on_session(&whole, &0, options.clone(), &wanted, &mut session)?;
    /// let next = rows.contract_selected_from_initial_on_session(
    ///     &whole, &0, options, &wanted, &first, &mut session,
    /// )?;
    /// let first_dense = first.get(&wanted[0]).ok_or("missing")?.data().to_dense()?;
    /// let next_dense = next.get(&wanted[0]).ok_or("missing")?.data().to_dense()?;
    /// assert!(next_dense.distance(&first_dense)? < 1e-10);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn contract_selected_from_initial_on_session(
        &self,
        other: &Self,
        center: &V,
        options: impl Into<PartitionedContractionOptions>,
        wanted: &[Projector],
        initial: &Self,
        session: &mut Session<'_>,
    ) -> Result<Self> {
        let wanted: FxHashSet<Projector> = wanted.iter().cloned().collect();
        self.contract_with_selection_with(
            other,
            center,
            options.into(),
            Some(&wanted),
            Some(initial),
            None,
            &mut PatchRunner::Session(session),
        )
    }

    /// [`Self::contract_selected_from_initial`] on caller-owned scheduler lanes.
    ///
    /// This is the warm-started counterpart of
    /// [`Self::contract_selected_on_lanes`]: the same seeds as
    /// [`Self::contract_selected_from_initial`], with every wanted output
    /// contracted, summed and truncated on its lane's explicit [`Session`].
    /// See [`Self::contract_on_lanes`] for the `item_sites` grouping,
    /// determinism, canonical first-error and cooperative cancellation
    /// contracts.
    ///
    /// # Arguments
    ///
    /// * `other`, `center`, `options`, `wanted`, `initial` - As in
    ///   [`Self::contract_selected_from_initial`].
    /// * `item_sites` - Optional subset of projected output site indices
    ///   defining one parallel lane item, or `None` for one output projector
    ///   per lane item.
    /// * `lanes` - Caller-owned lane executor (`TenferroLanes`).
    ///
    /// # Returns
    ///
    /// A new partition holding at most one patch per wanted key.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::contract_selected_from_initial`], including
    /// [`PartitionedTreeTNError::FitResidualCheckFailed`], and of
    /// [`Self::contract_selected_on_lanes`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hataori_tenferro::TenferroLanes;
    /// use tenferro_cpu::CpuEngine;
    /// use tensor4all_core::{DynIndex, IdxTensor, SvdTruncationPolicy};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::{contraction::ContractionOptions, TreeTN};
    ///
    /// let index = || DynIndex::new_dyn(2);
    /// let (x0, x1, k0, k1, y0, y1, bond_a, bond_b) =
    ///     (index(), index(), index(), index(), index(), index(), index(), index());
    /// let values = |shift: f64| (0..8).map(|v| (v as f64 + shift).sin()).collect::<Vec<f64>>();
    /// let a = TreeTN::from_tensors(
    ///     vec![
    ///         IdxTensor::from_dense(vec![x0.clone(), k0.clone(), bond_a.clone()], values(0.0))?,
    ///         IdxTensor::from_dense(vec![bond_a, x1, k1.clone()], values(1.0))?,
    ///     ],
    ///     vec![0usize, 1],
    /// )?;
    /// let b = TreeTN::from_tensors(
    ///     vec![
    ///         IdxTensor::from_dense(vec![k0, y0, bond_b.clone()], values(2.0))?,
    ///         IdxTensor::from_dense(vec![bond_b, k1, y1], values(3.0))?,
    ///     ],
    ///     vec![0usize, 1],
    /// )?;
    /// let rows = PartitionedTreeTN::from_subdomains(vec![
    ///     SubDomainTreeTN::new(a.clone(), Projector::from_pairs([(x0.clone(), 0)])?)?,
    ///     SubDomainTreeTN::new(a, Projector::from_pairs([(x0.clone(), 1)])?)?,
    /// ])?;
    /// let whole = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(b)?)?;
    /// let wanted = [
    ///     Projector::from_pairs([(x0.clone(), 0)])?,
    ///     Projector::from_pairs([(x0, 1)])?,
    /// ];
    /// let options = ContractionOptions::fit()
    ///     .with_nfullsweeps(2)
    ///     .with_svd_policy(SvdTruncationPolicy::new(1e-12));
    ///
    /// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
    /// let first = rows.contract_selected(&whole, &0, options.clone(), &wanted)?;
    /// let next = rows.contract_selected_from_initial_on_lanes(
    ///     &whole, &0, options, &wanted, &first, None, &mut lanes,
    /// )?;
    /// assert_eq!(next.len(), 2);
    /// for key in &wanted {
    ///     let first_dense = first.get(key).ok_or("missing")?.data().to_dense()?;
    ///     let next_dense = next.get(key).ok_or("missing")?.data().to_dense()?;
    ///     assert!(next_dense.distance(&first_dense)? < 1e-10);
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[allow(clippy::too_many_arguments)] // The lanes entry adds `item_sites` and `lanes`.
    pub fn contract_selected_from_initial_on_lanes(
        &self,
        other: &Self,
        center: &V,
        options: impl Into<PartitionedContractionOptions>,
        wanted: &[Projector],
        initial: &Self,
        item_sites: Option<&[DynIndex]>,
        lanes: &mut TenferroLanes,
    ) -> Result<Self> {
        let wanted: FxHashSet<Projector> = wanted.iter().cloned().collect();
        self.contract_with_selection_with(
            other,
            center,
            options.into(),
            Some(&wanted),
            Some(initial),
            item_sites,
            &mut PatchRunner::Lanes(lanes),
        )
    }
}

/// The seed of `output`: its patch in `initial`, when `initial` is given and
/// one planned pair forms `output` (`pairs_forming_output == 1`).
///
/// Every route picks its seeds here, so the global, session and lanes entries
/// agree on which outputs start warm.
pub(super) fn warm_start_seed<'i, V>(
    initial: Option<&'i PartitionedTreeTN<V>>,
    output: &Projector,
    pairs_forming_output: usize,
) -> Option<&'i SubDomainTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    initial
        .filter(|_| pairs_forming_output == 1)
        .and_then(|initial| initial.get(output))
}
