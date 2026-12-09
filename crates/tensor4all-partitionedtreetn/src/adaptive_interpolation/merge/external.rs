//! Sibling merging of patches produced outside the adaptive driver.
//!
//! [`merge_sibling_patches`] applies the rule of [`merge_siblings`] to any
//! partition whose per-patch L2 errors are known, for example piecewise
//! polynomial patches embedded as projected networks.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Debug;
use std::hash::Hash;

use hataori::{map_in_lanes, MapInError};
use hataori_tenferro::TenferroLanes;
use tensor4all_tensorbackend::explicit::Session;

use super::super::verify::{AuditedTerm, Term};
use super::super::{invalid, PatchedInterpolationError};
#[cfg(doc)]
use super::merge_siblings;
use super::{
    insert_leaf, merge_leaves, merge_leaves_on_lanes, partition_from_leaves, Leaf, MergeConfig,
    SiblingMergeReport,
};
use crate::lpt::{reorder_for_lpt, restore_canonical_order_with_err, WorkCost};
use crate::reconstruction::{truncate_toward_allowance, truncate_toward_allowance_on_session};
use crate::{DynIndex, PartitionedTreeTN, PartitionedTreeTNError, Projector, SubDomainTreeTN};

/// The L2 error of one patch produced outside
/// [`patched_interpolate`](crate::adaptive_interpolation::patched_interpolate), the input of
/// [`merge_sibling_patches`].
///
/// `rms` is the patch's error over its own points divided by the square root
/// of their number, `||f - g_P|| / sqrt(|P|)`. A per-value bound such as a
/// sampled maximum is a valid (conservative) `rms`. Set `certified` only when
/// `rms` is exact up to rounding, for example measured exhaustively.
///
/// # Examples
///
/// ```
/// use tensor4all_partitionedtreetn::adaptive_interpolation::PatchErrorBound;
/// use tensor4all_partitionedtreetn::Projector;
///
/// let bound = PatchErrorBound::new(Projector::new(), 1e-6);
/// assert_eq!(bound.rms, 1e-6);
/// assert!(!bound.certified);
/// assert!(PatchErrorBound::new(Projector::new(), 0.0).with_certified(true).certified);
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct PatchErrorBound {
    /// The patch's projector, equal to the projector of its network in the
    /// partition, or of a zero patch absent from the partition.
    pub projector: Projector,
    /// The patch's RMS error, finite and nonnegative.
    pub rms: f64,
    /// Whether `rms` is exact up to rounding rather than an estimate.
    pub certified: bool,
}

impl PatchErrorBound {
    /// An uncertified bound `rms` for the patch `projector`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_partitionedtreetn::adaptive_interpolation::PatchErrorBound;
    /// use tensor4all_partitionedtreetn::Projector;
    ///
    /// assert_eq!(PatchErrorBound::new(Projector::new(), 2.0).rms, 2.0);
    /// ```
    pub fn new(projector: Projector, rms: f64) -> Self {
        Self {
            projector,
            rms,
            certified: false,
        }
    }

    /// Set [`Self::certified`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_partitionedtreetn::adaptive_interpolation::PatchErrorBound;
    /// use tensor4all_partitionedtreetn::Projector;
    ///
    /// assert!(PatchErrorBound::new(Projector::new(), 0.0).with_certified(true).certified);
    /// ```
    pub fn with_certified(mut self, certified: bool) -> Self {
        self.certified = certified;
        self
    }
}

/// Options of [`merge_sibling_patches`].
///
/// # Examples
///
/// ```
/// use tensor4all_partitionedtreetn::adaptive_interpolation::SiblingPatchMergeOptions;
///
/// let options = SiblingPatchMergeOptions::new(32).with_leaf_slack_share(0.5);
/// assert_eq!(options.max_bond_dim, 32);
/// assert_eq!(options.leaf_slack_share, 0.5);
/// assert_eq!(SiblingPatchMergeOptions::new(32).leaf_slack_share, 0.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct SiblingPatchMergeOptions {
    /// The bond cap: a merged patch's largest bond dimension must be strictly
    /// below it. Positive.
    pub max_bond_dim: usize,
    /// The share of each input patch's own slack, `tau * sqrt(|P|) - rms *
    /// sqrt(|P|)`, spent on truncating that patch before any merge; in
    /// `[0, 1]`, default `0` (input patches are kept as given). Patches built
    /// without compression, for example exact polynomial embeddings, need a
    /// positive share to reach small bonds; the rest of the slack is left to
    /// the merges. When in doubt, use `0.5`.
    pub leaf_slack_share: f64,
}

impl SiblingPatchMergeOptions {
    /// The options with bond cap `max_bond_dim` and no leaf truncation.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_partitionedtreetn::adaptive_interpolation::SiblingPatchMergeOptions;
    ///
    /// assert_eq!(SiblingPatchMergeOptions::new(8).max_bond_dim, 8);
    /// ```
    pub fn new(max_bond_dim: usize) -> Self {
        Self {
            max_bond_dim,
            leaf_slack_share: 0.0,
        }
    }

    /// Set [`Self::leaf_slack_share`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_partitionedtreetn::adaptive_interpolation::SiblingPatchMergeOptions;
    ///
    /// let options = SiblingPatchMergeOptions::new(8).with_leaf_slack_share(0.25);
    /// assert_eq!(options.leaf_slack_share, 0.25);
    /// ```
    pub fn with_leaf_slack_share(mut self, share: f64) -> Self {
        self.leaf_slack_share = share;
        self
    }
}

/// Result of [`merge_sibling_patches`].
///
/// # Examples
///
/// See [`merge_sibling_patches`].
#[derive(Debug)]
#[non_exhaustive]
pub struct SiblingPatchMergeResult<V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    /// The merged partition. Zero regions are absent.
    pub partition: PartitionedTreeTN<V>,
    /// One error bound per final region, including zero regions absent from
    /// `partition`, in canonical order over the split paths in `patch_order`.
    /// Together these form a complete prefix-free cut and can be passed with
    /// `partition` to [`merge_sibling_patches`] unchanged for another merge.
    /// Each `rms` is the accounted input error plus measured truncations,
    /// without clamping to `tau`. A network region is certified when all its
    /// inputs were certified. An absent zero region is certified only when
    /// every input bound of this call was certified.
    pub patch_errors: Vec<PatchErrorBound>,
    /// The merges and the L2 error of the merged partition.
    pub merge: SiblingMergeReport,
    /// Input patches replaced by a truncation before merging (see
    /// [`SiblingPatchMergeOptions::leaf_slack_share`]).
    pub truncated_leaves: usize,
}

/// Merge complete groups of sibling patches of any patched network whose
/// per-patch L2 errors are known, without exceeding the RMS budget `tau`.
///
/// This is [`merge_siblings`] for patches that did not come from
/// [`patched_interpolate`](crate::adaptive_interpolation::patched_interpolate), for example piecewise
/// polynomial patches embedded as projected networks. The rule is the same:
/// a complete group of siblings along `patch_order` is replaced by its sum,
/// truncated toward the slack `tau * sqrt(|Q|) - sqrt(sum |P_i| rms_i^2)`, and
/// the merge is accepted when the merged largest bond dimension is strictly
/// below `max_bond_dim`. Merged regions join their parent's group, so merging
/// proceeds recursively toward the root. Every region of the result keeps
/// `||f - g_Q|| <= tau * sqrt(|Q|)`, so the global error stays at most
/// `tau * sqrt(N)` for `N` domain points, provided each input patch met its
/// own allowance. A patch whose `rms` exceeds `tau` is kept and blocks the
/// merges of its ancestors.
///
/// Choose `tau` from a target relative L2 error `rtol` and the norm of the
/// function as `tau = rtol * ||f|| / sqrt(N)`. Merges only spend what the
/// patches leave unused, so patches built well below `tau` merge further.
/// Pass the returned [`SiblingPatchMergeResult::patch_errors`] together with
/// its `partition` into a later call to chain merges using the accounted
/// per-region errors instead of assigning the whole previous budget to each.
///
/// # Arguments
///
/// * `partition` - The patches. Every network must carry all physical sites;
///   the domain size `N` is the product of their dimensions.
/// * `patch_errors` - One bound per patch of `partition`, plus one per zero
///   patch that is absent from it. Together they must form a prefix tree over
///   `patch_order` that covers the whole domain: one bound per region, no
///   region declared both as a patch and as a parent, and no region left
///   without a bound.
/// * `patch_order` - The split order: every projector fixes a prefix of it,
///   and every entry is a site of `partition` with that site's dimension.
/// * `tau` - The RMS error budget, finite and nonnegative.
/// * `center` - An existing node of the patch networks, the canonical center
///   of truncation.
/// * `options` - The bond cap of merged patches and the share of each patch's
///   slack spent truncating it before merging; see [`SiblingPatchMergeOptions`].
///
/// # Returns
///
/// The merged partition, its per-region error bounds (including absent zero
/// regions), and the merge report, whose `error` is the L2 error of the merged
/// partition assembled from the bounds and truncations.
///
/// # Errors
///
/// Returns [`PartitionedTreeTNError::DerivedRegion`] (wrapped in [`PatchedInterpolationError::Partition`]) when `partition` carries derived regions.
///
/// Returns [`PatchedInterpolationError::InvalidInput`] for a negative or
/// non-finite `tau` or `rms`, a zero cap, a `leaf_slack_share` outside
/// `[0, 1]`, an empty `patch_errors`, an all-zero input (no network fixes the
/// domain size), a patch without a bound or a bound duplicated, a domain whose
/// point count is not positive and finite, an index that is not a site of the
/// patches or that differs from it only in its dimension, or `patch_errors`
/// that do not form a prefix tree over `patch_order` covering the whole domain
/// (a region declared both as a patch and as its parents' zero children, or a
/// region with no bound at all);
/// [`PatchedInterpolationError::Partition`] for an unknown
/// `center` and for failures of the sum, truncation, or norm.
///
/// # Examples
///
/// ```
/// use tensor4all_core::ColMajorArray;
/// use tensor4all_partitionedtreetn::adaptive_interpolation::{
///     merge_sibling_patches, PatchErrorBound, SiblingPatchMergeOptions,
/// };
/// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
/// use tensor4all_treetn::TreeTN;
///
/// // A rank-one function on three binary sites, split into its two halves.
/// let core = |a: f64, b: f64| ColMajorArray::new(vec![a, b], vec![1, 2, 1]).unwrap();
/// let (tree, sites) =
///     TreeTN::from_chain_cores(vec![core(1.0, 2.0), core(3.0, 4.0), core(5.0, 6.0)])?;
/// let whole = SubDomainTreeTN::from_treetn(tree)?;
/// let mut halves = Vec::new();
/// let mut bounds = Vec::new();
/// for value in 0..2 {
///     let projector = Projector::from_pairs([(sites[0].clone(), value)])?;
///     halves.push(whole.project(&projector)?.ok_or("empty half")?);
///     bounds.push(PatchErrorBound::new(projector, 0.0).with_certified(true));
/// }
/// let partition = PartitionedTreeTN::from_subdomains(halves)?;
///
/// let options = SiblingPatchMergeOptions::new(4);
/// let merged = merge_sibling_patches(partition, bounds, &sites, 1e-10, &0, &options)?;
/// // The halves sum back to the rank-one whole, within the budget.
/// assert_eq!(merged.partition.len(), 1);
/// assert_eq!(merged.merge.merges.len(), 1);
/// assert_eq!(merged.merge.merges[0].max_bond_dim, 1);
/// let norm = merged.partition.norm()?;
/// assert!((norm - (5.0_f64 * 25.0 * 61.0).sqrt()).abs() < 1e-10);
/// // Reuse the accounted bounds when merging again under a tighter budget.
/// assert_eq!(merged.patch_errors.len(), 1);
/// assert!(merged.patch_errors[0].certified);
/// let chained = merge_sibling_patches(
///     merged.partition, merged.patch_errors, &sites, 1e-11, &0, &options,
/// )?;
/// assert_eq!(chained.partition.len(), 1);
/// assert!((chained.partition.norm()? - norm).abs() < 1e-10);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn merge_sibling_patches<V>(
    partition: PartitionedTreeTN<V>,
    patch_errors: Vec<PatchErrorBound>,
    patch_order: &[DynIndex],
    tau: f64,
    center: &V,
    options: &SiblingPatchMergeOptions,
) -> Result<SiblingPatchMergeResult<V>, PatchedInterpolationError>
where
    V: Clone + Hash + Eq + Ord + Debug + Send + Sync,
{
    merge_sibling_patches_impl(
        partition,
        patch_errors,
        patch_order,
        tau,
        center,
        options,
        None,
    )
}

/// Merge external patches on caller-owned scheduler lanes.
///
/// This has the same inputs, error contract, and result as
/// [`merge_sibling_patches`]. It distributes independent leaf truncations
/// across the lanes, then distributes complete sibling groups at each depth
/// while keeping the level order and each level's canonical patch order.
///
/// When every lane uses a serial CPU engine of the same kind, the partition,
/// per-patch error bounds, merge report, and `truncated_leaves` match the
/// serial entry bit for bit across lane counts.
///
/// # Arguments
///
/// * `lanes` - Caller-owned scheduler lanes. Each leaf truncation and sibling
///   merge uses the explicit session of the lane that runs it.
/// * `partition` - Non-derived partition containing the nonzero patches. Its
///   networks must share one tree topology and site-index placement.
/// * `patch_errors` - One finite, nonnegative RMS error bound for each patch
///   and each zero region needed to cover the domain. Bounds use the full
///   projector and site identities in `partition` and `patch_order`.
/// * `patch_order` - The ordered physical site indices whose prefixes identify
///   the patch regions. Each listed index must match the patches' full site
///   identity, including its dimension.
/// * `tau` - Finite, nonnegative RMS error allowance for the complete domain.
/// * `center` - Existing node name shared by the patch trees, used as the
///   canonical center for truncation.
/// * `options` - Positive maximum bond dimension and a leaf-slack share in
///   `[0, 1]`; zero (the default) keeps input patches unchanged before merge.
///
/// # Returns
///
/// The same merged partition, error bounds, and report as
/// [`merge_sibling_patches`], collected in canonical order.
///
/// # Errors
///
/// Returns [`PatchedInterpolationError::InvalidInput`] for an invalid
/// tolerance, bond cap, slack share, patch bound, site, or incomplete patch
/// cover; [`PatchedInterpolationError::Partition`] wrapping
/// [`PartitionedTreeTNError::DerivedRegion`],
/// [`PartitionedTreeTNError::InvalidCenter`], or a TreeTN/partition failure
/// from truncation, summing, or result assembly; or
/// [`PatchedInterpolationError::FanOut`] if the lane executor fails.
///
/// # Examples
///
/// ```
/// use tensor4all_core::ColMajorArray;
/// use tensor4all_partitionedtreetn::adaptive_interpolation::{
///     merge_sibling_patches_on_lanes, PatchErrorBound, SiblingPatchMergeOptions,
/// };
/// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
/// use tensor4all_treetn::TreeTN;
/// use hataori_tenferro::TenferroLanes;
/// use tenferro_cpu::CpuEngine;
///
/// let core = |a: f64, b: f64| ColMajorArray::new(vec![a, b], vec![1, 2, 1]).unwrap();
/// let (tree, sites) = TreeTN::from_chain_cores(vec![
///     core(1.0, 2.0),
///     core(3.0, 4.0),
///     core(5.0, 6.0),
/// ])?;
/// let whole = SubDomainTreeTN::from_treetn(tree)?;
/// let mut patches = Vec::new();
/// let mut bounds = Vec::new();
/// for first in 0..2 {
///     for second in 0..2 {
///         let projector = Projector::from_pairs([
///             (sites[0].clone(), first),
///             (sites[1].clone(), second),
///         ])?;
///         patches.push(whole.project(&projector)?.ok_or("empty patch")?);
///         bounds.push(PatchErrorBound::new(projector, 0.0).with_certified(true));
///     }
/// }
/// let partition = PartitionedTreeTN::from_subdomains(patches)?;
/// let options = SiblingPatchMergeOptions::new(4);
/// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
/// let merged = merge_sibling_patches_on_lanes(
///     &mut lanes,
///     partition,
///     bounds,
///     &sites,
///     1e-10,
///     &0,
///     &options,
/// )?;
/// assert_eq!(merged.partition.len(), 1);
/// assert_eq!(merged.merge.merges.len(), 3);
/// assert!(merged.patch_errors[0].certified);
/// assert!((merged.partition.norm()? - (5.0_f64 * 25.0 * 61.0).sqrt()).abs() < 1e-10);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn merge_sibling_patches_on_lanes<V>(
    lanes: &mut TenferroLanes,
    partition: PartitionedTreeTN<V>,
    patch_errors: Vec<PatchErrorBound>,
    patch_order: &[DynIndex],
    tau: f64,
    center: &V,
    options: &SiblingPatchMergeOptions,
) -> Result<SiblingPatchMergeResult<V>, PatchedInterpolationError>
where
    V: Clone + Hash + Eq + Ord + Debug + Send + Sync,
{
    merge_sibling_patches_impl(
        partition,
        patch_errors,
        patch_order,
        tau,
        center,
        options,
        Some(lanes),
    )
}

struct LeafTruncationJob<V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    bound: PatchErrorBound,
    network: Option<SubDomainTreeTN<V>>,
    patch_points: f64,
    slack: f64,
}

fn merge_sibling_patches_impl<V>(
    partition: PartitionedTreeTN<V>,
    patch_errors: Vec<PatchErrorBound>,
    patch_order: &[DynIndex],
    tau: f64,
    center: &V,
    options: &SiblingPatchMergeOptions,
    mut lanes: Option<&mut TenferroLanes>,
) -> Result<SiblingPatchMergeResult<V>, PatchedInterpolationError>
where
    V: Clone + Hash + Eq + Ord + Debug + Send + Sync,
{
    if !(tau.is_finite() && tau >= 0.0) {
        return Err(invalid(format!(
            "tau must be finite and nonnegative, got {tau}"
        )));
    }
    let SiblingPatchMergeOptions {
        max_bond_dim,
        leaf_slack_share,
    } = *options;
    if max_bond_dim == 0 {
        return Err(invalid("max_bond_dim must be positive"));
    }
    if !(0.0..=1.0).contains(&leaf_slack_share) {
        return Err(invalid(format!(
            "leaf_slack_share must be in [0, 1], got {leaf_slack_share}"
        )));
    }
    if patch_errors.is_empty() {
        return Err(invalid("patch_errors must contain at least one patch"));
    }
    crate::partitioned_tree_tn::ensure_no_derived_regions(partition.derived_regions())?;
    let template = partition.values().next().ok_or_else(|| {
        invalid("the partition has no network to fix the domain size; an all-zero input has nothing to merge")
    })?;
    if template.data().node_index(center).is_none() {
        return Err(PartitionedTreeTNError::InvalidCenter.into());
    }
    let network = template.site_index_network();
    let (mut domain_points, mut site_count) = (1.0_f64, 0_usize);
    for site in network
        .node_names()
        .into_iter()
        .filter_map(|node| network.site_space(node))
        .flat_map(|space| space.iter())
    {
        domain_points *= site.dim as f64;
        site_count += 1;
    }
    // As in the driver's `ErrorNorm::L2`: every point count below divides this
    // product, so a `0` or an `inf` here turns the per-patch error weights into
    // NaN while the terms stay within tolerance.
    if !(domain_points.is_finite() && domain_points > 0.0) {
        return Err(invalid(format!(
            "the domain's point count is {domain_points} (a product of {site_count} site \
             dimensions); merging needs a positive, finite count for its error weights"
        )));
    }

    // Index equality ignores `dim` (`Index::eq` compares id, tags, and plev), so
    // a clone that differs only in its dimension passes every identity check
    // while it changes the point count of a patch and the number of children the
    // coverage check visits.
    let mut physical_sites: HashMap<DynIndex, usize> = HashMap::new();
    for domain in partition.values() {
        for (site, _) in domain.projector().iter() {
            physical_sites.insert(site.clone(), site.dim);
        }
        let network = domain.site_index_network();
        for node in network.node_names() {
            for site in network
                .site_space(node)
                .into_iter()
                .flat_map(|space| space.iter())
            {
                physical_sites.insert(site.clone(), site.dim);
            }
        }
    }
    for site in patch_order {
        check_site(&physical_sites, site)?;
    }

    let mut patches: HashMap<Projector, SubDomainTreeTN<V>> = partition.into_iter().collect();
    let mut jobs = Vec::with_capacity(patch_errors.len());
    for bound in patch_errors {
        if !(bound.rms.is_finite() && bound.rms >= 0.0) {
            return Err(invalid(format!(
                "the patch {:?} has a negative or non-finite rms {}",
                bound.projector, bound.rms
            )));
        }
        for (site, _) in bound.projector.iter() {
            check_site(&physical_sites, site)?;
        }
        let fixed: f64 = bound
            .projector
            .iter()
            .map(|(index, _)| index.dim as f64)
            .product();
        let patch_points = domain_points / fixed;
        let slack = leaf_slack_share * (tau - bound.rms) * patch_points.sqrt();
        let network = patches.remove(&bound.projector);
        jobs.push(LeafTruncationJob {
            bound,
            network,
            patch_points,
            slack,
        });
    }
    if !patches.is_empty() {
        return Err(invalid(
            "the partition has patches without a PatchErrorBound",
        ));
    }

    let completed = if let Some(lanes) = lanes.as_deref_mut() {
        let (dispatch_jobs, dispatch_order) = reorder_for_lpt(lanes.lane_count(), jobs, |job| {
            job.network
                .as_ref()
                .map_or(WorkCost::ZERO, WorkCost::of_subdomain)
        });
        let raw_completed = match map_in_lanes(lanes, dispatch_jobs, |job, lane| {
            tensor4all_tensorbackend::with_lane_scope(|| {
                let mut session = Session::new(lane);
                Ok::<_, String>(finish_leaf_job(job, center, tau, Some(&mut session)))
            })
        }) {
            Ok(completed) => {
                restore_canonical_order_with_err(dispatch_order, completed, |message| {
                    PatchedInterpolationError::FanOut { message }
                })?
            }
            Err(MapInError::Callback(error)) => {
                return Err(PatchedInterpolationError::FanOut {
                    message: format!("a leaf truncation lane callback failed: {error}"),
                });
            }
            Err(error) => {
                return Err(PatchedInterpolationError::FanOut {
                    message: format!("the leaf truncation lane executor failed: {error}"),
                });
            }
        };
        raw_completed
            .into_iter()
            .map(|res| {
                res.map_err(|error| PatchedInterpolationError::FanOut {
                    message: format!("a leaf truncation lane callback failed: {error}"),
                })
            })
            .collect::<Result<Vec<_>, _>>()?
    } else {
        jobs.into_iter()
            .map(|job| finish_leaf_job(job, center, tau, None))
            .collect::<Result<Vec<_>, _>>()?
    };
    let mut leaves = BTreeMap::new();
    let mut truncated_leaves = 0;
    for (leaf, truncated) in completed {
        if truncated {
            truncated_leaves += 1;
        }
        insert_leaf(&mut leaves, leaf, patch_order)?;
    }
    let all_certified = leaves.values().all(|leaf| leaf.term.certified);
    let (leaves, merge) = match lanes {
        Some(lanes) => merge_leaves_on_lanes(
            leaves,
            patch_order,
            center,
            MergeConfig {
                tau,
                cap: max_bond_dim,
                domain_points,
                initial_error: None,
            },
            lanes,
        )?,
        None => merge_leaves(
            leaves,
            patch_order,
            center,
            MergeConfig {
                tau,
                cap: max_bond_dim,
                domain_points,
                initial_error: None,
            },
        )?,
    };
    let patch_errors = leaves
        .iter()
        .map(|leaf| PatchErrorBound {
            projector: leaf.projector.clone(),
            rms: leaf.term.rms,
            certified: if leaf.network.is_some() {
                leaf.term.certified
            } else {
                all_certified
            },
        })
        .collect();
    Ok(SiblingPatchMergeResult {
        partition: partition_from_leaves(leaves)?,
        patch_errors,
        merge,
        truncated_leaves,
    })
}

fn finish_leaf_job<V>(
    job: LeafTruncationJob<V>,
    center: &V,
    tau: f64,
    mut session: Option<&mut Session<'_>>,
) -> Result<(Leaf<V>, bool), PatchedInterpolationError>
where
    V: Clone + Hash + Eq + Ord + Debug + Send + Sync,
{
    let LeafTruncationJob {
        bound,
        mut network,
        patch_points,
        slack,
    } = job;
    // Optional truncation spends only this patch's share of its own slack.
    // Its measured residual is added to the patch's original error bound.
    let mut rms = bound.rms;
    let mut truncated = false;
    if let Some(source) = network
        .as_ref()
        .filter(|_| slack > 0.0 && slack.is_finite())
    {
        let (candidate, residual) = match session.as_deref_mut() {
            Some(session) => truncate_toward_allowance_on_session(source, center, slack, session)?,
            None => truncate_toward_allowance(source, center, slack)?,
        };
        if residual > 0.0 {
            rms += residual / patch_points.sqrt();
            network = Some(candidate);
            truncated = true;
        }
    }
    let audited = bound.certified.then_some(AuditedTerm {
        rms,
        variance_rms: rms,
        mean_square_rel_std_error: 0.0,
    });
    let term = Term {
        patch_points,
        rms,
        certified: bound.certified,
        audited,
        within_tolerance: bound.rms <= tau,
    };
    let log_norm = match &network {
        Some(network) => {
            let mut data = network.data().clone();
            match session {
                Some(session) => data
                    .log_norm_on_session(session)
                    .ok()
                    .filter(|value| !value.is_nan()),
                None => data.log_norm().ok().filter(|value| !value.is_nan()),
            }
        }
        None => Some(f64::NEG_INFINITY),
    };
    let leaf = Leaf {
        projector: bound.projector,
        network,
        term,
        log_norm,
    };
    Ok((leaf, truncated))
}

/// The physical dimension of `site`, rejecting an index that only differs from
/// it in its dimension: index equality ignores `dim` (`Index::eq` compares id,
/// tags, and plev), so such an alias would pass every identity check.
fn check_site(
    physical_sites: &HashMap<DynIndex, usize>,
    site: &DynIndex,
) -> Result<(), PatchedInterpolationError> {
    match physical_sites.get(site) {
        Some(&dim) if dim == site.dim => Ok(()),
        Some(&dim) => Err(invalid(format!(
            "the index {site:?} has dimension {}, but the patch network's site has dimension \
             {dim}",
            site.dim
        ))),
        None => Err(invalid(format!(
            "the index {site:?} is not a site of the patches"
        ))),
    }
}
