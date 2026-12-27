//! Sum of many partitions in one call, with a [`GroupSum`] per projector key
//! (#1874).

use std::borrow::Cow;
use std::fmt::Debug;
use std::hash::Hash;

use hataori_tenferro::TenferroLanes;
use rustc_hash::FxHashMap;
use tensor4all_core::DynIndex;
use tensor4all_treetn::TruncationOptions;

use super::lanes_add::{
    clip_keys_to_coverage, ensure_item_sites_projected, operand_site_positions,
};
use super::lanes_map::run_in_lanes_lpt;
use super::{
    ensure_center, ensure_no_derived_regions, ensure_refinement_within, ensure_same_dtype,
    ensure_same_topology, ensure_same_tree_structure, group_patch_keys, has_overlapping_pair,
    intersect_coverages, validate_group_sum_options, validate_truncation_options, GroupSum,
    PartitionedTreeTN, AUTOMATIC_REFINEMENT_LIMIT, DEFAULT_GROUP_SUM_LIMIT_BYTES,
};
use crate::error::{PartitionedTreeTNError, Result};
use crate::lpt::{PartitionCostLookup, WorkCost};
use crate::projector::Projector;
use crate::subdomain_tree_tn::implicit_identity::ensure_explicit_tensors_admitted;
use crate::subdomain_tree_tn::SubDomainTreeTN;

const SUM: &str = "sum";
const SUM_ON_LANES: &str = "sum_on_lanes";

/// Options of [`PartitionedTreeTN::sum`] and
/// [`PartitionedTreeTN::sum_on_lanes`]: how the patches that several terms hold
/// under one projector key are summed and truncated.
///
/// The default is [`GroupSum::Exact`] with
/// [`SumEngine::Binary`](crate::SumEngine::Binary), the default truncation
/// policy without a bond cap, and [`DEFAULT_GROUP_SUM_LIMIT_BYTES`].
///
/// # Examples
///
/// ```
/// use tensor4all_partitionedtreetn::{
///     ApproximateGroupSum, GroupSum, PairwiseSumOrder, PartitionedSumOptions,
/// };
/// use tensor4all_treetn::TruncationOptions;
///
/// // Keys held by up to four terms are summed exactly, the others by a fit.
/// let options = PartitionedSumOptions {
///     truncation: TruncationOptions::default().with_max_bond_dim(64),
///     group_sum: GroupSum::exact_up_to(
///         4,
///         ApproximateGroupSum::fit_with_pairwise_seed(PairwiseSumOrder::Balanced),
///     ),
///     ..PartitionedSumOptions::default()
/// };
/// assert_eq!(options.truncation.max_bond_dim(), Some(64));
/// ```
#[derive(Debug, Clone, Copy)]
pub struct PartitionedSumOptions {
    /// Truncation of every key held by two or more terms: once, after the sum,
    /// under [`GroupSum::Exact`]; as the cutoff and bond cap of the pairwise
    /// adds and of the fit under an approximate [`GroupSum`], which requires a
    /// relative SVD policy.
    pub truncation: TruncationOptions,
    /// How the patches of one key are summed, chosen for each key by the
    /// number of terms that hold it. Defaults to
    /// [`GroupSum::Exact(SumEngine::Binary)`](GroupSum::Exact).
    pub group_sum: GroupSum,
    /// Largest estimated size, in bytes, of the sum of one key, as
    /// [`PartitionedContractionOptions::group_sum_limit_bytes`](crate::PartitionedContractionOptions::group_sum_limit_bytes)
    /// bounds the sum of one output projector. `usize::MAX` disables the
    /// check. Defaults to [`DEFAULT_GROUP_SUM_LIMIT_BYTES`] (4 GiB).
    pub group_sum_limit_bytes: usize,
}

impl Default for PartitionedSumOptions {
    fn default() -> Self {
        Self {
            truncation: TruncationOptions::default(),
            group_sum: GroupSum::default(),
            group_sum_limit_bytes: DEFAULT_GROUP_SUM_LIMIT_BYTES,
        }
    }
}

/// One key of the result with the stored patch of each term that covers it, in
/// term order. A stored patch still has to be projected when its own projector
/// is coarser than `key`.
struct KeyTerms<'a, V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    key: Projector,
    patches: Vec<&'a SubDomainTreeTN<V>>,
}

impl<'a, V> KeyTerms<'a, V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    /// The patches restricted to the key, projecting with `project` only the
    /// ones whose projector differs from it.
    fn restricted(
        &self,
        mut project: impl FnMut(&SubDomainTreeTN<V>, &Projector) -> Result<Option<SubDomainTreeTN<V>>>,
    ) -> Result<Vec<Cow<'a, SubDomainTreeTN<V>>>> {
        let mut restricted = Vec::with_capacity(self.patches.len());
        for &patch in &self.patches {
            if patch.projector() == &self.key {
                restricted.push(Cow::Borrowed(patch));
            } else if let Some(projected) = project(patch, &self.key)? {
                restricted.push(Cow::Owned(projected));
            }
        }
        Ok(restricted)
    }
}

/// The patch of a key that a single term holds, unchanged; `None` when several
/// terms hold it.
fn single_patch<V>(
    patches: &[Cow<'_, SubDomainTreeTN<V>>],
    operation: &'static str,
) -> Result<Option<SubDomainTreeTN<V>>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let [single] = patches else {
        return Ok(None);
    };
    if single.has_implicit_identity_nodes() {
        ensure_explicit_tensors_admitted(single, operation)?;
    }
    Ok(Some(SubDomainTreeTN::clone(single)))
}

impl<V> PartitionedTreeTN<V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    /// Sum any number of partitions in one call.
    ///
    /// The patches that several terms hold under one projector key form a
    /// group. Each group is summed from all its patches at once, by the
    /// [`GroupSum`] of `options`, and truncated towards `center` with
    /// `options.truncation`. A key held by one term is copied unchanged,
    /// without truncation, as in [`Self::add_truncated`].
    ///
    /// Compared with the two-term methods: a chain of [`Self::add_truncated`]
    /// truncates a key again after each term, and a chain of [`Self::add`]
    /// builds every sum exactly whatever its number of terms. With
    /// [`GroupSum::exact_up_to`] this method sums the keys of few terms exactly
    /// and bounds the others by an approximate sum. The cutoff of
    /// `options.truncation` does not bound the error of the result, as
    /// described for [`Self::add_truncated`].
    ///
    /// # Different patch layouts and coverage
    ///
    /// When a key of one term overlaps a different key of another, all terms are
    /// first refined onto their [`Self::common_refinement`], as in
    /// [`Self::add`]. The result carries the intersection of the
    /// [`Self::coverage`] of all terms (`None` acts as the whole domain), and
    /// patches are restricted to it.
    ///
    /// # Implicit-identity patches
    ///
    /// A group of patches with implicit-identity nodes is summed exactly and
    /// then truncated, whatever the [`GroupSum`].
    ///
    /// # Arguments
    ///
    /// * `terms` - Partitions to add; at least one.
    /// * `center` - Node of the shared topology that the truncations and the
    ///   fit work towards.
    /// * `options` - Group sum, truncation and size limit of the keys held by
    ///   two or more terms.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::InvalidOptions`] for an invalid
    /// truncation option, or an absolute SVD policy with a `group_sum` other
    /// than [`GroupSum::Exact`], before any other check;
    /// [`PartitionedTreeTNError::Empty`] when `terms` or one of its partitions
    /// is empty;
    /// [`PartitionedTreeTNError::DerivedRegion`] when a term carries derived
    /// regions; [`PartitionedTreeTNError::TopologyMismatch`],
    /// [`PartitionedTreeTNError::SiteIndexMismatch`] or
    /// [`PartitionedTreeTNError::DTypeMismatch`] when two terms differ in
    /// structure or scalar type; [`PartitionedTreeTNError::InvalidCenter`] when
    /// `center` is not a node; [`PartitionedTreeTNError::OverlappingProjectors`]
    /// for a term whose own stored layout is invalid;
    /// [`PartitionedTreeTNError::RefinementTooLarge`] when the common refinement
    /// has more than [`AUTOMATIC_REFINEMENT_LIMIT`] atoms;
    /// [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when one key
    /// mixes implicit-identity and full patches or an explicit tensor is
    /// non-admitted; [`PartitionedTreeTNError::GroupSumLimit`] when the
    /// estimated sum of one key exceeds `options.group_sum_limit_bytes`, before
    /// any sum is built; or [`PartitionedTreeTNError::TreeTN`] when a sum or a
    /// truncation fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{
    ///     PartitionedSumOptions, PartitionedTreeTN, Projector, SubDomainTreeTN,
    /// };
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let patch = |values: Vec<f64>, coordinate: usize|
    ///     -> Result<_, Box<dyn std::error::Error>> {
    ///     let tree = TreeTN::from_tensors(
    ///         vec![IdxTensor::from_dense(vec![site.clone()], values)?],
    ///         vec![0usize],
    ///     )?;
    ///     Ok(SubDomainTreeTN::new(
    ///         tree,
    ///         Projector::from_pairs([(site.clone(), coordinate)])?,
    ///     )?)
    /// };
    /// let first = PartitionedTreeTN::from_subdomains(vec![
    ///     patch(vec![1.0, 0.0], 0)?,
    ///     patch(vec![0.0, 2.0], 1)?,
    /// ])?;
    /// let second = PartitionedTreeTN::from_subdomain(patch(vec![10.0, 0.0], 0)?)?;
    /// let third = PartitionedTreeTN::from_subdomain(patch(vec![100.0, 0.0], 0)?)?;
    ///
    /// let sum = PartitionedTreeTN::sum(
    ///     &[&first, &second, &third],
    ///     &0,
    ///     &PartitionedSumOptions::default(),
    /// )?;
    /// assert_eq!(sum.len(), 2);
    /// assert_eq!(sum.to_treetn()?.to_dense()?.to_vec::<f64>()?, vec![111.0, 2.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn sum(terms: &[&Self], center: &V, options: &PartitionedSumOptions) -> Result<Self> {
        Self::sum_with(terms, center, options, AUTOMATIC_REFINEMENT_LIMIT)
    }

    /// Sum any number of partitions in one call, on caller-owned scheduler
    /// lanes.
    ///
    /// This is the lanes counterpart of [`Self::sum`], with the same
    /// validation, refinement, coverage and group sums. The keys are
    /// distributed over `lanes`; every lane projects, sums and truncates the
    /// patches of its keys on its explicit session. Results are bit-identical
    /// across lane counts and agree with [`Self::sum`] up to rounding.
    ///
    /// Each lane checks a key against `options.group_sum_limit_bytes` just
    /// before it sums that key. When a key is refused, sums of other keys may
    /// already have been built, unlike in [`Self::sum`].
    ///
    /// Patches that must be projected, for a refinement or a coverage, need
    /// dense storage, as in [`Self::add_on_lanes`].
    ///
    /// # Arguments
    ///
    /// * `terms`, `center`, `options` - As in [`Self::sum`].
    /// * `item_sites` - `None` for one lane item per key, or a subset of the
    ///   sites projected by every key, whose equal coordinates group keys into
    ///   one item, as in [`Self::add_on_lanes`]. It does not change the result.
    /// * `lanes` - Caller-owned lane executor (`TenferroLanes`).
    ///
    /// # Errors
    ///
    /// Returns the errors documented by [`Self::sum`],
    /// [`PartitionedTreeTNError::InvalidItemSites`] when `item_sites` names a
    /// site outside the layout or not projected by every key,
    /// [`PartitionedTreeTNError::SiteIndexMismatch`] when it names a site with
    /// another dimension, [`PartitionedTreeTNError::TensorStorage`] or
    /// [`PartitionedTreeTNError::TensorConstruction`] when a patch cannot be
    /// projected on a session, or [`PartitionedTreeTNError::LaneFanOut`] when
    /// the lane executor fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use hataori_tenferro::TenferroLanes;
    /// use tenferro_cpu::CpuEngine;
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{
    ///     PartitionedSumOptions, PartitionedTreeTN, Projector, SubDomainTreeTN,
    /// };
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![site.clone()], vec![1.0_f64, 2.0])?],
    ///     vec![0usize],
    /// )?;
    /// let term = PartitionedTreeTN::from_subdomains(vec![
    ///     SubDomainTreeTN::new(tree.clone(), Projector::from_pairs([(site.clone(), 0)])?)?,
    ///     SubDomainTreeTN::new(tree, Projector::from_pairs([(site, 1)])?)?,
    /// ])?;
    /// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
    ///
    /// let sum = PartitionedTreeTN::sum_on_lanes(
    ///     &[&term, &term, &term],
    ///     &0,
    ///     &PartitionedSumOptions::default(),
    ///     None,
    ///     &mut lanes,
    /// )?;
    /// assert_eq!(sum.to_treetn()?.to_dense()?.to_vec::<f64>()?, vec![3.0, 6.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn sum_on_lanes(
        terms: &[&Self],
        center: &V,
        options: &PartitionedSumOptions,
        item_sites: Option<&[DynIndex]>,
        lanes: &mut TenferroLanes,
    ) -> Result<Self> {
        let PartitionedSumOptions {
            truncation,
            group_sum,
            group_sum_limit_bytes,
        } = *options;
        validate_sum_operands(terms, center, options, SUM_ON_LANES)?;
        let layout = Self::sum_layout(terms, AUTOMATIC_REFINEMENT_LIMIT)?;
        let site_positions = operand_site_positions(terms)?;
        if let Some(sites) = item_sites {
            ensure_item_sites_projected(&site_positions, &layout, sites)?;
        }
        let coverage = coverage_of_sum(terms);
        let keys = clip_keys_to_coverage(layout, coverage.as_deref());
        let mut key_terms: FxHashMap<Projector, KeyTerms<'_, V>> = terms_of_keys(terms, &keys)
            .into_iter()
            .map(|group| (group.key.clone(), group))
            .collect();
        let items: Vec<Vec<KeyTerms<'_, V>>> = group_patch_keys(&site_positions, keys, item_sites)?
            .into_iter()
            .map(|keys| {
                keys.iter()
                    .filter_map(|key| key_terms.remove(key))
                    .collect()
            })
            .collect();

        let summed = run_in_lanes_lpt(
            lanes,
            items,
            |item| {
                WorkCost::sum_subdomains(
                    item.iter().flat_map(|group| group.patches.iter().copied()),
                )
            },
            |item, session| {
                let mut summed = Vec::with_capacity(item.len());
                for group in item {
                    let patches =
                        group.restricted(|patch, key| patch.project_on_session(key, session))?;
                    if let Some(single) = single_patch(&patches, SUM_ON_LANES)? {
                        summed.push((group.key, single));
                        continue;
                    }
                    let patches: Vec<_> = patches.iter().map(Cow::as_ref).collect();
                    SubDomainTreeTN::ensure_group_sum_within(
                        &patches,
                        group_sum,
                        truncation,
                        group_sum_limit_bytes,
                        SUM_ON_LANES,
                    )?;
                    let sum = SubDomainTreeTN::sum_group_checked_on_session(
                        &patches,
                        center,
                        group_sum,
                        truncation,
                        SUM_ON_LANES,
                        session,
                    )?;
                    summed.push((group.key, sum));
                }
                Ok(summed)
            },
        )?
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
        Ok(Self::from_summed_keys(
            terms,
            summed.into_iter().flatten().collect(),
            coverage,
        ))
    }

    /// Body of [`Self::sum`], refining different layouts onto at most `limit`
    /// atoms.
    pub(super) fn sum_with(
        terms: &[&Self],
        center: &V,
        options: &PartitionedSumOptions,
        limit: usize,
    ) -> Result<Self> {
        let PartitionedSumOptions {
            truncation,
            group_sum,
            group_sum_limit_bytes,
        } = *options;
        validate_sum_operands(terms, center, options, SUM)?;
        let coverage = coverage_of_sum(terms);
        let keys = clip_keys_to_coverage(Self::sum_layout(terms, limit)?, coverage.as_deref());

        // Check every key against the limit before building any sum, so a
        // refused key costs no sum or truncation of the keys before it.
        let mut groups = Vec::with_capacity(keys.len());
        for group in terms_of_keys(terms, &keys) {
            let patches = group.restricted(|patch, key| patch.project(key))?;
            SubDomainTreeTN::ensure_group_sum_within(
                &patches.iter().map(Cow::as_ref).collect::<Vec<_>>(),
                group_sum,
                truncation,
                group_sum_limit_bytes,
                SUM,
            )?;
            groups.push((group.key, patches));
        }

        let mut data = FxHashMap::with_capacity_and_hasher(groups.len(), Default::default());
        for (key, patches) in groups {
            let sum = match single_patch(&patches, SUM)? {
                Some(single) => single,
                None => SubDomainTreeTN::sum_group_checked(
                    &patches.iter().map(Cow::as_ref).collect::<Vec<_>>(),
                    center,
                    group_sum,
                    truncation,
                    SUM,
                )?,
            };
            data.insert(key, sum);
        }
        Ok(Self::from_summed_keys(terms, data, coverage))
    }

    /// The patch layout of the sum of `terms` before coverage clipping: the
    /// distinct keys of all terms when they are pairwise disjoint, else their
    /// common refinement, of at most `limit` atoms. In canonical order.
    fn sum_layout(terms: &[&Self], limit: usize) -> Result<Vec<Projector>> {
        let mut keys: Vec<Projector> = terms
            .iter()
            .flat_map(|term| term.data.keys().cloned())
            .collect();
        keys.sort_by(Projector::canonical_cmp);
        keys.dedup();
        if !has_overlapping_pair(&keys.iter().collect::<Vec<_>>(), false) {
            return Ok(keys);
        }
        let atoms = Self::common_refinement(terms)?;
        ensure_refinement_within(atoms.len(), limit)?;
        Ok(atoms)
    }

    fn from_summed_keys(
        terms: &[&Self],
        data: FxHashMap<Projector, SubDomainTreeTN<V>>,
        coverage: Option<Vec<Projector>>,
    ) -> Self {
        Self {
            data,
            coverage,
            derived_regions: Vec::new(),
            site_indices: terms.first().and_then(|term| term.site_indices.clone()),
        }
    }
}

/// Check the options and that the terms can be added: the checks of
/// [`PartitionedTreeTN::add_truncated`], with every term compared to the first.
fn validate_sum_operands<V>(
    terms: &[&PartitionedTreeTN<V>],
    center: &V,
    options: &PartitionedSumOptions,
    operation: &'static str,
) -> Result<()>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    validate_truncation_options(&options.truncation)?;
    validate_group_sum_options(options.group_sum, options.truncation, operation)?;
    let mut templates = Vec::with_capacity(terms.len());
    for term in terms {
        term.validate_contents()?;
        ensure_no_derived_regions(term.derived_regions())?;
        templates.push(
            term.data
                .values()
                .next()
                .ok_or(PartitionedTreeTNError::Empty)?,
        );
    }
    let (first, rest) = templates
        .split_first()
        .ok_or(PartitionedTreeTNError::Empty)?;
    // The tensors of an implicit-identity patch do not carry every site, so
    // the sites are compared per key, among the patches that are summed.
    let any_implicit = terms
        .iter()
        .any(|term| term.has_implicit_identity_patches());
    let dtype = first.scalar_kind()?;
    for template in rest {
        if any_implicit {
            ensure_same_topology(first.data(), template.data())?;
        } else {
            ensure_same_tree_structure(first.data(), template.data())?;
        }
        ensure_same_dtype(dtype, template.scalar_kind()?)?;
    }
    ensure_center(first.data(), center)
}

/// The intersection of the coverages of all terms.
fn coverage_of_sum<V>(terms: &[&PartitionedTreeTN<V>]) -> Option<Vec<Projector>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    terms.iter().fold(None, |coverage, term| {
        intersect_coverages(coverage.as_deref(), term.coverage())
    })
}

/// The stored patches that cover each key of `keys`, a layout that refines the
/// layouts of `terms`: at most one per term, in term order.
fn terms_of_keys<'a, V>(
    terms: &[&'a PartitionedTreeTN<V>],
    keys: &[Projector],
) -> Vec<KeyTerms<'a, V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let lookups: Vec<_> = terms
        .iter()
        .map(|term| {
            let needs_index = keys.iter().any(|key| !term.data.contains_key(key));
            PartitionCostLookup::new(&term.data, needs_index)
        })
        .collect();
    keys.iter()
        .map(|key| KeyTerms {
            key: key.clone(),
            patches: lookups
                .iter()
                .filter_map(|lookup| lookup.patch_of(key))
                .collect(),
        })
        .collect()
}
