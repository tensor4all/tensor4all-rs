//! Per-patch distances between two sets of borrowed patches (#1720), and the
//! pairing they share with [`PartitionedTreeTN::patch_distances`].
//!
//! [`pair_patches`] decides which patch of one side meets which patch of the
//! other, and in what order; [`patch_pair_distances`] evaluates the pairs
//! serially and `lanes_patch_distances.rs` evaluates them on lanes.
//!
//! [`PartitionedTreeTN::patch_distances`]: crate::PartitionedTreeTN::patch_distances

use std::fmt::Debug;
use std::hash::Hash;

use rustc_hash::{FxHashMap, FxHashSet};
use tensor4all_core::AnyScalar;

use super::{sort_entries, validate_candidate_set};
use crate::error::{PartitionedTreeTNError, Result};
use crate::lpt::WorkCost;
use crate::projector::index::sets_overlap;
use crate::projector::Projector;
use crate::subdomain_tree_tn::{ensure_same_dtype, ensure_same_tree_structure, SubDomainTreeTN};

/// What [`patch_distances_borrowed`] does with a [`Projector`] key that only
/// one of the two sides holds.
///
/// Keys held by both sides are treated alike: they contribute `‖A_p − B_p‖`.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{
///     patch_distances_borrowed, KeySet, PartitionedTreeTN, Projector, SubDomainTreeTN,
/// };
/// use tensor4all_treetn::TreeTN;
///
/// let site = DynIndex::new_dyn(2);
/// let tree = TreeTN::from_tensors(
///     vec![IdxTensor::from_dense(vec![site.clone()], vec![3.0_f64, 4.0])?],
///     vec![0usize],
/// )?;
/// let p0 = Projector::from_pairs([(site.clone(), 0)])?;
/// let p1 = Projector::from_pairs([(site, 1)])?;
/// let both = PartitionedTreeTN::from_subdomains(vec![
///     SubDomainTreeTN::new(tree.clone(), p0.clone())?,
///     SubDomainTreeTN::new(tree, p1.clone())?,
/// ])?;
/// let only_p0 = || both.iter().filter(|(key, _)| **key == p0);
///
/// // Only one side holds `p1`: an error under `Identical`, the norm of that
/// // patch under `Union`.
/// assert!(patch_distances_borrowed(both.iter(), only_p0(), KeySet::Identical).is_err());
/// let distances = patch_distances_borrowed(both.iter(), only_p0(), KeySet::Union)?;
/// assert_eq!(distances[1].0, p1);
/// assert!((distances[1].1 - 4.0).abs() < 1.0e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeySet {
    /// Both sides must hold the same keys; any other key is a
    /// [`PartitionedTreeTNError::LayoutMismatch`]. This is the rule of
    /// [`PartitionedTreeTN::patch_distances`](crate::PartitionedTreeTN::patch_distances).
    Identical,
    /// The sides may hold different keys. A key held by one side only
    /// contributes the norm of the patch that is present: the absent patch is
    /// read as an explicit zero, for this comparison only.
    ///
    /// Use it when a missing patch means a zero patch, for example because it
    /// was dropped as negligible. A borrowed patch carries no coverage and no
    /// derived regions, so a patch that is missing because it was never
    /// computed cannot be told apart and counts as zero too.
    Union,
}

/// A patch with the key it is stored under, as [`crate::PartitionedTreeTN::iter`]
/// yields it.
pub(super) type KeyedPatch<'a, V> = (&'a Projector, &'a SubDomainTreeTN<V>);

/// The patches one result entry is computed from.
pub(super) enum PatchPair<'a, V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    /// Both sides hold the key: the distance is `‖left − right‖`.
    Both {
        left: &'a SubDomainTreeTN<V>,
        right: &'a SubDomainTreeTN<V>,
    },
    /// One side holds the key: the distance is the norm of its patch.
    OneSided(&'a SubDomainTreeTN<V>),
}

impl<V> PatchPair<'_, V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    pub(super) fn projector(&self) -> &Projector {
        match self {
            Self::Both { left: patch, .. } | Self::OneSided(patch) => patch.projector(),
        }
    }

    /// Cheap estimate of the work of evaluating this pair, for scheduling.
    pub(super) fn cost(&self) -> WorkCost {
        match self {
            Self::Both { left, right } => {
                WorkCost::of_subdomain(left).add(WorkCost::of_subdomain(right))
            }
            Self::OneSided(patch) => WorkCost::of_subdomain(patch),
        }
    }
}

/// Validate one side as a partition validates its patches, and return it in
/// canonical patch order.
pub(super) fn canonical_side<'a, V>(
    patches: impl IntoIterator<Item = KeyedPatch<'a, V>>,
    operation: &'static str,
) -> Result<Vec<KeyedPatch<'a, V>>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug + 'a,
{
    let mut entries: Vec<KeyedPatch<'a, V>> = patches.into_iter().collect();
    if entries.iter().any(|(key, patch)| *key != patch.projector()) {
        return Err(PartitionedTreeTNError::InvalidOptions {
            operation,
            reason: "a projector key differs from the projector of its patch",
        });
    }

    let references: Vec<&SubDomainTreeTN<V>> = entries.iter().map(|&(_, patch)| patch).collect();
    validate_candidate_set(&references)?;
    // `validate_candidate_set` lets equal keys pass, because a partition cannot
    // hold one twice; a borrowed sequence can.
    let distinct: FxHashSet<&Projector> = entries.iter().map(|&(key, _)| key).collect();
    if distinct.len() != entries.len() {
        return Err(PartitionedTreeTNError::OverlappingProjectors);
    }
    if references
        .iter()
        .any(|patch| patch.has_implicit_identity_nodes())
    {
        return Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
            operation,
            reason: "operation requires explicit site dimensions on all nodes",
        });
    }

    sort_entries::<_, _, V>(&mut entries);
    Ok(entries)
}

/// Pair the patches of two sides by key, in canonical patch order; a left patch
/// precedes a right patch of equal order.
///
/// Each side must be a valid patch set without implicit-identity patches, in
/// canonical patch order: a partition's own entries, or [`canonical_side`].
pub(super) fn pair_patches<'a, V>(
    left: &[KeyedPatch<'a, V>],
    right: &[KeyedPatch<'a, V>],
    keys: KeySet,
) -> Result<Vec<PatchPair<'a, V>>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let left_keys: FxHashSet<&Projector> = left.iter().map(|&(key, _)| key).collect();
    let right_by_key: FxHashMap<&Projector, &'a SubDomainTreeTN<V>> =
        right.iter().copied().collect();

    // Merge the right-only patches into the left side; both are sorted.
    let mut right_only = right
        .iter()
        .filter(|(key, _)| !left_keys.contains(key))
        .map(|&(_, patch)| patch)
        .peekable();
    let mut pairs = Vec::with_capacity(left.len().max(right.len()));
    for &(key, patch) in left {
        while let Some(earlier) =
            right_only.next_if(|other| other.patch_order_key() < patch.patch_order_key())
        {
            pairs.push(PatchPair::OneSided(earlier));
        }
        pairs.push(match right_by_key.get(key) {
            Some(&other) => PatchPair::Both {
                left: patch,
                right: other,
            },
            None => PatchPair::OneSided(patch),
        });
    }
    pairs.extend(right_only.map(PatchPair::OneSided));

    if keys == KeySet::Identical
        && let Some(one_sided) = pairs
            .iter()
            .find(|pair| matches!(pair, PatchPair::OneSided(_)))
    {
        return Err(PartitionedTreeTNError::LayoutMismatch {
            projector: one_sided.projector().clone(),
        });
    }
    // INVARIANT: all patches of one side share tree structure and dtype
    // (`validate_candidate_set`), so one patch per side decides for every pair.
    if let (Some((_, left)), Some((_, right))) = (left.first(), right.first()) {
        ensure_same_tree_structure(left.data(), right.data())?;
        ensure_same_dtype(left.scalar_kind()?, right.scalar_kind()?)?;
    }
    if keys == KeySet::Union {
        // A key that overlaps a different key of the other side is not absent
        // there, so its patch must not be compared with zero.
        let left: Vec<&Projector> = left.iter().map(|&(key, _)| key).collect();
        let right: Vec<&Projector> = right.iter().map(|&(key, _)| key).collect();
        if sets_overlap(&left, &right, true) {
            return Err(PartitionedTreeTNError::OverlappingProjectors);
        }
    }
    Ok(pairs)
}

/// Evaluate every pair serially, returning the first error in pair order.
pub(super) fn patch_pair_distances<V>(pairs: &[PatchPair<'_, V>]) -> Result<Vec<(Projector, f64)>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    pairs
        .iter()
        .map(|pair| {
            let distance = match pair {
                PatchPair::Both { left, right } => {
                    let neg_right = right.data().scale(AnyScalar::new_real(-1.0))?;
                    let mut diff = left.data().add(&neg_right)?;
                    diff.norm()?
                }
                PatchPair::OneSided(patch) => patch.norm()?,
            };
            Ok((pair.projector().clone(), distance))
        })
        .collect()
}

/// Compute the Frobenius distance `‖A_p − B_p‖` for every [`Projector`] key of
/// two sets of borrowed patches.
///
/// This is [`PartitionedTreeTN::patch_distances`](crate::PartitionedTreeTN::patch_distances)
/// for a caller that holds patches instead of whole partitions, for example the
/// patches of a selected region. Pass
/// [`PartitionedTreeTN::iter`](crate::PartitionedTreeTN::iter), filtered as
/// needed; no patch is copied into a temporary partition. Each distance is the
/// norm of the exact compressed difference of the two patch networks, without
/// dense materialization.
///
/// The result holds one entry per key, in the canonical patch order of
/// [`PartitionedTreeTN::iter`](crate::PartitionedTreeTN::iter) whatever the
/// order of the inputs. The keys are disjoint, so the sum of the squared
/// distances is the squared distance between the tensors the two sets represent.
///
/// # Arguments
///
/// * `left`, `right` - The patches to compare, each with its projector key. Each
///   side must be a valid patch set as a partition requires it: one tree
///   structure and scalar dtype, and pairwise disjoint keys. Either side may be
///   empty.
/// * `keys` - What a key held by one side only means: an error
///   ([`KeySet::Identical`]) or the norm of the patch that is present
///   ([`KeySet::Union`]).
///
/// # Errors
///
/// Returns [`PartitionedTreeTNError::LayoutMismatch`] naming the first key in
/// canonical order that only one side holds, under [`KeySet::Identical`].
///
/// Returns [`PartitionedTreeTNError::OverlappingProjectors`] when one side holds
/// a key twice or two overlapping keys, and under [`KeySet::Union`] also when a
/// key overlaps a different key of the other side: neither patch is absent from
/// the other side, so refine both sides to common keys first.
///
/// Returns [`PartitionedTreeTNError::TopologyMismatch`],
/// [`PartitionedTreeTNError::SiteIndexMismatch`] or
/// [`PartitionedTreeTNError::DTypeMismatch`] when two patches, of one side or of
/// both, have incompatible tree structures or scalar dtypes,
/// [`PartitionedTreeTNError::InvalidOptions`] when a key differs from the
/// projector of its patch,
/// [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when a patch carries
/// implicit-identity nodes, or [`PartitionedTreeTNError::TreeTN`] when forming a
/// patch difference or taking a norm fails.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{
///     patch_distances_borrowed, KeySet, PartitionedTreeTN, Projector, SubDomainTreeTN,
/// };
/// use tensor4all_treetn::TreeTN;
///
/// let site = DynIndex::new_dyn(3);
/// let make = |vals: Vec<f64>, coord: usize| -> Result<SubDomainTreeTN, Box<dyn std::error::Error>> {
///     let tree = TreeTN::from_tensors(
///         vec![IdxTensor::from_dense(vec![site.clone()], vals)?],
///         vec![0usize],
///     )?;
///     Ok(SubDomainTreeTN::new(tree, Projector::from_pairs([(site.clone(), coord)])?)?)
/// };
/// // Two iterates; the second one dropped the patch of coordinate 1.
/// let previous = PartitionedTreeTN::from_subdomains(vec![
///     make(vec![3.0, 0.0, 0.0], 0)?,
///     make(vec![0.0, 0.5, 0.0], 1)?,
///     make(vec![0.0, 0.0, 7.0], 2)?,
/// ])?;
/// let current = PartitionedTreeTN::from_subdomains(vec![
///     make(vec![1.0, 0.0, 0.0], 0)?,
///     make(vec![0.0, 0.0, 9.0], 2)?,
/// ])?;
///
/// // Compare the patches of coordinates 0 and 1 only.
/// let selected = |key: &Projector| key.get(&site) != Some(2);
/// let distances = patch_distances_borrowed(
///     previous.iter().filter(|(key, _)| selected(key)),
///     current.iter().filter(|(key, _)| selected(key)),
///     KeySet::Union,
/// )?;
/// assert_eq!(distances.len(), 2);
/// assert!((distances[0].1 - 2.0).abs() < 1.0e-12); // |3 − 1|
/// assert!((distances[1].1 - 0.5).abs() < 1.0e-12); // |0.5 − 0|
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn patch_distances_borrowed<'a, V>(
    left: impl IntoIterator<Item = (&'a Projector, &'a SubDomainTreeTN<V>)>,
    right: impl IntoIterator<Item = (&'a Projector, &'a SubDomainTreeTN<V>)>,
    keys: KeySet,
) -> Result<Vec<(Projector, f64)>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug + 'a,
{
    let left = canonical_side(left, "patch_distances_borrowed")?;
    let right = canonical_side(right, "patch_distances_borrowed")?;
    patch_pair_distances(&pair_patches(&left, &right, keys)?)
}
