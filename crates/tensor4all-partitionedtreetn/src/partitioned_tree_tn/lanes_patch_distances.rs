//! Per-patch distances over borrowed patches on caller-owned scheduler lanes
//! (#1720): the lanes counterpart of `patch_distances.rs`.

use std::fmt::Debug;
use std::hash::Hash;

use hataori_tenferro::TenferroLanes;
use tensor4all_core::AnyScalar;
use tensor4all_treetn::{SumEngine, TreeTN};

use super::lanes_map::run_in_lanes_lpt;
use super::patch_distances::{canonical_side, pair_patches, KeySet, PatchPair};
use crate::error::Result;
use crate::projector::Projector;
use crate::subdomain_tree_tn::SubDomainTreeTN;

/// Evaluate every pair on a lane's explicit `Session`, returning the first
/// error in pair order.
pub(super) fn patch_pair_distances_on_lanes<V>(
    pairs: Vec<PatchPair<'_, V>>,
    lanes: &mut TenferroLanes,
) -> Result<Vec<(Projector, f64)>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let results = run_in_lanes_lpt(
        lanes,
        pairs,
        |pair| pair.cost(),
        |pair, session| {
            let distance = match &pair {
                PatchPair::Both { left, right } => {
                    let neg_right = right
                        .data()
                        .scale_on_session(AnyScalar::new_real(-1.0), session)?;
                    let mut diff = TreeTN::exact_sum_on_session(
                        &[left.data(), &neg_right],
                        SumEngine::Binary,
                        session,
                    )?
                    .network;
                    diff.norm_on_session(session)?
                }
                PatchPair::OneSided(patch) => patch.norm_on_session(session)?,
            };
            Ok((pair.projector().clone(), distance))
        },
    )?;
    results.into_iter().collect()
}

/// Compute the Frobenius distance `‖A_p − B_p‖` for every [`Projector`] key of
/// two sets of borrowed patches on caller-owned scheduler lanes.
///
/// This is the lanes counterpart of
/// [`patch_distances_borrowed`](crate::patch_distances_borrowed): it pairs the
/// patches the same way and evaluates each pair on a lane's explicit `Session`.
/// Results, their order and the first error are the same for every lane count
/// and equal to the serial ones, bit for bit.
///
/// # Arguments
///
/// * `left`, `right` - The patches to compare, each with its projector key, as
///   [`PartitionedTreeTN::iter`](crate::PartitionedTreeTN::iter) yields them.
/// * `keys` - What a key held by one side only means; see [`KeySet`].
/// * `lanes` - Caller-owned lane executor (`TenferroLanes`).
///
/// # Errors
///
/// Returns the errors of
/// [`patch_distances_borrowed`](crate::patch_distances_borrowed), among them
/// [`PartitionedTreeTNError::LayoutMismatch`](crate::PartitionedTreeTNError::LayoutMismatch)
/// for a key held by one side only under [`KeySet::Identical`], and
/// [`PartitionedTreeTNError::LaneFanOut`](crate::PartitionedTreeTNError::LaneFanOut)
/// when the lane executor fails.
///
/// # Examples
///
/// ```
/// use hataori_tenferro::TenferroLanes;
/// use tenferro_cpu::CpuEngine;
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{
///     patch_distances_borrowed_on_lanes, KeySet, PartitionedTreeTN, Projector, SubDomainTreeTN,
/// };
/// use tensor4all_treetn::TreeTN;
///
/// let site = DynIndex::new_dyn(2);
/// let make = |vals: Vec<f64>, coord: usize| -> Result<SubDomainTreeTN, Box<dyn std::error::Error>> {
///     let tree = TreeTN::from_tensors(
///         vec![IdxTensor::from_dense(vec![site.clone()], vals)?],
///         vec![0usize],
///     )?;
///     Ok(SubDomainTreeTN::new(tree, Projector::from_pairs([(site.clone(), coord)])?)?)
/// };
/// let previous = PartitionedTreeTN::from_subdomains(vec![
///     make(vec![3.0, 0.0], 0)?,
///     make(vec![0.0, 0.5], 1)?,
/// ])?;
/// let current = PartitionedTreeTN::from_subdomains(vec![make(vec![1.0, 0.0], 0)?])?;
/// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
///
/// let distances = patch_distances_borrowed_on_lanes(
///     previous.iter(),
///     current.iter(),
///     KeySet::Union,
///     &mut lanes,
/// )?;
/// assert_eq!(distances.len(), 2);
/// assert!((distances[0].1 - 2.0).abs() < 1.0e-12); // |3 − 1|
/// assert!((distances[1].1 - 0.5).abs() < 1.0e-12); // |0.5 − 0|
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn patch_distances_borrowed_on_lanes<'a, V>(
    left: impl IntoIterator<Item = (&'a Projector, &'a SubDomainTreeTN<V>)>,
    right: impl IntoIterator<Item = (&'a Projector, &'a SubDomainTreeTN<V>)>,
    keys: KeySet,
    lanes: &mut TenferroLanes,
) -> Result<Vec<(Projector, f64)>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug + 'a,
{
    let left = canonical_side(left, "patch_distances_borrowed_on_lanes")?;
    let right = canonical_side(right, "patch_distances_borrowed_on_lanes")?;
    patch_pair_distances_on_lanes(pair_patches(&left, &right, keys)?, lanes)
}
