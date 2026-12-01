//! Patch ordering for `SubDomainTreeTN` (#1086).
//!
//! The first three components of a patch key come from index and projector
//! metadata. They cannot separate two patches that carry the same site
//! signature and the same projector coordinates but different payloads, so the
//! fourth component is a content digest of the patch payloads. These tests pin
//! that component: it must be decided by content, not by the order in which the
//! patches were built.

use std::sync::Arc;

use num_complex::Complex64;
use tensor4all_core::{DynIndex, IdxTensor, SvdTruncationPolicy};
use tensor4all_tensorbackend::StructuredStorage;
use tensor4all_treetn::contraction::ContractionOptions;
use tensor4all_treetn::{SumEngine, TreeTN, TruncationOptions};

use crate::projector::Projector;

mod exact_sum;
use crate::subdomain_tree_tn::{
    sort_by_patch_order, tree_content_digest, SubDomainTreeTN, CONTENT_DIGEST_CALLS,
};

/// A one-node patch over `site`, with `values` as its payload.
fn patch(site: &DynIndex, values: Vec<f64>) -> SubDomainTreeTN<usize> {
    let tensor = IdxTensor::from_dense(vec![site.clone()], values).unwrap();
    let tree = TreeTN::from_tensors(vec![tensor], vec![0usize]).unwrap();
    let projector = Projector::from_pairs([(site.clone(), 0)]).unwrap();
    SubDomainTreeTN::new(tree, projector).unwrap()
}

/// Two patches with equal index signature and equal projector coordinates tie on
/// metadata and are separated by content, and swapping their construction order
/// keeps that order.
#[test]
fn patch_order_orders_equal_metadata_by_content() {
    let site = DynIndex::new_dyn(2);
    let low = patch(&site, vec![1.0, 2.0]);
    let high = patch(&site, vec![3.0, 4.0]);

    assert_eq!(
        low.patch_order_key(),
        high.patch_order_key(),
        "the metadata keys must tie for this test to be about content"
    );
    assert!(low.content_digest().is_some() && high.content_digest().is_some());
    assert_ne!(
        low.content_digest(),
        high.content_digest(),
        "different payloads must not share a digest"
    );

    // Same two patches, built in the opposite order.
    let high_again = patch(&site, vec![3.0, 4.0]);
    let low_again = patch(&site, vec![1.0, 2.0]);
    assert_eq!(low.content_digest(), low_again.content_digest());
    assert_eq!(high.content_digest(), high_again.content_digest());

    // Ordering the two lists gives the same content order in both cases.
    let mut forward = vec![low, high];
    let mut backward = vec![low_again, high_again];
    sort_by_patch_order(
        &mut forward,
        |a, b| a.patch_order_key().cmp(b.patch_order_key()),
        SubDomainTreeTN::content_digest,
    );
    sort_by_patch_order(
        &mut backward,
        |a, b| a.patch_order_key().cmp(b.patch_order_key()),
        SubDomainTreeTN::content_digest,
    );
    assert_eq!(
        forward
            .iter()
            .map(SubDomainTreeTN::content_digest)
            .collect::<Vec<_>>(),
        backward
            .iter()
            .map(SubDomainTreeTN::content_digest)
            .collect::<Vec<_>>()
    );
}

/// Ordering an input whose metadata keys are distinct computes no content digest,
/// so patch construction and an untied sort stay free of the linear payload pass.
#[test]
fn sort_by_patch_order_computes_no_digest_without_metadata_ties() {
    let site = DynIndex::new_dyn(3);
    let mut patches: Vec<_> = (0..3)
        .map(|value| {
            let tensor =
                IdxTensor::from_dense(vec![site.clone()], vec![1.0_f64, 2.0, 3.0]).unwrap();
            let tree = TreeTN::from_tensors(vec![tensor], vec![0usize]).unwrap();
            // Distinct projector coordinates give distinct metadata keys.
            let projector = Projector::from_pairs([(site.clone(), value)]).unwrap();
            SubDomainTreeTN::new(tree, projector).unwrap()
        })
        .collect();

    CONTENT_DIGEST_CALLS.with(|count| count.set(0));
    sort_by_patch_order(
        &mut patches,
        |a, b| a.patch_order_key().cmp(b.patch_order_key()),
        SubDomainTreeTN::content_digest,
    );
    assert_eq!(CONTENT_DIGEST_CALLS.with(std::cell::Cell::get), 0);
}

/// A metadata tie of two patches computes one digest per tied patch, and none for
/// a group that does not tie.
#[test]
fn sort_by_patch_order_computes_digests_for_tied_patches_only() {
    let site = DynIndex::new_dyn(2);
    let tie = |values: Vec<f64>| patch(&site, values);
    let mut patches = vec![
        tie(vec![1.0, 2.0]),
        tie(vec![3.0, 4.0]),
        // Distinct coordinates, so this one never joins the tie group.
        SubDomainTreeTN::new(
            TreeTN::from_tensors(
                vec![IdxTensor::from_dense(vec![site.clone()], vec![5.0_f64, 6.0]).unwrap()],
                vec![0usize],
            )
            .unwrap(),
            Projector::from_pairs([(site.clone(), 1)]).unwrap(),
        )
        .unwrap(),
    ];

    CONTENT_DIGEST_CALLS.with(|count| count.set(0));
    sort_by_patch_order(
        &mut patches,
        |a, b| a.patch_order_key().cmp(b.patch_order_key()),
        SubDomainTreeTN::content_digest,
    );
    assert_eq!(CONTENT_DIGEST_CALLS.with(std::cell::Cell::get), 2);
}

/// Equal payloads give equal content digests, so a content-identical tie stays a
/// tie.
#[test]
fn patch_order_is_equal_for_equal_content() {
    let site = DynIndex::new_dyn(2);
    let first = patch(&site, vec![1.0, 2.0]);
    let second = patch(&site, vec![1.0, 2.0]);
    assert_eq!(first.patch_order_key(), second.patch_order_key());
    assert_eq!(first.content_digest(), second.content_digest());
}

/// Two patches whose site indices and node buffers match but whose node tensors
/// carry the same buffer under a different leg order are different networks and
/// must not share a key: the digest covers each physical leg's role.
///
/// The projectors are empty so projection does not mask either payload; both
/// patches therefore hold the identical buffers `[1, 2; 3, 4]` with the same
/// payload dimensions, and only the meaning of the axes differs.
#[test]
fn patch_order_key_distinguishes_leg_roles() {
    let site_a = DynIndex::new_dyn(2);
    let site_b = DynIndex::new_dyn(2);
    let bond = DynIndex::new_dyn(2);

    let patch = |node0_legs: [DynIndex; 2], node1_legs: [DynIndex; 2]| {
        let node0 =
            IdxTensor::from_dense(node0_legs.to_vec(), vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
        let node1 =
            IdxTensor::from_dense(node1_legs.to_vec(), vec![1.0_f64, 0.0, 0.0, 1.0]).unwrap();
        let tree = TreeTN::from_tensors(vec![node0, node1], vec![0usize, 1]).unwrap();
        SubDomainTreeTN::new(tree, Projector::default()).unwrap()
    };

    let site_first = patch(
        [site_a.clone(), bond.clone()],
        [bond.clone(), site_b.clone()],
    );
    let bond_first = patch(
        [bond.clone(), site_a.clone()],
        [site_b.clone(), bond.clone()],
    );

    for (left, right) in [(&site_first, &bond_first), (&bond_first, &site_first)] {
        assert_eq!(
            (
                left.patch_order_key().0.clone(),
                left.patch_order_key().1.clone()
            ),
            (
                right.patch_order_key().0.clone(),
                right.patch_order_key().1.clone()
            ),
        );
        assert_eq!(left.patch_order_key().2, right.patch_order_key().2);
    }
    assert_eq!(site_first.patch_order_key(), bond_first.patch_order_key());
    assert_ne!(
        site_first.content_digest(),
        bond_first.content_digest(),
        "the leg roles are part of the content digest"
    );
}

/// Truncation rewrites the payloads, and the digest is computed on demand, so it
/// always describes the current payloads.
#[test]
fn content_digest_follows_truncation() {
    let site_left = DynIndex::new_dyn(2);
    let site_right = DynIndex::new_dyn(2);
    let bond = DynIndex::new_dyn(2);
    let node0 = IdxTensor::from_dense(
        vec![site_left.clone(), bond.clone()],
        vec![1.0_f64, 0.5, 0.25, 2.0],
    )
    .unwrap();
    let node1 = IdxTensor::from_dense(vec![bond, site_right.clone()], vec![0.3_f64, 1.0, 2.0, 0.7])
        .unwrap();
    let tree = TreeTN::from_tensors(vec![node0, node1], vec![0usize, 1]).unwrap();
    let mut patch = SubDomainTreeTN::new(tree, Projector::default()).unwrap();
    let before = patch.content_digest();
    assert!(before.is_some());

    patch
        .truncate(&0usize, TruncationOptions::new().with_max_bond_dim(1))
        .unwrap();

    assert_eq!(
        patch.content_digest(),
        tree_content_digest(patch.data(), &[0usize, 1usize]),
        "the digest must describe the truncated payloads"
    );
    assert_ne!(patch.content_digest(), before);
}

/// A payload that cannot be read without materializing it leaves the digest
/// unavailable instead of densifying it inside the ordering path.
///
/// Projection rebuilds a payload contiguously, so this reaches the fold directly:
/// the only way a patch keeps such a payload is a backend-resident one, which a
/// CPU build cannot construct.
#[test]
fn tree_content_digest_is_none_for_an_unreadable_payload() {
    let site = DynIndex::new_dyn(3);
    // Column-major strides for `[3]` are `[1]`; `[4]` keeps a strided payload.
    let strided = StructuredStorage::new(
        (0..9).map(|i| i as f64).collect(),
        vec![3],
        vec![4],
        vec![0],
    )
    .unwrap();
    let tensor =
        IdxTensor::from_storage(vec![site.clone()], Arc::new(strided.into_storage())).unwrap();
    assert_eq!(tensor.content_digest(), None);

    let tree = TreeTN::from_tensors(vec![tensor], vec![0usize]).unwrap();
    assert_eq!(tree_content_digest(&tree, &[0usize]), None);

    let readable = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(vec![site], vec![1.0_f64; 3]).unwrap()],
        vec![0usize],
    )
    .unwrap();
    assert!(tree_content_digest(&readable, &[0usize]).is_some());
}

/// Value of a chain entry from a fixed key, without an RNG crate.
fn noise(key: u64) -> f64 {
    let mixed = key
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((mixed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

/// A chain with one node per site, node `k` carrying `bond[k-1]`, `site[k]`,
/// `bond[k]`, whose node-`k` entry `flat` takes `value(k, flat)`.
fn chain(
    sites: &[DynIndex],
    bond: usize,
    value: impl Fn(usize, usize) -> Complex64,
) -> TreeTN<IdxTensor, String> {
    let bonds: Vec<DynIndex> = (1..sites.len()).map(|_| DynIndex::new_dyn(bond)).collect();
    let mut tensors = Vec::with_capacity(sites.len());
    for (node, site) in sites.iter().enumerate() {
        let mut indices = Vec::new();
        if node > 0 {
            indices.push(bonds[node - 1].clone());
        }
        indices.push(site.clone());
        if node + 1 < sites.len() {
            indices.push(bonds[node].clone());
        }
        let len: usize = indices.iter().map(|index| index.dim).product();
        let data: Vec<Complex64> = (0..len).map(|flat| value(node, flat)).collect();
        tensors.push(IdxTensor::from_dense(indices, data).unwrap());
    }
    let names = (0..sites.len()).map(|node| format!("n{node}")).collect();
    TreeTN::from_tensors(tensors, names).unwrap()
}

/// An eight-node chain over `Complex64` whose entries fall by `decay` per
/// right-bond coordinate.
///
/// Every bond spectrum therefore decays fast, so an SVD cutoff far below the
/// discarded weight keeps a few dominant directions and still re-factorizes the
/// network: exactly the situation in which a factorization moves weight into
/// the masked axis of a projected site.
fn decaying_chain(bond: usize, decay: f64) -> (TreeTN<IdxTensor, String>, Vec<DynIndex>) {
    let dims = [2usize, 2, 2, 2, 2, 2, 2, 3];
    let sites: Vec<DynIndex> = dims.iter().map(|&dim| DynIndex::new_dyn(dim)).collect();
    let tree = chain(&sites, bond, |node, flat| {
        // The right bond is the last, fastest axis, so its coordinate is the
        // product of the dimensions of the axes before it.
        let stride = dims[node] * if node > 0 { bond } else { 1 };
        let key = ((node as u64) << 32) | flat as u64;
        Complex64::new(noise(key), noise(key ^ 0x9e37_79b9_7f4a_7c15))
            * decay.powi((flat / stride) as i32)
    });
    (tree, sites)
}

/// Largest stored entry of `patch` that its own projector zeroes.
///
/// The invariant is stated about the stored payload, not about the represented
/// tensor: the masked coordinate of a projected site must be zero in the stored
/// node tensors, and a wrong representation can cancel in the contraction and
/// stay invisible in the dense tensor (#1477).
fn stored_entry_outside_projector<V>(patch: &SubDomainTreeTN<V>) -> f64
where
    V: Clone + std::hash::Hash + std::fmt::Debug + Eq + Ord + Send + Sync,
{
    let mut largest = 0.0_f64;
    for name in patch.data().node_names() {
        let node = patch.data().node_index(&name).unwrap();
        let stored = patch.data().tensor(node).unwrap();
        let mut masked = stored.clone();
        for (index, &value) in patch.projector().iter() {
            // Mask through the canonical axis of this tensor, as projection does.
            let canonical = masked.indices().iter().find(|axis| *axis == index).cloned();
            if let Some(canonical) = canonical {
                masked = masked.mask_index(&canonical, value).unwrap();
            }
        }
        let outside = stored.sub(&masked).unwrap().maxabs().unwrap();
        largest = largest.max(outside);
    }
    largest
}

/// Relative difference of the represented tensors of two patches.
fn relative_representation_change(
    before: &SubDomainTreeTN<String>,
    after: &SubDomainTreeTN<String>,
) -> f64 {
    let left = before.data().to_dense().unwrap();
    let right = after.data().to_dense().unwrap();
    let difference = left.sub(&right).unwrap();
    difference
        .to_vec::<Complex64>()
        .unwrap()
        .iter()
        .map(|entry| entry.norm_sqr())
        .sum::<f64>()
        .sqrt()
        / left
            .to_vec::<Complex64>()
            .unwrap()
            .iter()
            .map(|entry| entry.norm_sqr())
            .sum::<f64>()
            .sqrt()
}

/// Truncation re-factorizes the network, which moves weight into the masked
/// axis of a projected site; the stored node tensors must come back inside the
/// projector, and the represented tensor must stay put apart from the
/// truncation itself (#1477).
#[test]
fn truncate_keeps_a_projected_site_stored_tensors_inside_the_projector() {
    let (tree, sites) = decaying_chain(8, 1.0e-2);
    let projector = Projector::from_pairs([(sites[3].clone(), 0)]).unwrap();
    let mut patch = SubDomainTreeTN::new(tree, projector).unwrap();
    // Before the fix this truncation left `7.3e-11` outside the projector in the
    // stored tensor of the projected site.
    assert_eq!(stored_entry_outside_projector(&patch), 0.0);
    let before = patch.clone();

    // A tail-sum cutoff far below the discarded weight of the fast-decaying
    // spectrum keeps every rank, so the test observes only the
    // re-factorization of the network.
    let policy = SvdTruncationPolicy::new(1.0e-30)
        .with_squared_values()
        .with_discarded_tail_sum();
    patch
        .truncate(
            &"n4".to_string(),
            TruncationOptions::new().with_svd_policy(policy),
        )
        .unwrap();

    assert_eq!(
        stored_entry_outside_projector(&patch),
        0.0,
        "the stored tensor of the projected site must be zero outside the projector"
    );
    let change = relative_representation_change(&before, &patch);
    assert!(change < 1.0e-12, "represented change {change:e}");
}

/// Contraction re-factorizes the contracted bonds, so the stored tensors of a
/// projected site it retains must be masked again before they are stored
/// (#1477).
#[test]
fn contract_keeps_a_projected_site_stored_tensors_inside_the_projector() {
    let (left, sites) = decaying_chain(8, 1.0e-2);
    // The same eight-node chain on the right, sharing every site index except
    // `sites[3]`: that one the left operand keeps, and it is the projected one.
    let kept = DynIndex::new_dyn(2);
    let right_indices: Vec<DynIndex> = sites
        .iter()
        .enumerate()
        .map(|(node, site)| {
            if node == 3 {
                kept.clone()
            } else {
                site.clone()
            }
        })
        .collect();
    let right = chain(&right_indices, 8, |_, flat| {
        Complex64::new(1.0 + flat as f64, -0.5)
    });
    let left = SubDomainTreeTN::new(
        left,
        Projector::from_pairs([(sites[3].clone(), 0)]).unwrap(),
    )
    .unwrap();
    let right = SubDomainTreeTN::from_treetn(right).unwrap();
    assert_eq!(stored_entry_outside_projector(&left), 0.0);

    // Before the fix the contracted patch carried `1.6e-16` outside the
    // projector in the stored tensor of the projected site.
    let contracted = left
        .contract(&right, &"n4".to_string(), ContractionOptions::default())
        .unwrap()
        .unwrap();
    assert_eq!(
        stored_entry_outside_projector(&contracted),
        0.0,
        "the stored tensor of the projected site must be zero outside the projector"
    );
}

/// An exact sum adds the terms' stored tensors without factorizing them, so it
/// stores a new network that still holds the projector (#1477).
#[test]
fn exact_sum_keeps_a_projected_site_stored_tensors_inside_the_projector() {
    let (tree, sites) = decaying_chain(8, 1.0e-2);
    let projector = Projector::from_pairs([(sites[3].clone(), 0)]).unwrap();
    let first = SubDomainTreeTN::new(tree.clone(), projector.clone()).unwrap();
    let second = SubDomainTreeTN::new(tree, projector).unwrap();

    let sum = SubDomainTreeTN::exact_sum(&[&first, &second], SumEngine::Binary).unwrap();

    assert_eq!(stored_entry_outside_projector(&sum), 0.0);
}
