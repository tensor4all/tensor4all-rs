//! `replace_tensor` and `replace_tensor_by_name`, the per-bond step of every sweep: connection-index check,
//! site-space update (rewritten only when it changes), and sweep consistency.

use super::super::TreeTN;
use crate::TreeTNOperationError;
use std::collections::HashSet;
use tensor4all_core::{ColMajorArray, DynIndex, FactorizeAlg, IdxTensor, IndexLike, TensorIndex};
use tensor4all_tensorbackend::{explicit::Session, CpuBackend};

fn chain(length: usize) -> (TreeTN<IdxTensor, usize>, Vec<DynIndex>) {
    let cores: Vec<_> = (0..length)
        .map(|position| {
            let left = if position == 0 { 1 } else { 2 };
            let right = if position + 1 == length { 1 } else { 2 };
            let data: Vec<f64> = (0..left * 3 * right)
                .map(|k| 0.25 * (k as f64 + 1.0) + position as f64)
                .collect();
            ColMajorArray::new(data, vec![left, 3, right]).unwrap()
        })
        .collect();
    TreeTN::from_chain_cores(cores).unwrap()
}

/// The site space of `name` and the node that owns each of its indices.
fn assert_site_space(tree: &TreeTN<IdxTensor, usize>, name: usize, expected: &[&DynIndex]) {
    let expected: HashSet<DynIndex> = expected.iter().map(|index| (*index).clone()).collect();
    assert_eq!(tree.site_space(&name).unwrap(), &expected);
    for index in &expected {
        assert_eq!(
            tree.site_index_network().find_node_by_index(index),
            Some(&name)
        );
    }
    tree.verify_internal_consistency().unwrap();
}

#[test]
fn unchanged_site_space_is_kept() {
    let (mut tree, sites) = chain(3);
    let node = tree.node_index(&1).unwrap();
    let tensor = tree.tensor(node).unwrap().clone();

    let old = tree.replace_tensor(node, tensor.clone()).unwrap().unwrap();

    assert_eq!(old.external_indices(), tensor.external_indices());
    assert_site_space(&tree, 1, &[&sites[1]]);
}

#[test]
fn changed_site_space_is_rewritten() {
    let (mut tree, sites) = chain(3);
    let node = tree.node_index(&1).unwrap();
    let fresh_site = DynIndex::new_dyn(3);
    let tensor = tree
        .tensor(node)
        .unwrap()
        .replaceind(&sites[1], &fresh_site)
        .unwrap();

    tree.replace_tensor(node, tensor).unwrap();

    assert_site_space(&tree, 1, &[&fresh_site]);
    assert_eq!(
        tree.site_index_network().find_node_by_index(&sites[1]),
        None
    );
}

#[test]
fn missing_connection_index_is_rejected_without_changes() {
    let (mut tree, sites) = chain(3);
    let node = tree.node_index(&1).unwrap();
    let right = tree
        .bond_index(tree.edge_between(&1, &2).unwrap())
        .unwrap()
        .clone();
    let tensor = tree
        .tensor(node)
        .unwrap()
        .replaceind(&right, &DynIndex::new_dyn(right.dim()))
        .unwrap();
    let before = tree.tensor(node).unwrap().external_indices();

    let error = tree.replace_tensor(node, tensor).unwrap_err();

    assert!(matches!(error, TreeTNOperationError::InvalidGraph { .. }));
    let message = format!("{error:?}");
    assert!(
        message.contains(
            "New tensor is missing 1 connection index(es): found 1 out of 2 required indices"
        ),
        "{message}"
    );
    assert_eq!(tree.tensor(node).unwrap().external_indices(), before);
    assert_site_space(&tree, 1, &[&sites[1]]);
}

#[test]
fn swept_network_keeps_its_bookkeeping_consistent() {
    let (tree, sites) = chain(5);
    let mut backend = CpuBackend::with_threads(1).unwrap();
    let compressed = {
        let mut session = Session::new(backend.engine_mut());
        tree.clone()
            .compress_chain_on_session(1e-3, Some(2), &mut session)
            .unwrap()
    };

    compressed.verify_internal_consistency().unwrap();
    for (position, site) in sites.iter().enumerate() {
        assert_eq!(
            compressed.site_space(&position).unwrap(),
            &HashSet::from([site.clone()])
        );
    }
    for position in 0..4 {
        let edge = compressed.edge_between(&position, &(position + 1)).unwrap();
        let bond = compressed.bond_index(edge).unwrap();
        assert!(bond.dim() <= 2);
        assert_eq!(compressed.ortho_towards_for_index(bond), Some(&position));
    }
    // The same bookkeeping serves the canonicalization entry point.
    let mut canonical = tree;
    let (src, dst) = (
        canonical.node_index(&0).unwrap(),
        canonical.node_index(&1).unwrap(),
    );
    let mut session = Session::new(backend.engine_mut());
    canonical
        .sweep_edge_full_rank_on_session(
            src,
            dst,
            FactorizeAlg::QR,
            tensor4all_core::Canonical::Left,
            "test",
            &mut session,
        )
        .unwrap();
    canonical.verify_internal_consistency().unwrap();
    let edge = canonical.edge_between(&0, &1).unwrap();
    let bond = canonical.bond_index(edge).unwrap();
    assert_eq!(canonical.ortho_towards_for_index(bond), Some(&1));
}

#[test]
fn replace_tensor_preserving_gauge_keeps_canonical_state_outside_region() {
    use crate::{CanonicalForm, CanonicalizationOptions};
    use tensor4all_core::{AnyScalar, TensorVectorSpace};

    let (mut tree, _sites) = chain(3);
    tree.canonicalize_mut([2usize], CanonicalizationOptions::default())
        .unwrap();
    let edge01 = tree.edge_between(&0, &1).unwrap();
    let edge12 = tree.edge_between(&1, &2).unwrap();
    let norm_before = tree.norm().unwrap();

    // Negating an isometry outside the canonical region preserves isometry towards node 1.
    let n0 = tree.node_index(&0).unwrap();
    let negated = tree
        .tensor(n0)
        .unwrap()
        .scale(AnyScalar::new_real(-1.0))
        .unwrap();
    tree.replace_tensor_preserving_gauge(n0, negated).unwrap();

    assert_eq!(tree.canonical_region(), &HashSet::from([2usize]));
    assert_eq!(tree.canonical_form(), Some(CanonicalForm::Unitary));
    assert_eq!(tree.ortho_towards_node(edge01), Some(&1));
    assert_eq!(tree.ortho_towards_node(edge12), Some(&2));
    tree.validate_ortho_consistency().unwrap();
    let dense_norm = tree.to_dense().unwrap().norm().unwrap();
    assert!((tree.norm().unwrap() - norm_before).abs() < 1e-12);
    assert!((tree.norm().unwrap() - dense_norm).abs() < 1e-12);
}

#[test]
fn replace_tensor_preserving_gauge_handles_degree_above_stack_bonds() {
    use tensor4all_core::Index;

    // Star graph with 1 center node (0) and 9 leaves (1..=9), exceeding STACK_BONDS = 8.
    let bonds: Vec<DynIndex> = (0..9).map(|_| Index::new_dyn(1)).collect();
    let center_site = Index::new_dyn(2);
    let mut center_inds = bonds.clone();
    center_inds.push(center_site.clone());
    let center_tensor = IdxTensor::from_dense(center_inds, vec![1.0_f64, 2.0]).unwrap();

    let mut tensors = vec![center_tensor];
    let mut names = vec![0usize];
    for (k, bond) in bonds.iter().enumerate() {
        let leaf_site = Index::new_dyn(2);
        tensors.push(
            IdxTensor::from_dense(vec![bond.clone(), leaf_site], vec![1.0_f64, 0.5]).unwrap(),
        );
        names.push(k + 1);
    }

    let mut tree = TreeTN::from_tensors(tensors, names).unwrap();
    let center_idx = tree.node_index(&0).unwrap();

    // Valid replacement with all 9 bonds + center site succeeds and preserves site space.
    let mut replacement_inds = bonds.clone();
    replacement_inds.push(center_site.clone());
    let replacement = IdxTensor::from_dense(replacement_inds, vec![3.0_f64, 4.0]).unwrap();
    tree.replace_tensor_preserving_gauge(center_idx, replacement)
        .unwrap();
    assert_eq!(
        tree.site_index_network().site_space(&0),
        Some(&HashSet::from([center_site.clone()]))
    );

    // Dropping the 9th bond must be rejected by the overflow_bonds path.
    let mut missing_ninth = bonds[..8].to_vec();
    missing_ninth.push(center_site);
    let bad = IdxTensor::from_dense(missing_ninth, vec![1.0_f64, 2.0]).unwrap();
    assert!(tree
        .replace_tensor_preserving_gauge(center_idx, bad)
        .is_err());
}

#[test]
fn connect_rejects_stale_or_mismatched_bond_dimensions() {
    use tensor4all_core::Index;

    let s0 = Index::new_dyn(2);
    let s1 = Index::new_dyn(2);
    let bond = Index::new_dyn(2);
    let stale_bond = Index::new_with_size(*bond.id(), 5);

    let t0 = IdxTensor::from_dense(vec![s0, bond.clone()], vec![1.0_f64; 4]).unwrap();
    let t1 = IdxTensor::from_dense(vec![bond, s1], vec![1.0_f64; 4]).unwrap();

    let mut tree: TreeTN<IdxTensor, usize> = TreeTN::new();
    let n0 = tree.add_tensor(0, t0).unwrap();
    let n1 = tree.add_tensor(1, t1).unwrap();
    assert!(tree.connect(n0, &stale_bond, n1, &stale_bond).is_err());
}

#[test]
fn replace_tensor_by_name_follows_replace_tensor() {
    use crate::CanonicalizationOptions;

    let (mut tree, sites) = chain(3);
    tree.canonicalize_mut([2usize], CanonicalizationOptions::default())
        .unwrap();
    let node1 = tree.node_index(&1).unwrap();
    let tensor = tree.tensor(node1).unwrap().clone();
    assert_eq!(
        tree.tensor_by_name(&1).unwrap().external_indices(),
        tensor.external_indices()
    );

    // An unknown name changes nothing, gauge state included.
    assert!(tree.tensor_by_name(&7).is_none());
    assert!(tree
        .replace_tensor_by_name(&7, tensor.clone())
        .unwrap()
        .is_none());
    assert_eq!(tree.canonical_region(), &HashSet::from([2usize]));

    // A missing connection index is refused, as by `replace_tensor`.
    let right = tree
        .bond_index(tree.edge_between(&1, &2).unwrap())
        .unwrap()
        .clone();
    let bad = tensor
        .replaceind(&right, &DynIndex::new_dyn(right.dim()))
        .unwrap();
    let error = tree.replace_tensor_by_name(&1, bad).unwrap_err();
    assert!(matches!(error, TreeTNOperationError::InvalidGraph { .. }));
    assert_eq!(tree.canonical_region(), &HashSet::from([2usize]));

    // A node outside the canonical region clears the gauge state.
    let old = tree
        .replace_tensor_by_name(&1, tensor.clone())
        .unwrap()
        .unwrap();
    assert_eq!(old.external_indices(), tensor.external_indices());
    assert!(tree.canonical_region().is_empty());
    assert_site_space(&tree, 1, &[&sites[1]]);
}
