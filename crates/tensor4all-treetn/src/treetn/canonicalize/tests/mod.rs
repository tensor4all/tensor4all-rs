//! Path-only canonicalization moves (#1843).

mod truncate;

use super::*;
use crate::CanonicalizationOptions;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use tensor4all_core::{DynIndex, IdxTensor};
use tensor4all_tensorbackend::CpuBackend;

/// Random real tree with a site of dimension 2 per node and bond dimension
/// `chi` on every edge of `edges`.
fn random_tree(
    n: usize,
    edges: &[(usize, usize)],
    chi: usize,
    seed: u64,
) -> TreeTN<IdxTensor, usize> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let bonds: Vec<DynIndex> = edges.iter().map(|_| DynIndex::new_dyn(chi)).collect();
    let tensors = (0..n)
        .map(|node| {
            let indices = std::iter::once(DynIndex::new_dyn(2))
                .chain(
                    edges
                        .iter()
                        .zip(&bonds)
                        .filter(|((a, b), _)| *a == node || *b == node)
                        .map(|(_, bond)| bond.clone()),
                )
                .collect();
            IdxTensor::random::<f64, _>(&mut rng, indices).unwrap()
        })
        .collect();
    TreeTN::from_tensors(tensors, (0..n).collect()).unwrap()
}

fn chain_edges(n: usize) -> Vec<(usize, usize)> {
    (1..n).map(|i| (i - 1, i)).collect()
}

/// Spine `0..4`, each spine node `s` carrying a two-node leg `4 + 2s`, `5 + 2s`.
fn comb_edges() -> Vec<(usize, usize)> {
    let mut edges: Vec<(usize, usize)> = (1..4).map(|s| (s - 1, s)).collect();
    for s in 0..4 {
        edges.push((s, 4 + 2 * s));
        edges.push((4 + 2 * s, 5 + 2 * s));
    }
    edges
}

fn bond(tree: &TreeTN<IdxTensor, usize>, (a, b): (usize, usize)) -> DynIndex {
    tree.bond_index(tree.edge_between(&a, &b).unwrap())
        .unwrap()
        .clone()
}

/// Edges whose bond index differs between `before` and `after`.
fn rewritten_edges(
    before: &TreeTN<IdxTensor, usize>,
    after: &TreeTN<IdxTensor, usize>,
    edges: &[(usize, usize)],
) -> Vec<(usize, usize)> {
    edges
        .iter()
        .copied()
        .filter(|&edge| bond(before, edge) != bond(after, edge))
        .collect()
}

fn tensor_bits(tree: &TreeTN<IdxTensor, usize>, node: usize) -> (Vec<DynIndex>, Vec<u64>) {
    let tensor = tree.tensor(tree.node_index(&node).unwrap()).unwrap();
    let bits = tensor
        .to_vec::<f64>()
        .unwrap()
        .into_iter()
        .map(f64::to_bits)
        .collect();
    (tensor.indices().to_vec(), bits)
}

fn assert_untouched_off(
    before: &TreeTN<IdxTensor, usize>,
    after: &TreeTN<IdxTensor, usize>,
    n: usize,
    touched: &[usize],
) {
    for node in (0..n).filter(|node| !touched.contains(node)) {
        assert_eq!(
            tensor_bits(before, node),
            tensor_bits(after, node),
            "node {node} was rewritten"
        );
    }
}

fn relative_distance(a: &TreeTN<IdxTensor, usize>, b: &TreeTN<IdxTensor, usize>) -> f64 {
    let a = a.to_dense().unwrap();
    let b = b.to_dense().unwrap();
    a.distance(&b).unwrap() / a.norm().unwrap()
}

/// A unitary network canonical at the single node `center` carries the whole
/// norm in that node's tensor.
fn assert_center_carries_norm(tree: &TreeTN<IdxTensor, usize>, center: usize) {
    let dense_norm = tree.to_dense().unwrap().norm().unwrap();
    let center_norm = tree
        .tensor(tree.node_index(&center).unwrap())
        .unwrap()
        .norm()
        .unwrap();
    assert!(
        ((center_norm - dense_norm) / dense_norm).abs() < 1e-12,
        "center {center}: {center_norm} vs {dense_norm}"
    );
}

fn region(tree: &TreeTN<IdxTensor, usize>) -> Vec<usize> {
    let mut nodes: Vec<usize> = tree.canonical_region().iter().copied().collect();
    nodes.sort_unstable();
    nodes
}

#[test]
fn one_edge_move_on_chain_factorizes_only_that_edge() {
    let n = 8;
    let edges = chain_edges(n);
    let input = random_tree(n, &edges, 4, 11);
    let at3 = input
        .clone()
        .canonicalize([3], CanonicalizationOptions::default())
        .unwrap();

    let moved = at3
        .clone()
        .canonicalize([4], CanonicalizationOptions::default())
        .unwrap();

    assert_eq!(rewritten_edges(&at3, &moved, &edges), vec![(3, 4)]);
    assert_untouched_off(&at3, &moved, n, &[3, 4]);
    assert_eq!(region(&moved), vec![4]);
    assert_eq!(moved.canonical_form(), Some(CanonicalForm::Unitary));
    assert_center_carries_norm(&moved, 4);
    moved.validate_ortho_consistency().unwrap();

    let full = at3
        .clone()
        .canonicalize([4], CanonicalizationOptions::forced())
        .unwrap();
    assert!(relative_distance(&input, &moved) < 1e-12);
    assert!(relative_distance(&full, &moved) < 1e-12);
}

#[test]
fn multi_edge_move_on_chain_sweeps_the_path() {
    let n = 8;
    let edges = chain_edges(n);
    let input = random_tree(n, &edges, 4, 12);
    let at1 = input
        .clone()
        .canonicalize([1], CanonicalizationOptions::default())
        .unwrap();

    let moved = at1
        .clone()
        .canonicalize([5], CanonicalizationOptions::default())
        .unwrap();

    assert_eq!(
        rewritten_edges(&at1, &moved, &edges),
        vec![(1, 2), (2, 3), (3, 4), (4, 5)]
    );
    assert_untouched_off(&at1, &moved, n, &[1, 2, 3, 4, 5]);
    assert_center_carries_norm(&moved, 5);
    assert!(relative_distance(&input, &moved) < 1e-12);
}

#[test]
fn comb_move_along_spine_factorizes_only_that_edge() {
    let edges = comb_edges();
    let n = 12;
    let input = random_tree(n, &edges, 3, 13);
    let at1 = input
        .clone()
        .canonicalize([1], CanonicalizationOptions::default())
        .unwrap();

    let moved = at1
        .clone()
        .canonicalize([2], CanonicalizationOptions::default())
        .unwrap();

    assert_eq!(rewritten_edges(&at1, &moved, &edges), vec![(1, 2)]);
    assert_untouched_off(&at1, &moved, n, &[1, 2]);
    assert_eq!(region(&moved), vec![2]);
    assert_center_carries_norm(&moved, 2);
    moved.validate_ortho_consistency().unwrap();
    let full = at1
        .clone()
        .canonicalize([2], CanonicalizationOptions::forced())
        .unwrap();
    assert!(relative_distance(&input, &moved) < 1e-12);
    assert!(relative_distance(&full, &moved) < 1e-12);
}

#[test]
fn non_canonical_input_and_forced_call_sweep_every_edge() {
    let n = 8;
    let edges = chain_edges(n);
    let input = random_tree(n, &edges, 4, 14);

    let at4 = input
        .clone()
        .canonicalize([4], CanonicalizationOptions::default())
        .unwrap();
    assert_eq!(rewritten_edges(&input, &at4, &edges), edges);

    let at3 = input
        .clone()
        .canonicalize([3], CanonicalizationOptions::default())
        .unwrap();
    let forced = at3
        .clone()
        .canonicalize([4], CanonicalizationOptions::forced())
        .unwrap();
    assert_eq!(rewritten_edges(&at3, &forced, &edges), edges);
    assert_center_carries_norm(&forced, 4);

    let comb = comb_edges();
    let comb_input = random_tree(12, &comb, 3, 15);
    let comb_at1 = comb_input
        .clone()
        .canonicalize([1], CanonicalizationOptions::default())
        .unwrap();
    assert_eq!(rewritten_edges(&comb_input, &comb_at1, &comb), comb);
    let comb_forced = comb_at1
        .clone()
        .canonicalize([2], CanonicalizationOptions::forced())
        .unwrap();
    assert_eq!(rewritten_edges(&comb_at1, &comb_forced, &comb), comb);
}

#[test]
fn lu_form_keeps_the_full_sweep() {
    let n = 6;
    let edges = chain_edges(n);
    let options = CanonicalizationOptions::default().with_form(CanonicalForm::LU);
    let at2 = random_tree(n, &edges, 3, 16)
        .canonicalize([2], options)
        .unwrap();
    let moved = at2.clone().canonicalize([3], options).unwrap();
    assert_eq!(rewritten_edges(&at2, &moved, &edges), edges);
    assert!(relative_distance(&at2, &moved) < 1e-12);
}

#[test]
fn multi_node_regions_sweep_the_old_region_internal_edges() {
    let n = 8;
    let edges = chain_edges(n);
    let input = random_tree(n, &edges, 4, 17);
    let at3 = input
        .clone()
        .canonicalize([3], CanonicalizationOptions::default())
        .unwrap();

    // Growing the region to {3, 4} needs no factorization.
    let at34 = at3
        .clone()
        .canonicalize([3, 4], CanonicalizationOptions::default())
        .unwrap();
    assert!(rewritten_edges(&at3, &at34, &edges).is_empty());
    assert_untouched_off(&at3, &at34, n, &[]);
    assert_eq!(region(&at34), vec![3, 4]);
    at34.validate_ortho_consistency().unwrap();

    // Shrinking to {4} sweeps the old region's internal edge 3 -> 4 only.
    let at4 = at34
        .clone()
        .canonicalize([4], CanonicalizationOptions::default())
        .unwrap();
    assert_eq!(rewritten_edges(&at34, &at4, &edges), vec![(3, 4)]);
    assert_center_carries_norm(&at4, 4);

    // Leaving {3, 4} for {5} sweeps 3 -> 4 and 4 -> 5.
    let at5 = at34
        .clone()
        .canonicalize([5], CanonicalizationOptions::default())
        .unwrap();
    assert_eq!(rewritten_edges(&at34, &at5, &edges), vec![(3, 4), (4, 5)]);
    assert_untouched_off(&at34, &at5, n, &[3, 4, 5]);
    assert_center_carries_norm(&at5, 5);
    assert!(relative_distance(&input, &at5) < 1e-12);
}

#[test]
fn missing_orientation_falls_back_to_sweeping_that_edge() {
    let n = 6;
    let edges = chain_edges(n);
    let mut at2 = random_tree(n, &edges, 3, 18)
        .canonicalize([2], CanonicalizationOptions::default())
        .unwrap();
    // Forget the orientation of the far bond 0 - 1: it and every edge between
    // it and the new center must be swept again.
    let far = bond(&at2, (0, 1));
    at2.set_ortho_towards(&far, None);

    let moved = at2
        .clone()
        .canonicalize([3], CanonicalizationOptions::default())
        .unwrap();
    assert_eq!(
        rewritten_edges(&at2, &moved, &edges),
        vec![(0, 1), (1, 2), (2, 3)]
    );
    assert_center_carries_norm(&moved, 3);
}

#[test]
fn session_move_factorizes_only_the_path() {
    let n = 8;
    let edges = chain_edges(n);
    let input = random_tree(n, &edges, 4, 19);
    let mut backend = CpuBackend::with_threads(1).unwrap();
    let mut session = tensor4all_tensorbackend::explicit::Session::new(backend.engine_mut());

    let at3 = input
        .clone()
        .canonicalize_on_session([3], CanonicalizationOptions::default(), &mut session)
        .unwrap();
    assert_eq!(rewritten_edges(&input, &at3, &edges), edges);

    let moved = at3
        .clone()
        .canonicalize_on_session([4], CanonicalizationOptions::default(), &mut session)
        .unwrap();
    assert_eq!(rewritten_edges(&at3, &moved, &edges), vec![(3, 4)]);
    assert_untouched_off(&at3, &moved, n, &[3, 4]);
    assert_center_carries_norm(&moved, 4);

    let forced = at3
        .clone()
        .canonicalize_on_session([4], CanonicalizationOptions::forced(), &mut session)
        .unwrap();
    assert_eq!(rewritten_edges(&at3, &forced, &edges), edges);
    assert!(relative_distance(&input, &moved) < 1e-12);
}

#[test]
fn shared_center_move_goes_to_the_nearest_region_node() {
    let n = 8;
    let edges = chain_edges(n);
    let input = random_tree(n, &edges, 4, 20);
    let at2 = input
        .clone()
        .canonicalize([2], CanonicalizationOptions::default())
        .unwrap();

    let mut moved = at2.clone();
    moved.move_center_towards_region(&[6, 5], "test").unwrap();
    assert_eq!(region(&moved), vec![5]);
    assert_eq!(
        rewritten_edges(&at2, &moved, &edges),
        vec![(2, 3), (3, 4), (4, 5)]
    );
    assert_untouched_off(&at2, &moved, n, &[2, 3, 4, 5]);
    assert_center_carries_norm(&moved, 5);
    assert!(relative_distance(&input, &moved) < 1e-12);

    // Overlap with the current region: no-op.
    let mut same = moved.clone();
    same.move_center_towards_region(&[5, 6], "test").unwrap();
    assert!(rewritten_edges(&moved, &same, &edges).is_empty());

    // Errors.
    let mut plain = input.clone();
    let err = plain.move_center_towards_region(&[1], "test").unwrap_err();
    assert!(err.to_string().contains("not canonicalized"));
    let err = moved.move_center_towards_region(&[], "test").unwrap_err();
    assert!(err.to_string().contains("empty region"));
}

#[test]
fn replace_tensor_invalidates_the_recorded_directions() {
    use tensor4all_core::AnyScalar;

    let n = 6;
    let edges = chain_edges(n);
    let mut at2 = random_tree(n, &edges, 3, 21)
        .canonicalize([2], CanonicalizationOptions::default())
        .unwrap();

    // Break the isometry at the far end of the chain: site 0 no longer carries
    // a unit-norm factor, but its recorded direction still points at 1.
    let node0 = at2.node_index(&0).unwrap();
    let tripled = at2
        .tensor(node0)
        .unwrap()
        .scale(AnyScalar::new_real(3.0))
        .unwrap();
    at2.replace_tensor(node0, tripled).unwrap();
    assert!(!at2.is_canonicalized());
    assert_eq!(at2.canonical_form(), None);
    assert!(at2.tensor(at2.node_index(&1).unwrap()).is_some());
    let dense = at2.to_dense().unwrap();
    let dense_norm = dense.norm().unwrap();

    // A non-forced move may not trust the recorded directions any more: it
    // sweeps the edge out of the mutated node and the centre carries the whole
    // (tripled) norm again.
    let moved = at2
        .clone()
        .canonicalize([3], CanonicalizationOptions::default())
        .unwrap();
    assert_eq!(region(&moved), vec![3]);
    assert!(rewritten_edges(&at2, &moved, &edges).contains(&(0, 1)));
    assert_center_carries_norm(&moved, 3);
    let healed = moved.to_dense().unwrap();
    assert!(healed.distance(&dense).unwrap() / dense_norm < 1e-12);
    assert!(
        (moved
            .tensor(moved.node_index(&3).unwrap())
            .unwrap()
            .norm()
            .unwrap()
            - dense_norm)
            .abs()
            / dense_norm
            < 1e-12
    );
}
