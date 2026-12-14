//! Session applications of partial operators on spectator geometries that the
//! review of #1608 found unsupported: a two-node chain with one spectator, gap
//! (Steiner) nodes between operator nodes, and multi-site spectator nodes.
//! Every method must reproduce the exact (Naive) application.

use super::*;

struct Values(u64);
impl Values {
    fn take(&mut self, n: usize) -> Vec<f64> {
        (0..n)
            .map(|_| {
                self.0 = self
                    .0
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((self.0 >> 11) as f64 / (1u64 << 53) as f64) - 0.5
            })
            .collect()
    }
}

/// A dense tensor of deterministic values, complex when `complex` is set.
fn random_tensor(indices: Vec<DynIndex>, values: &mut Values, complex: bool) -> IdxTensor {
    let size = indices.iter().map(|index| index.dim()).product();
    if complex {
        let (re, im) = (values.take(size), values.take(size));
        let data = re
            .into_iter()
            .zip(im)
            .map(|(re, im)| num_complex::Complex64::new(re, im))
            .collect::<Vec<_>>();
        IdxTensor::from_dense(indices, data).unwrap()
    } else {
        IdxTensor::from_dense(indices, values.take(size)).unwrap()
    }
}

/// A tree on nodes `n0..` with the given edges; node `i` carries `sites[i]` sites.
fn tree(
    sites: &[usize],
    edges: &[(usize, usize)],
    seed: u64,
    complex: bool,
) -> (TreeTN<IdxTensor, String>, Vec<Vec<DynIndex>>) {
    let mut values = Values(seed);
    let site_indices: Vec<Vec<DynIndex>> = sites
        .iter()
        .map(|&count| (0..count).map(|_| make_index(2)).collect())
        .collect();
    let bonds: Vec<DynIndex> = edges.iter().map(|_| make_index(2)).collect();
    let mut tensors = Vec::new();
    for (node, own) in site_indices.iter().enumerate() {
        let mut indices = own.clone();
        for (edge, &(a, b)) in edges.iter().enumerate() {
            if a == node || b == node {
                indices.push(bonds[edge].clone());
            }
        }
        tensors.push(random_tensor(indices, &mut values, complex));
    }
    let names = (0..sites.len()).map(|i| format!("n{i}")).collect();
    (TreeTN::from_tensors(tensors, names).unwrap(), site_indices)
}

fn chain_edges(n: usize) -> Vec<(usize, usize)> {
    (1..n).map(|i| (i - 1, i)).collect()
}

/// A dense random operator on the first site of each listed node, as a chain
/// MPO over those nodes in order.
fn operator(
    nodes: &[usize],
    site_indices: &[Vec<DynIndex>],
    seed: u64,
) -> LinearOperator<IdxTensor, String> {
    let mut values = Values(seed);
    let bonds: Vec<DynIndex> = (1..nodes.len()).map(|_| make_index(2)).collect();
    let mut tensors = Vec::new();
    let mut inputs = HashMap::new();
    let mut outputs = HashMap::new();
    for (position, &node) in nodes.iter().enumerate() {
        let input = make_index(2);
        let output = make_index(2);
        let mut indices = vec![input.clone(), output.clone()];
        if position > 0 {
            indices.push(bonds[position - 1].clone());
        }
        if position < bonds.len() {
            indices.push(bonds[position].clone());
        }
        tensors.push(random_tensor(indices, &mut values, false));
        let name = format!("n{node}");
        inputs.insert(
            name.clone(),
            IndexMapping {
                true_index: site_indices[node][0].clone(),
                internal_index: input,
            },
        );
        outputs.insert(
            name,
            IndexMapping {
                true_index: site_indices[node][0].clone(),
                internal_index: output,
            },
        );
    }
    let names = nodes.iter().map(|node| format!("n{node}")).collect();
    LinearOperator::new(
        TreeTN::from_tensors(tensors, names).unwrap(),
        inputs,
        outputs,
    )
    .unwrap()
}

/// Apply `operator` on `op_nodes` of the tree with every method on an explicit
/// session and compare each result with the implicit Naive application.
fn check(
    label: &str,
    sites: &[usize],
    edges: &[(usize, usize)],
    op_nodes: &[usize],
    complex: bool,
) {
    let (state, site_indices) = tree(sites, edges, 7, complex);
    let operator = operator(op_nodes, &site_indices, 11);
    let reference =
        crate::operator::apply_linear_operator(&operator, &state, ApplyOptions::naive())
            .unwrap()
            .to_dense()
            .unwrap();
    let scale = reference.norm().unwrap();
    let exact_fit = ApplyOptions {
        svd_policy: Some(SvdTruncationPolicy::new(0.0)),
        max_bond_dim: None,
        ..ApplyOptions::fit()
    };
    // A bond cap of 8 exceeds every exact rank here, so each method is exact.
    for (name, options) in [
        ("Naive", ApplyOptions::naive()),
        ("Zip-up", ApplyOptions::zipup().with_max_bond_dim(8)),
        ("Fit", ApplyOptions::fit().with_max_bond_dim(8)),
        ("Fit without truncation", exact_fit),
        ("SRC", ApplyOptions::src().with_max_bond_dim(8)),
    ] {
        let mut engine = tensor4all_tensorbackend::CpuEngine::serial();
        let mut session = tensor4all_tensorbackend::explicit::Session::new(&mut engine);
        let result = crate::operator::apply_linear_operator_on_session(
            &operator,
            &state,
            options,
            &mut session,
        )
        .unwrap_or_else(|error| panic!("{label}, {name}: {error}"));
        let error = result
            .to_dense()
            .unwrap()
            .sub(&reference)
            .unwrap()
            .norm()
            .unwrap();
        assert!(
            error <= 1e-12 * scale,
            "{label}, {name}: error {error:e} against scale {scale:e}"
        );
    }
}

#[test]
fn a_two_node_chain_with_one_spectator() {
    check("two nodes", &[1, 1], &chain_edges(2), &[0], false);
}

#[test]
fn a_spectator_leaf_on_a_chain_and_off_a_hub() {
    check("chain leaf", &[1, 1, 1], &chain_edges(3), &[0, 1], false);
    let star = [(0, 1), (1, 2), (1, 3)];
    check("leaf off the hub", &[1, 1, 1, 1], &star, &[0, 1, 2], false);
}

#[test]
fn gap_nodes_between_operator_nodes() {
    for complex in [false, true] {
        check("one gap", &[1, 1, 1], &chain_edges(3), &[0, 2], complex);
        check("two gaps", &[1, 1, 1, 1], &chain_edges(4), &[0, 3], complex);
        check(
            "two multi-site gaps",
            &[1, 2, 2, 1],
            &chain_edges(4),
            &[0, 3],
            complex,
        );
    }
    // The hub is a gap between n0 and n2, and n3 is a spectator leaf.
    let star = [(0, 1), (1, 2), (1, 3)];
    check("gap hub", &[1, 1, 1, 1], &star, &[0, 2], false);
}

#[test]
fn a_multi_site_spectator_node() {
    check(
        "multi-site spectator",
        &[1, 1, 2],
        &chain_edges(3),
        &[0, 1],
        false,
    );
}

/// Relative distance between the session and the implicit Zip-up with a
/// one-dimensional bond cap, and the implicit truncation error against the
/// exact image (so the cap is known to bite).
fn zipup_cap_one(
    sites: &[usize],
    edges: &[(usize, usize)],
    op_nodes: &[usize],
    complex: bool,
) -> (f64, f64) {
    let (state, site_indices) = tree(sites, edges, 7, complex);
    let operator = operator(op_nodes, &site_indices, 11);
    let exact = crate::operator::apply_linear_operator(&operator, &state, ApplyOptions::naive())
        .unwrap()
        .to_dense()
        .unwrap();
    let scale = exact.norm().unwrap();
    let implicit = crate::operator::apply_linear_operator(
        &operator,
        &state,
        ApplyOptions::zipup().with_max_bond_dim(1),
    )
    .unwrap()
    .to_dense()
    .unwrap();
    let mut engine = tensor4all_tensorbackend::CpuEngine::serial();
    let mut session = tensor4all_tensorbackend::explicit::Session::new(&mut engine);
    let session_result = crate::operator::apply_linear_operator_on_session(
        &operator,
        &state,
        ApplyOptions::zipup().with_max_bond_dim(1),
        &mut session,
    )
    .unwrap()
    .to_dense()
    .unwrap();
    let route_gap = session_result.sub(&implicit).unwrap().norm().unwrap() / scale;
    let truncation = implicit.sub(&exact).unwrap().norm().unwrap() / scale;
    (route_gap, truncation)
}

/// #1655: with a spectator identity between the operator's dense nodes the
/// session Zip-up used to leave the operator uncanonicalized and truncated
/// against a non-orthonormal environment. It must now truncate exactly as the
/// implicit route does.
#[test]
fn session_zipup_matches_the_implicit_route_across_a_spectator_identity() {
    let star = [(0, 1), (1, 2), (1, 3)];
    let comb = [(0, 1), (1, 2), (2, 3), (2, 4)];
    for complex in [false, true] {
        for (label, sites, edges, op_nodes) in [
            (
                "chain, one spectator",
                vec![1, 1, 1],
                chain_edges(3),
                vec![0, 2],
            ),
            (
                "chain, two spectators",
                vec![1, 1, 1, 1],
                chain_edges(4),
                vec![0, 3],
            ),
            (
                "chain, multi-site spectators",
                vec![1, 2, 2, 1],
                chain_edges(4),
                vec![0, 3],
            ),
            (
                "chain, identity leaf behind a dense source",
                vec![1, 1, 1, 1],
                chain_edges(4),
                vec![0, 2],
            ),
            (
                "star, spectator hub",
                vec![1, 1, 1, 1],
                star.to_vec(),
                vec![0, 2],
            ),
            (
                "comb, spectator before a branch",
                vec![1, 1, 1, 1, 1],
                comb.to_vec(),
                vec![0, 2],
            ),
        ] {
            let (route_gap, truncation) = zipup_cap_one(&sites, &edges, &op_nodes, complex);
            eprintln!("{label} (complex={complex}): session-implicit {route_gap:e}, truncation {truncation:e}");
            assert!(truncation > 1e-6, "{label}: the bond cap does not truncate");
            assert!(
                route_gap < 1e-12,
                "{label} (complex={complex}): session and implicit Zip-up differ by {route_gap:e}"
            );
        }
    }
}

/// The sweep relabels `R` across a spectator and keeps it a compact identity of
/// the new bond dimension; it never forms a dense identity.
#[test]
fn the_session_sweep_keeps_the_spectator_identity_compact() {
    for complex in [false, true] {
        let (state, site_indices) = tree(&[1, 2, 1], &chain_edges(3), 7, complex);
        let operator = operator(&[0, 2], &site_indices, 11);
        let mut engine = tensor4all_tensorbackend::CpuEngine::serial();
        let mut session = tensor4all_tensorbackend::explicit::Session::new(&mut engine);
        let (extended, identity_nodes) =
            super::super::extend_operator_to_full_space_on_session(&operator, &state, &mut session)
                .unwrap();
        let mut mpo = extended.mpo.clone();
        let before = mpo.to_dense().unwrap();
        mpo.canonicalize_impl_on_session_skipping_nodes(
            ["n0".to_string()],
            crate::algorithm::CanonicalForm::Unitary,
            "test",
            &identity_nodes,
            &mut session,
        )
        .unwrap();
        // The operator is unchanged; only its gauge moved.
        let after = mpo.to_dense().unwrap();
        assert!(after.sub(&before).unwrap().norm().unwrap() <= 1e-12 * before.norm().unwrap());

        let spectator = mpo.node_index(&"n1".to_string()).unwrap();
        let tensor = mpo.tensor(spectator).unwrap();
        let pairs = &identity_nodes["n1"];
        // Two site pairs (four legs) and the two bonds, with equal bond dimension.
        assert_eq!(tensor.external_indices().len(), 2 * pairs.len() + 2);
        assert_ne!(tensor.storage_kind(), StorageKind::Dense);
        let bonds: Vec<usize> = tensor
            .external_indices()
            .iter()
            .filter(|index| !pairs.iter().any(|(a, b)| a == *index || b == *index))
            .map(|index| index.dim())
            .collect();
        assert_eq!(bonds.len(), 2);
        assert_eq!(bonds[0], bonds[1]);
    }
}

/// A dense source whose sweep edge leads to an identity that is not a
/// degree-two chain (here an identity leaf) is still factorized toward it. The
/// final Zip-up result cannot show this (the bond to the leaf has dimension
/// one), so the sweep is checked directly: the gauge of the dense source must
/// move onto the edge into the identity leaf.
#[test]
fn the_session_sweep_still_canonicalizes_a_dense_source_next_to_an_identity_leaf() {
    for complex in [false, true] {
        let (state, site_indices) = tree(&[1, 1, 1, 1], &chain_edges(4), 7, complex);
        let operator = operator(&[0, 2], &site_indices, 11);
        let mut engine = tensor4all_tensorbackend::CpuEngine::serial();
        let mut session = tensor4all_tensorbackend::explicit::Session::new(&mut engine);
        let (extended, identity_nodes) =
            super::super::extend_operator_to_full_space_on_session(&operator, &state, &mut session)
                .unwrap();
        assert!(identity_nodes.contains_key("n3"), "n3 is the identity leaf");
        let mut mpo = extended.mpo.clone();
        let before = mpo.to_dense().unwrap();
        mpo.canonicalize_impl_on_session_skipping_nodes(
            ["n3".to_string()],
            crate::algorithm::CanonicalForm::Unitary,
            "test",
            &identity_nodes,
            &mut session,
        )
        .unwrap();
        let after = mpo.to_dense().unwrap();
        assert!(after.sub(&before).unwrap().norm().unwrap() <= 1e-12 * before.norm().unwrap());

        // The dense source n2 was factorized toward the identity leaf n3.
        let edge = mpo
            .edge_between(&"n2".to_string(), &"n3".to_string())
            .unwrap();
        assert_eq!(
            mpo.ortho_towards_node(edge),
            Some(&"n3".to_string()),
            "complex={complex}: the dense source next to the identity leaf was not swept"
        );
    }
}
