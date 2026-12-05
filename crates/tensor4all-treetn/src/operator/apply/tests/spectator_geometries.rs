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
