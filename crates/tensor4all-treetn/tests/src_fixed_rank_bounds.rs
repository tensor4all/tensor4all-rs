use tensor4all_core::DynIndex;
use tensor4all_treetn::contraction::{contract, ContractionOptions, SrcOptions};

use crate::{
    src_error_check::fixed_indices,
    src_stopping::{sum_of_products, Network},
};

const NODES: usize = 10;
const MAX_RANK: usize = 64;

fn side_of_cut(edges: &[(usize, usize)], edge: usize) -> Vec<usize> {
    let (a, b) = edges[edge];
    let mut side = vec![a];
    let mut pending = vec![(a, b)];
    while let Some((node, parent)) = pending.pop() {
        for &(x, y) in edges {
            let neighbor = if x == node {
                y
            } else if y == node {
                x
            } else {
                continue;
            };
            if neighbor != parent {
                side.push(neighbor);
                pending.push((neighbor, node));
            }
        }
    }
    side
}

fn spiked_state(sites: &[DynIndex], edges: &[(usize, usize)]) -> Network {
    let sites: Vec<_> = sites.iter().map(|i| vec![i.clone()]).collect();
    sum_of_products(&sites, edges, 12, |term, node, bit| {
        if term == 0 {
            return 0.5_f64.sqrt();
        }
        let pattern = term * 23;
        if term <= 4 {
            let gain = if node == 0 { 0.1 } else { 1.0 };
            return gain * f64::from((pattern >> node) & 1 == bit);
        }
        let amplitude = if node == 0 {
            0.52_f64.powi(term as i32)
        } else {
            1.0
        };
        let sign = if (pattern >> node) & bit == 0 {
            1.0
        } else {
            -1.0
        };
        0.5_f64.sqrt() * amplitude * sign
    })
}

fn identity(input: &[DynIndex], output: &[DynIndex], edges: &[(usize, usize)]) -> Network {
    let legs: Vec<_> = input
        .iter()
        .zip(output)
        .map(|(i, o)| vec![i.clone(), o.clone()])
        .collect();
    sum_of_products(&legs, edges, 1, |_, _, s| f64::from(s == 0 || s == 3))
}

#[test]
fn fixed_src_caps_bonds_at_the_output_cut_dimension() {
    let a = fixed_indices(0, NODES as u64, 2);
    let b: Vec<_> = a.iter().map(DynIndex::prime).collect();
    for branched in [false, true] {
        let edges: Vec<_> = (1..NODES)
            .map(|node| (if branched && node == 5 { 3 } else { node - 1 }, node))
            .collect();
        let initial = spiked_state(&a, &edges);
        let exact = spiked_state(&b, &edges).to_dense().unwrap();
        let op = identity(&a, &b, &edges);
        for seed in 0..5 {
            let options = ContractionOptions::src()
                .with_max_bond_dim(MAX_RANK)
                .with_src_options(SrcOptions::fixed().with_seed(seed));
            let result = contract(&initial, &op, &0, options).unwrap();
            let relative_error = exact.distance(&result.to_dense().unwrap()).unwrap();
            assert!(relative_error < 1e-10, "seed {seed}: {relative_error:e}");
            for (edge, &(left, right)) in edges.iter().enumerate() {
                let left_sites = side_of_cut(&edges, edge).len();
                let bound = 1 << left_sites.min(NODES - left_sites);
                let result_edge = result.edge_between(&left, &right).unwrap();
                let bond = result.bond_index(result_edge).unwrap().dim;
                assert!(
                    bond <= bound,
                    "branched={branched}, seed={seed}, edge={left}->{right}: bond={bond}, bound={bound}"
                );
            }
        }
    }
}
