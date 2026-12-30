use std::hint::black_box;
use std::time::Duration;

use criterion::{criterion_group, criterion_main, Criterion};
use tensor4all_core::{DynIndex, IdxTensor};
use tensor4all_treeaci::{
    hadamard_many, hadamard_many_with_error_check, TreeAciOptions, TreeAciProductErrorCheck,
};
use tensor4all_treetn::TreeTN;

fn input_tree(
    sites: &[DynIndex],
    branching: bool,
    input: usize,
    bond_dim: usize,
) -> TreeTN<IdxTensor, usize> {
    let nodes = sites.len();
    let mut neighbors = vec![Vec::new(); nodes];
    let mut bonds = Vec::with_capacity(nodes.saturating_sub(1));
    for node in 1..nodes {
        let parent = if branching { (node - 1) / 2 } else { node - 1 };
        neighbors[node].push(parent);
        neighbors[parent].push(node);
        bonds.push((
            (parent.min(node), parent.max(node)),
            DynIndex::new_dyn(bond_dim),
        ));
    }
    let bond_by_edge = bonds
        .into_iter()
        .collect::<std::collections::BTreeMap<_, _>>();
    let tensors = (0..nodes)
        .map(|node| {
            neighbors[node].sort_unstable();
            let mut indices = vec![sites[node].clone()];
            for neighbor in &neighbors[node] {
                indices.push(bond_by_edge[&(node.min(*neighbor), node.max(*neighbor))].clone());
            }
            let elements = 2 * bond_dim.pow(neighbors[node].len() as u32);
            let values = (0..elements)
                .map(|flat| {
                    let numerator = (flat * 13 + node * 7 + input * 5) % 19;
                    0.5 + f64::from(numerator as u32) / 19.0
                })
                .collect();
            IdxTensor::from_dense(indices, values).unwrap()
        })
        .collect();
    TreeTN::from_tensors(tensors, (0..nodes).collect()).unwrap()
}

fn inputs(nodes: usize, branching: bool, bond_dim: usize) -> Vec<TreeTN<IdxTensor, usize>> {
    let sites = (0..nodes).map(|_| DynIndex::new_dyn(2)).collect::<Vec<_>>();
    let first = input_tree(&sites, branching, 0, bond_dim);
    let second = input_tree(&sites, branching, 1, bond_dim);
    vec![first, second]
}

fn benchmark_product_error_check(criterion: &mut Criterion) {
    let chain = inputs(16, false, 2);
    let branch = inputs(15, true, 2);
    let high_rank_branch = inputs(15, true, 8);
    let options = TreeAciOptions {
        tolerance: 1.0e-8,
        max_bond_dim: Some(8),
        max_sweeps: 8,
        min_sweeps: 2,
        ..TreeAciOptions::default()
    };
    let check = TreeAciProductErrorCheck {
        n_probes: 10,
        relative_tolerance: 1.0e6,
    };
    let mut group = criterion.benchmark_group("product_error_check");
    group.sample_size(15);
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(3));

    group.bench_function("chain-disabled", |bencher| {
        bencher.iter(|| black_box(hadamard_many::<f64, _>(black_box(&chain), &options).unwrap()))
    });
    group.bench_function("chain-enabled", |bencher| {
        bencher.iter(|| {
            black_box(
                hadamard_many_with_error_check::<f64, _>(black_box(&chain), &options, &check)
                    .unwrap(),
            )
        })
    });
    group.bench_function("binary-tree-disabled", |bencher| {
        bencher.iter(|| black_box(hadamard_many::<f64, _>(black_box(&branch), &options).unwrap()))
    });
    group.bench_function("binary-tree-enabled", |bencher| {
        bencher.iter(|| {
            black_box(
                hadamard_many_with_error_check::<f64, _>(black_box(&branch), &options, &check)
                    .unwrap(),
            )
        })
    });
    group.bench_function("binary-tree-bond-8-disabled", |bencher| {
        bencher.iter(|| {
            black_box(hadamard_many::<f64, _>(black_box(&high_rank_branch), &options).unwrap())
        })
    });
    group.bench_function("binary-tree-bond-8-enabled", |bencher| {
        bencher.iter(|| {
            black_box(
                hadamard_many_with_error_check::<f64, _>(
                    black_box(&high_rank_branch),
                    &options,
                    &check,
                )
                .unwrap(),
            )
        })
    });
    group.finish();
}

criterion_group!(benches, benchmark_product_error_check);
criterion_main!(benches);
