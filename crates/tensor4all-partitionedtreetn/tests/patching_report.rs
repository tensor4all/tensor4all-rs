//! Discarded-norm and cap-share reports of `add_with_patching_with_report` and
//! `contract_adaptive_with_report` (#1937).

use num_complex::Complex64;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use tensor4all_core::{DiscardedNorm, DynIndex, IdxTensor, TensorElement};
use tensor4all_partitionedtreetn::{
    add_with_patching, add_with_patching_with_report, contract_adaptive,
    contract_adaptive_with_report, BudgetAllocation, PartitionedTreeTN, PatchSplitStrategy,
    PatchingOptions, PatchingReport, Projector, SubDomainTreeTN,
};
use tensor4all_treetn::{
    contraction::{ContractionMethod, ContractionOptions},
    TreeTN,
};

fn real_scalar(value: f64, _k: usize) -> f64 {
    value
}

fn complex_scalar(value: f64, k: usize) -> Complex64 {
    let angle = 0.37 * (k as f64) + 0.19;
    Complex64::from_polar(value, angle)
}

fn real_unit(value: f64) -> f64 {
    value
}

fn complex_unit(value: f64) -> Complex64 {
    Complex64::new(value, 0.0)
}

/// `[patch_site, row, bond] -- [bond, col]` with `patch_site = 0` fixed, so
/// `patch_order = [patch_site]` leaves no split candidate and the matrix over
/// `(row, col)` has the exact given singular values.
fn diagonal_two_site_patch<T: TensorElement>(
    singular_values: &[f64],
    scalar: fn(f64, usize) -> T,
) -> (SubDomainTreeTN<usize>, DynIndex, DynIndex, DynIndex) {
    let dim = singular_values.len();
    let (patch_site, row, col, bond) = (
        DynIndex::new_dyn(1),
        DynIndex::new_dyn(dim),
        DynIndex::new_dyn(dim),
        DynIndex::new_dyn(dim),
    );
    let mut left_data = vec![scalar(0.0, 0); dim * dim];
    let mut right_data = vec![scalar(0.0, 0); dim * dim];
    for (k, &value) in singular_values.iter().enumerate() {
        left_data[k * (dim + 1)] = scalar(1.0, 0);
        right_data[k * (dim + 1)] = scalar(value, k);
    }
    let left = IdxTensor::from_dense(
        vec![patch_site.clone(), row.clone(), bond.clone()],
        left_data,
    )
    .unwrap();
    let right = IdxTensor::from_dense(vec![bond, col.clone()], right_data).unwrap();
    let tree = TreeTN::from_tensors(vec![left, right], vec![0, 1]).unwrap();
    let patch = SubDomainTreeTN::new(
        tree,
        Projector::from_pairs([(patch_site.clone(), 0)]).unwrap(),
    )
    .unwrap();
    (patch, patch_site, row, col)
}

/// Identity operator on every site of a tree, keeping the tree's node names.
/// Returns `(operator_partition, output_to_input_pairs)`.
fn tree_identity_operator<T: TensorElement>(
    tree: &TreeTN<IdxTensor, usize>,
    unit: fn(f64) -> T,
) -> (PartitionedTreeTN<usize>, Vec<(DynIndex, DynIndex)>) {
    let mut nodes: Vec<usize> = tree.node_names();
    nodes.sort();
    let mut edges: Vec<(usize, usize)> = Vec::new();
    for (i, &u) in nodes.iter().enumerate() {
        for &v in &nodes[i + 1..] {
            if tree.edge_between(&u, &v).is_some() {
                edges.push((u, v));
            }
        }
    }
    let mut out_to_in = Vec::new();
    let mut indices_per_node: Vec<Vec<DynIndex>> = nodes
        .iter()
        .map(|name| {
            let sites = tree.node_site_indices(name).unwrap();
            let mut node_indices = Vec::with_capacity(sites.len() * 2);
            for site in sites {
                let out = DynIndex::new_dyn(site.dim);
                out_to_in.push((out.clone(), site.clone()));
                node_indices.push(out);
                node_indices.push(site);
            }
            node_indices
        })
        .collect();
    let site_counts: Vec<usize> = indices_per_node.iter().map(|v| v.len() / 2).collect();
    for (u, v) in edges {
        let bond = DynIndex::new_bond(1).unwrap();
        let ui = nodes.iter().position(|&n| n == u).unwrap();
        let vi = nodes.iter().position(|&n| n == v).unwrap();
        indices_per_node[ui].push(bond.clone());
        indices_per_node[vi].push(bond);
    }
    let edge_tensors = indices_per_node
        .into_iter()
        .zip(site_counts)
        .map(|(indices, n_sites)| {
            let dims: Vec<usize> = indices.iter().map(|idx| idx.dim).collect();
            let len: usize = dims.iter().product();
            let mut data = vec![unit(0.0); len];
            // Fill identity over each `(out_i, in_i)` pair in column-major order.
            let mut strides = vec![1usize; dims.len()];
            for i in 1..dims.len() {
                strides[i] = strides[i - 1] * dims[i - 1];
            }
            let site_dims: Vec<usize> = (0..n_sites).map(|i| dims[2 * i]).collect();
            let total_combos: usize = site_dims.iter().product();
            for combo in 0..total_combos {
                let mut rem = combo;
                let mut flat = 0usize;
                for (i, &dim) in site_dims.iter().enumerate() {
                    let coord = rem % dim;
                    rem /= dim;
                    flat += coord * (strides[2 * i] + strides[2 * i + 1]);
                }
                data[flat] = unit(1.0);
            }
            IdxTensor::from_dense(indices, data).unwrap()
        })
        .collect();
    let op_tree = TreeTN::from_tensors(edge_tensors, nodes).unwrap();
    (
        PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(op_tree).unwrap()).unwrap(),
        out_to_in,
    )
}

fn dense_distance(
    exact: &TreeTN<IdxTensor, usize>,
    approx: &PartitionedTreeTN<usize>,
) -> (f64, f64) {
    dense_distance_reindexed(exact, approx, &[])
}

fn dense_distance_reindexed(
    exact: &TreeTN<IdxTensor, usize>,
    approx: &PartitionedTreeTN<usize>,
    out_to_in: &[(DynIndex, DynIndex)],
) -> (f64, f64) {
    let exact_dense = exact.to_dense().unwrap();
    let mut approx_dense = approx.to_treetn().unwrap().to_dense().unwrap();
    for (out, input) in out_to_in {
        approx_dense = approx_dense.replaceind(out, input).unwrap();
    }
    let exact_norm = exact_dense.norm().unwrap();
    let dist = exact_dense.sub(&approx_dense).unwrap().norm().unwrap();
    (dist, exact_norm)
}

fn assert_same_partition<T: TensorElement + PartialEq + std::fmt::Debug>(
    actual: &PartitionedTreeTN<usize>,
    expected: &PartitionedTreeTN<usize>,
) {
    assert_eq!(actual.len(), expected.len());
    for (projector, patch) in expected.iter() {
        let got = actual.get(projector).expect("same projector");
        assert_eq!(
            got.data().to_dense().unwrap().to_vec::<T>().unwrap(),
            patch.data().to_dense().unwrap().to_vec::<T>().unwrap(),
            "patch under {projector:?} differs"
        );
    }
}

fn random_tree<T: TensorElement>(
    edges: &[(usize, usize)],
    site_dim: usize,
    bond_dim: usize,
    seed: u64,
    from_rng: fn(&mut ChaCha8Rng) -> T,
) -> (TreeTN<IdxTensor, usize>, Vec<DynIndex>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let max_node = edges.iter().flat_map(|&(u, v)| [u, v]).max().unwrap_or(0);
    let names: Vec<usize> = (0..=max_node).collect();
    let sites: Vec<DynIndex> = names.iter().map(|_| DynIndex::new_dyn(site_dim)).collect();
    let mut indices_per_node: Vec<Vec<DynIndex>> =
        sites.iter().map(|site| vec![site.clone()]).collect();
    for &(u, v) in edges {
        let bond = DynIndex::new_dyn(bond_dim);
        indices_per_node[u].push(bond.clone());
        indices_per_node[v].push(bond);
    }
    let tensors = indices_per_node
        .into_iter()
        .map(|indices| {
            let len: usize = indices.iter().map(|idx| idx.dim).product();
            let data: Vec<T> = (0..len).map(|_| from_rng(&mut rng)).collect();
            IdxTensor::from_dense(indices, data).unwrap()
        })
        .collect();
    (TreeTN::from_tensors(tensors, names).unwrap(), sites)
}

fn rng_real(rng: &mut ChaCha8Rng) -> f64 {
    rng.random_range(-1.0..1.0)
}

fn rng_complex(rng: &mut ChaCha8Rng) -> Complex64 {
    Complex64::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0))
}

fn add_known_singular_values_case<T: TensorElement + PartialEq + std::fmt::Debug>(
    scalar: fn(f64, usize) -> T,
) {
    let singular_values = [1.0, 0.5, 0.25, 1e-6];
    let exact_norm = singular_values.iter().rev().copied().fold(0.0, f64::hypot);
    let (patch, patch_site, _, _) = diagonal_two_site_patch(&singular_values, scalar);
    let tree = patch.data().clone();
    // Relative squared tail-sum cutoff between (1e-6 / norm)^2 and (0.25 / norm)^2.
    let cutoff = 1e-6;
    let cases = [
        // (name, cutoff, cap, expected_total, expected_cap, expect_cap_flag)
        ("cutoff_only", cutoff, Some(4), 1e-6, 0.0, false),
        (
            "cap_only",
            0.0,
            Some(2),
            0.25_f64.hypot(1e-6),
            0.25_f64.hypot(1e-6),
            true,
        ),
        ("both", cutoff, Some(2), 0.25_f64.hypot(1e-6), 0.25, true),
        ("none", 0.0, Some(4), 0.0, 0.0, false),
    ];

    for (label, case_cutoff, cap, expected_total, expected_cap, expect_flag) in cases {
        let options = PatchingOptions {
            cutoff: case_cutoff,
            allocation: BudgetAllocation::Norm,
            max_bond_dim: cap,
            patch_order: vec![patch_site.clone()],
            split_strategy: PatchSplitStrategy::Sequential,
            ..PatchingOptions::default()
        };
        let plain = add_with_patching(vec![patch.clone()], &0, &options).unwrap();
        let (reported, report) =
            add_with_patching_with_report(vec![patch.clone()], &0, &options).unwrap();
        assert_same_partition::<T>(&reported, &plain);
        assert_eq!(report.patches.len(), 1, "{label}");
        assert!(report.dropped_patches.is_empty(), "{label}");

        let record = &report.patches[0];
        assert_eq!(record.cap_truncated, expect_flag, "{label}");
        assert!((record.input_norm - exact_norm).abs() < 1e-13, "{label}");
        assert!(
            (record.discarded_norm.total - expected_total).abs() < 1e-13,
            "{label}: got {}, expected {}",
            record.discarded_norm.total,
            expected_total
        );
        assert!(
            (record.discarded_norm.by_max_bond_dim - expected_cap).abs() < 1e-13,
            "{label}: got {}, expected {}",
            record.discarded_norm.by_max_bond_dim,
            expected_cap
        );
        assert!(
            (record.relative_error_bound().by_max_bond_dim - expected_cap / exact_norm).abs()
                < 1e-13,
            "{label}"
        );

        let bound = report.error_bound();
        let (dist, _) = dense_distance(&tree, &reported);
        assert!(bound.total + 1e-13 >= dist, "{label}: {bound:?} < {dist}");
        assert!((bound.total - dist).abs() < 1e-13, "{label}");
        assert!((report.input_norm() - exact_norm).abs() < 1e-13, "{label}");
        assert!(
            (report.relative_error_bound().total - dist / exact_norm).abs() < 1e-13,
            "{label}"
        );
    }
}

#[test]
fn add_with_patching_known_singular_values_real() {
    add_known_singular_values_case(real_scalar);
}

#[test]
fn add_with_patching_known_singular_values_complex() {
    add_known_singular_values_case(complex_scalar);
}

fn rank_equals_cap_case<T: TensorElement + PartialEq + std::fmt::Debug>(
    scalar: fn(f64, usize) -> T,
    unit: fn(f64) -> T,
) {
    let (patch, patch_site, _, _) = diagonal_two_site_patch(&[4.0, 3.0], scalar);
    let options = PatchingOptions {
        cutoff: 0.0,
        allocation: BudgetAllocation::Norm,
        max_bond_dim: Some(2),
        patch_order: vec![patch_site.clone()],
        split_strategy: PatchSplitStrategy::Sequential,
        ..PatchingOptions::default()
    };
    let (add_result, add_report) =
        add_with_patching_with_report(vec![patch.clone()], &0, &options).unwrap();
    assert_eq!(add_result.len(), 1);
    assert_eq!(add_report.patches[0].bond_dims, vec![2]);
    assert!(!add_report.patches[0].cap_truncated);
    assert!(add_report.patches[0].discarded_norm.by_max_bond_dim < 1e-14);
    assert!(add_report.error_bound().by_max_bond_dim < 1e-14);
    assert!((add_report.input_norm() - 5.0).abs() < 1e-13);

    let (op, out_to_in) = tree_identity_operator(patch.data(), unit);
    let out_patch_site = out_to_in
        .iter()
        .find(|(_, input)| input == &patch_site)
        .unwrap()
        .0
        .clone();
    let contract_patching_options = PatchingOptions {
        patch_order: vec![out_patch_site],
        ..options
    };
    let state = PartitionedTreeTN::from_subdomain(patch).unwrap();
    let (contract_result, contract_report) = contract_adaptive_with_report(
        &op,
        &state,
        &0,
        &ContractionOptions::default(),
        &contract_patching_options,
    )
    .unwrap();
    assert_eq!(contract_result.len(), 1);
    assert_eq!(contract_report.patches[0].bond_dims, vec![2]);
    assert!(!contract_report.patches[0].cap_truncated);
    assert!(contract_report.patches[0].discarded_norm.by_max_bond_dim < 1e-14);
    assert!(contract_report.error_bound().by_max_bond_dim < 1e-14);
}

#[test]
fn rank_equals_cap_reports_zero_cap_share_real() {
    rank_equals_cap_case(real_scalar, real_unit);
}

#[test]
fn rank_equals_cap_reports_zero_cap_share_complex() {
    rank_equals_cap_case(complex_scalar, complex_unit);
}

#[test]
fn add_with_patching_equal_key_sum_then_truncate() {
    // Two identical-key rank-1 patches whose sum has singular values [4.0, 3.0].
    let (patch_site, s0, s1) = (
        DynIndex::new_dyn(1),
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
    );
    let rank1 = |a: f64, b: f64, c: f64, d: f64| {
        let bond = DynIndex::new_bond(1).unwrap();
        let left = IdxTensor::from_dense(
            vec![patch_site.clone(), s0.clone(), bond.clone()],
            vec![a, b],
        )
        .unwrap();
        let right = IdxTensor::from_dense(vec![bond, s1.clone()], vec![c, d]).unwrap();
        SubDomainTreeTN::new(
            TreeTN::from_tensors(vec![left, right], vec![0, 1]).unwrap(),
            Projector::from_pairs([(patch_site.clone(), 0)]).unwrap(),
        )
        .unwrap()
    };
    let p0 = rank1(1.0, 0.0, 4.0, 0.0);
    let p1 = rank1(0.0, 1.0, 0.0, 3.0);
    let options = PatchingOptions {
        cutoff: 0.0,
        allocation: BudgetAllocation::Norm,
        max_bond_dim: Some(1),
        patch_order: vec![patch_site],
        split_strategy: PatchSplitStrategy::Sequential,
        ..PatchingOptions::default()
    };
    let (result, report) = add_with_patching_with_report(vec![p0, p1], &0, &options).unwrap();
    assert_eq!(result.len(), 1);
    assert_eq!(report.patches.len(), 1);
    assert!(report.patches[0].cap_truncated);
    assert!((report.patches[0].input_norm - 5.0).abs() < 1e-13);
    assert!((report.patches[0].discarded_norm.total - 3.0).abs() < 1e-13);
    assert!((report.patches[0].discarded_norm.by_max_bond_dim - 3.0).abs() < 1e-13);
    assert!((report.relative_error_bound().by_max_bond_dim - 0.6).abs() < 1e-13);
}

#[test]
fn add_with_patching_split_region_combines_children_and_tracks_cap() {
    // 4-bit chain over two nodes: splitting on `a` leaves rank-2 patches that
    // cap 1 still cuts.
    let (a, b, c, d) = (
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
    );
    let bond = DynIndex::new_dyn(4);
    let mut left_data = vec![0.0_f64; 2 * 2 * 4];
    let mut right_data = vec![0.0_f64; 4 * 2 * 2];
    let svs = [4.0, 1.0, 3.0, 0.5];
    for i in 0..4 {
        left_data[i + 4 * i] = 1.0;
        right_data[i + 4 * i] = svs[i];
    }
    let left = IdxTensor::from_dense(vec![a.clone(), b.clone(), bond.clone()], left_data).unwrap();
    let right = IdxTensor::from_dense(vec![bond, c, d], right_data).unwrap();
    let tree = TreeTN::from_tensors(vec![left, right], vec![0usize, 1]).unwrap();
    let patch = SubDomainTreeTN::from_treetn(tree.clone()).unwrap();
    let options = PatchingOptions {
        cutoff: 0.0,
        allocation: BudgetAllocation::Norm,
        max_bond_dim: Some(1),
        patch_order: vec![a.clone()],
        split_strategy: PatchSplitStrategy::Sequential,
        ..PatchingOptions::default()
    };

    let plain = add_with_patching(vec![patch.clone()], &0, &options).unwrap();
    let (result, report) = add_with_patching_with_report(vec![patch], &0, &options).unwrap();
    assert_same_partition::<f64>(&result, &plain);
    assert_eq!(result.len(), 2);
    assert_eq!(report.patches.len(), 2);
    assert!(report.dropped_patches.is_empty());

    // Patch a=0 has singular values [4.0, 3.0] -> cuts 3.0.
    // Patch a=1 has singular values [1.0, 0.5] -> cuts 0.5.
    let expected_cap = 3.0_f64.hypot(0.5);
    assert!((report.error_bound().by_max_bond_dim - expected_cap).abs() < 1e-12);
    let (dist, exact_norm) = dense_distance(&tree, &result);
    assert!(
        report.error_bound().total + 1e-12 >= dist,
        "bound {:?} < distance {dist}",
        report.error_bound()
    );
    assert!((report.input_norm() - exact_norm).abs() < 1e-12);
}

#[test]
fn add_with_patching_dropped_patch_counts_whole_norm_and_not_cap() {
    let (patch_site, row, col) = (
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
    );
    let make_patch = |sv: [f64; 2], coord: usize| {
        let bond = DynIndex::new_dyn(2);
        let left = IdxTensor::from_dense(
            vec![patch_site.clone(), row.clone(), bond.clone()],
            vec![1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
        )
        .unwrap();
        let right =
            IdxTensor::from_dense(vec![bond, col.clone()], vec![sv[0], 0.0, 0.0, sv[1]]).unwrap();
        let tree = TreeTN::from_tensors(vec![left, right], vec![0usize, 1]).unwrap();
        SubDomainTreeTN::new(
            tree,
            Projector::from_pairs([(patch_site.clone(), coord)]).unwrap(),
        )
        .unwrap()
    };
    let big = make_patch([4.0, 3.0], 0);
    let tiny = make_patch([1e-3, 0.0], 1);
    let exact = PartitionedTreeTN::from_subdomains(vec![big.clone(), tiny.clone()])
        .unwrap()
        .to_treetn()
        .unwrap();
    let options = PatchingOptions {
        cutoff: 1e-4,
        allocation: BudgetAllocation::Volume,
        max_bond_dim: Some(1),
        patch_order: vec![patch_site.clone()],
        split_strategy: PatchSplitStrategy::Sequential,
        ..PatchingOptions::default()
    };
    let (result, report) = add_with_patching_with_report(vec![big, tiny], &0, &options).unwrap();
    assert_eq!(result.len(), 1);
    assert_eq!(report.patches.len(), 1);
    assert_eq!(report.dropped_patches.len(), 1);
    assert_eq!(
        report.dropped_patches[0].0,
        Projector::from_pairs([(patch_site, 1)]).unwrap()
    );
    assert!((report.dropped_patches[0].1 - 1e-3).abs() < 1e-14);
    assert!((report.error_bound().by_max_bond_dim - 3.0).abs() < 1e-13);
    assert!((report.error_bound().total - 3.0_f64.hypot(1e-3)).abs() < 1e-13);
    let (dist, exact_norm) = dense_distance(&exact, &result);
    assert!((report.error_bound().total - dist).abs() < 1e-13);
    assert!((report.input_norm() - exact_norm).abs() < 1e-13);
}

#[test]
fn add_with_patching_split_with_dropped_child() {
    // Patch splits on `s0`: child 0 has norm 5 and is cut by cap 1 (loses 3.0);
    // child 1 has norm 1e-3 and is dropped by Volume budget.
    let (s0, s1, s2) = (
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
    );
    let bond = DynIndex::new_dyn(4);
    let mut left_data = vec![0.0_f64; 2 * 2 * 4];
    let mut right_data = vec![0.0_f64; 4 * 2];
    // For s0=0: diag(4, 3); for s0=1: diag(1e-3, 0).
    let svs = [4.0, 1e-3, 3.0, 0.0];
    for i in 0..4 {
        left_data[i + 4 * i] = 1.0;
    }
    right_data[0] = svs[0]; // b=0, s2=0
    right_data[1] = svs[1]; // b=1, s2=0
    right_data[2 + 4] = svs[2]; // b=2, s2=1
    right_data[3 + 4] = svs[3]; // b=3, s2=1
    let left = IdxTensor::from_dense(vec![s0.clone(), s1, bond.clone()], left_data).unwrap();
    let right = IdxTensor::from_dense(vec![bond, s2], right_data).unwrap();
    let tree = TreeTN::from_tensors(vec![left, right], vec![0usize, 1]).unwrap();
    let patch = SubDomainTreeTN::from_treetn(tree.clone()).unwrap();
    let options = PatchingOptions {
        cutoff: 1e-4,
        allocation: BudgetAllocation::Volume,
        max_bond_dim: Some(1),
        patch_order: vec![s0.clone()],
        split_strategy: PatchSplitStrategy::Sequential,
        ..PatchingOptions::default()
    };
    let (result, report) = add_with_patching_with_report(vec![patch], &0, &options).unwrap();
    assert_eq!(result.len(), 1);
    assert_eq!(report.patches.len(), 1);
    assert_eq!(report.dropped_patches.len(), 1);
    assert_eq!(
        report.dropped_patches[0].0,
        Projector::from_pairs([(s0, 1)]).unwrap()
    );
    assert!((report.dropped_patches[0].1 - 1e-3).abs() < 1e-13);
    assert!((report.error_bound().by_max_bond_dim - 3.0).abs() < 1e-12);
    let (dist, exact_norm) = dense_distance(&tree, &result);
    assert!(
        report.error_bound().total + 1e-12 >= dist,
        "bound {:?} < dist {dist}",
        report.error_bound()
    );
    assert!((report.input_norm() - exact_norm).abs() < 1e-12);
}

#[test]
fn add_with_patching_all_patches_dropped() {
    let site = DynIndex::new_dyn(2);
    let make = |value: f64, coord: usize| {
        let mut data = vec![0.0; 2];
        data[coord] = value;
        let tensor = IdxTensor::from_dense(vec![site.clone()], data).unwrap();
        let tree = TreeTN::from_tensors(vec![tensor], vec![0usize]).unwrap();
        SubDomainTreeTN::new(
            tree,
            Projector::from_pairs([(site.clone(), coord)]).unwrap(),
        )
        .unwrap()
    };
    let options = PatchingOptions {
        cutoff: 10.0,
        allocation: BudgetAllocation::Volume,
        max_bond_dim: Some(1),
        ..PatchingOptions::default()
    };
    let (result, report) =
        add_with_patching_with_report(vec![make(3.0, 0), make(4.0, 1)], &0, &options).unwrap();
    assert!(result.is_empty());
    assert!(report.patches.is_empty());
    assert_eq!(report.dropped_patches.len(), 2);
    assert!((report.input_norm() - 5.0).abs() < 1e-14);
    assert!((report.error_bound().total - 5.0).abs() < 1e-14);
    assert_eq!(report.error_bound().by_max_bond_dim, 0.0);
    assert!((report.relative_error_bound().total - 1.0).abs() < 1e-14);
}

#[test]
fn contract_adaptive_group_sum_then_truncate() {
    // Two rank-1 state patches summed inside one unprojected output group by
    // an orthogonal operator on node 0. Each pairwise contraction has rank 1,
    // so `contract_options.max_bond_dim = Some(1)` cuts nothing per pair; the
    // group post-add truncation cuts 3.0 from the exact sum diag(4, 3).
    let (s0, s1) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
    let state = PartitionedTreeTN::from_subdomains(vec![
        {
            let b = DynIndex::new_bond(1).unwrap();
            let l = IdxTensor::from_dense(vec![s0.clone(), b.clone()], vec![1.0, 0.0]).unwrap();
            let r = IdxTensor::from_dense(vec![b, s1.clone()], vec![4.0, 0.0]).unwrap();
            SubDomainTreeTN::new(
                TreeTN::from_tensors(vec![l, r], vec![0, 1]).unwrap(),
                Projector::from_pairs([(s0.clone(), 0)]).unwrap(),
            )
            .unwrap()
        },
        {
            let b = DynIndex::new_bond(1).unwrap();
            let l = IdxTensor::from_dense(vec![s0.clone(), b.clone()], vec![0.0, 1.0]).unwrap();
            let r = IdxTensor::from_dense(vec![b, s1.clone()], vec![0.0, 3.0]).unwrap();
            SubDomainTreeTN::new(
                TreeTN::from_tensors(vec![l, r], vec![0, 1]).unwrap(),
                Projector::from_pairs([(s0.clone(), 1)]).unwrap(),
            )
            .unwrap()
        },
    ])
    .unwrap();
    let (out0, out1) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    let op_bond = DynIndex::new_bond(1).unwrap();
    let op_left = IdxTensor::from_dense(
        vec![out0, s0, op_bond.clone()],
        vec![inv_sqrt2, inv_sqrt2, inv_sqrt2, -inv_sqrt2],
    )
    .unwrap();
    let op_right =
        IdxTensor::from_dense(vec![op_bond, out1, s1], vec![1.0, 0.0, 0.0, 1.0]).unwrap();
    let op = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::from_treetn(
            TreeTN::from_tensors(vec![op_left, op_right], vec![0, 1]).unwrap(),
        )
        .unwrap(),
    )
    .unwrap();
    let contract_options = ContractionOptions::default().with_max_bond_dim(1);
    let patching_options = PatchingOptions {
        cutoff: 0.0,
        allocation: BudgetAllocation::Norm,
        max_bond_dim: Some(2),
        ..PatchingOptions::default()
    };
    let (sum_result, sum_report) =
        contract_adaptive_with_report(&op, &state, &0, &contract_options, &patching_options)
            .unwrap();
    assert_eq!(sum_result.len(), 1);
    assert_eq!(sum_report.patches.len(), 1);
    let rec = &sum_report.patches[0];
    assert!((rec.input_norm - 5.0).abs() < 1e-13);
    assert!((rec.discarded_norm.total - 3.0).abs() < 1e-13);
    assert!((rec.discarded_norm.by_max_bond_dim - 3.0).abs() < 1e-13);
    assert!((sum_report.relative_error_bound().by_max_bond_dim - 0.6).abs() < 1e-13);
}

#[test]
fn contract_adaptive_known_singular_values_and_drop() {
    let singular_values = [1.0, 0.5, 0.25, 1e-6];
    let exact_norm = singular_values.iter().rev().copied().fold(0.0, f64::hypot);
    let (patch, patch_site, _, _) = diagonal_two_site_patch(&singular_values, real_scalar);
    let (op, out_to_in) = tree_identity_operator(patch.data(), real_unit);
    let out_patch_site = out_to_in
        .iter()
        .find(|(_, input)| input == &patch_site)
        .unwrap()
        .0
        .clone();
    let state = PartitionedTreeTN::from_subdomain(patch).unwrap();
    let options = PatchingOptions {
        cutoff: 1e-6,
        allocation: BudgetAllocation::Norm,
        max_bond_dim: Some(2),
        patch_order: vec![out_patch_site],
        split_strategy: PatchSplitStrategy::Sequential,
        ..PatchingOptions::default()
    };
    let plain =
        contract_adaptive(&op, &state, &0, &ContractionOptions::default(), &options).unwrap();
    let (reported, report) =
        contract_adaptive_with_report(&op, &state, &0, &ContractionOptions::default(), &options)
            .unwrap();
    assert_same_partition::<f64>(&reported, &plain);
    assert_eq!(report.patches.len(), 1);
    assert!((report.patches[0].input_norm - exact_norm).abs() < 1e-13);
    assert!((report.patches[0].discarded_norm.total - 0.25_f64.hypot(1e-6)).abs() < 1e-13);
    assert!((report.patches[0].discarded_norm.by_max_bond_dim - 0.25).abs() < 1e-13);
    assert!(report.patches[0].cap_truncated);

    // Volume drop after contraction: small output patch is dropped with whole
    // norm and zero cap share.
    let (ps_d, row_d, col_d) = (
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
    );
    let make_full = |val: f64, coord: usize| {
        let b = DynIndex::new_dyn(2);
        let mut ldata = vec![0.0_f64; 2 * 2 * 2];
        // For ps_d = coord, identity on (row_d, b).
        ldata[coord] = 1.0; // (coord, 0, 0)
        ldata[coord + 2 + 4] = 1.0; // (coord, 1, 1)
        let l = IdxTensor::from_dense(vec![ps_d.clone(), row_d.clone(), b.clone()], ldata).unwrap();
        let r =
            IdxTensor::from_dense(vec![b, col_d.clone()], vec![val, 0.0, 0.0, 0.5 * val]).unwrap();
        SubDomainTreeTN::new(
            TreeTN::from_tensors(vec![l, r], vec![0, 1]).unwrap(),
            Projector::from_pairs([(ps_d.clone(), coord)]).unwrap(),
        )
        .unwrap()
    };
    let state_d =
        PartitionedTreeTN::from_subdomains(vec![make_full(4.0, 0), make_full(1e-3, 1)]).unwrap();
    let (op_d, out_to_in_d) =
        tree_identity_operator(state_d.values().next().unwrap().data(), real_unit);
    let out_d = out_to_in_d
        .iter()
        .find(|(_, input)| input == &ps_d)
        .unwrap()
        .0
        .clone();
    let drop_options = PatchingOptions {
        cutoff: 1e-4,
        allocation: BudgetAllocation::Volume,
        max_bond_dim: Some(1),
        patch_order: vec![out_d.clone()],
        split_strategy: PatchSplitStrategy::Sequential,
        ..PatchingOptions::default()
    };
    let (dropped_res, dropped_rep) = contract_adaptive_with_report(
        &op_d,
        &state_d,
        &0,
        &ContractionOptions::default(),
        &drop_options,
    )
    .unwrap();
    assert_eq!(dropped_res.len(), 1);
    assert_eq!(dropped_rep.dropped_patches.len(), 1);
    assert_eq!(
        dropped_rep.dropped_patches[0].0,
        Projector::from_pairs([(out_d, 1)]).unwrap()
    );
    let tiny_norm = (1e-3_f64).hypot(0.5e-3);
    assert!((dropped_rep.dropped_patches[0].1 - tiny_norm).abs() < 1e-13);
    assert!((dropped_rep.error_bound().by_max_bond_dim - 2.0).abs() < 1e-12);
    assert!((dropped_rep.error_bound().total - 2.0_f64.hypot(tiny_norm)).abs() < 1e-12);
}

#[test]
fn bound_exceeds_true_distance_on_random_chain_and_tree() {
    let topologies = [
        ("chain", vec![(0, 1), (1, 2), (2, 3), (3, 4)], 2usize),
        ("tree", vec![(0, 1), (0, 2), (0, 3)], 0usize),
    ];
    for (name, edges, center) in topologies {
        let (real_tree, real_sites) = random_tree(&edges, 3, 3, 42, rng_real);
        let options = PatchingOptions {
            cutoff: 0.0,
            allocation: BudgetAllocation::Norm,
            max_bond_dim: Some(2),
            patch_order: vec![real_sites[0].clone()],
            split_strategy: PatchSplitStrategy::Sequential,
            ..PatchingOptions::default()
        };
        let patch = SubDomainTreeTN::from_treetn(real_tree.clone()).unwrap();
        let plain = add_with_patching(vec![patch.clone()], &center, &options).unwrap();
        let (res, rep) =
            add_with_patching_with_report(vec![patch.clone()], &center, &options).unwrap();
        assert_same_partition::<f64>(&res, &plain);
        let (dist, exact_norm) = dense_distance(&real_tree, &res);
        assert!(
            rep.error_bound().by_max_bond_dim > 0.0,
            "add {name} real: expected nontrivial truncation"
        );
        assert!(
            rep.error_bound().total + 1e-12 * exact_norm >= dist,
            "add {name} real: bound {:?} < dist {dist}",
            rep.error_bound()
        );
        assert!((rep.input_norm() - exact_norm).abs() < 1e-12 * exact_norm);

        let (op, out_to_in) = tree_identity_operator(&real_tree, real_unit);
        let out0 = out_to_in
            .iter()
            .find(|(_, input)| input == &real_sites[0])
            .unwrap()
            .0
            .clone();
        let c_options = PatchingOptions {
            patch_order: vec![out0],
            ..options.clone()
        };
        let state = PartitionedTreeTN::from_subdomain(patch).unwrap();
        let (cres, crep) = contract_adaptive_with_report(
            &op,
            &state,
            &center,
            &ContractionOptions::default(),
            &c_options,
        )
        .unwrap();
        let (cdist, _) = dense_distance_reindexed(&real_tree, &cres, &out_to_in);
        assert!(
            crep.error_bound().by_max_bond_dim > 0.0,
            "contract {name} real: expected nontrivial truncation"
        );
        assert!(
            crep.error_bound().total + 1e-12 * exact_norm >= cdist,
            "contract {name} real: bound {:?} < dist {cdist}",
            crep.error_bound()
        );

        let (complex_tree, complex_sites) = random_tree(&edges, 3, 3, 99, rng_complex);
        let cpatch = SubDomainTreeTN::from_treetn(complex_tree.clone()).unwrap();
        let c_add_options = PatchingOptions {
            patch_order: vec![complex_sites[0].clone()],
            ..options
        };
        let (res_c, rep_c) =
            add_with_patching_with_report(vec![cpatch.clone()], &center, &c_add_options).unwrap();
        let (dist_c, norm_c) = dense_distance(&complex_tree, &res_c);
        assert!(
            rep_c.error_bound().by_max_bond_dim > 0.0,
            "add {name} complex: expected nontrivial truncation"
        );
        assert!(
            rep_c.error_bound().total + 1e-12 * norm_c >= dist_c,
            "add {name} complex: bound {:?} < dist {dist_c}",
            rep_c.error_bound()
        );

        let (cop, cout_to_in) = tree_identity_operator(&complex_tree, complex_unit);
        let cout0 = cout_to_in
            .iter()
            .find(|(_, input)| input == &complex_sites[0])
            .unwrap()
            .0
            .clone();
        let c_contract_options = PatchingOptions {
            patch_order: vec![cout0],
            ..c_add_options
        };
        let cstate = PartitionedTreeTN::from_subdomain(cpatch).unwrap();
        let (cres_c, crep_c) = contract_adaptive_with_report(
            &cop,
            &cstate,
            &center,
            &ContractionOptions::default(),
            &c_contract_options,
        )
        .unwrap();
        let (cdist_c, _) = dense_distance_reindexed(&complex_tree, &cres_c, &cout_to_in);
        assert!(
            crep_c.error_bound().by_max_bond_dim > 0.0,
            "contract {name} complex: expected nontrivial truncation"
        );
        assert!(
            crep_c.error_bound().total + 1e-12 * norm_c >= cdist_c,
            "contract {name} complex: bound {:?} < dist {cdist_c}",
            crep_c.error_bound()
        );
    }
}

#[test]
fn add_with_patching_multi_level_split_bound_holds() {
    let edges = [(0, 1), (1, 2)];
    let (tree, sites) = random_tree(&edges, 2, 4, 7, rng_real);
    let patch = SubDomainTreeTN::from_treetn(tree.clone()).unwrap();
    let options = PatchingOptions {
        cutoff: 0.0,
        allocation: BudgetAllocation::Norm,
        max_bond_dim: Some(1),
        patch_order: vec![sites[0].clone(), sites[1].clone()],
        split_strategy: PatchSplitStrategy::Sequential,
        ..PatchingOptions::default()
    };
    let plain = add_with_patching(vec![patch.clone()], &1, &options).unwrap();
    let (result, report) = add_with_patching_with_report(vec![patch], &1, &options).unwrap();
    assert_same_partition::<f64>(&result, &plain);
    assert!(result.len() >= 2, "expected splits");
    let (dist, exact_norm) = dense_distance(&tree, &result);
    assert!(
        report.error_bound().total + 1e-12 * exact_norm >= dist,
        "bound {:?} < dist {dist}",
        report.error_bound()
    );
    assert!((report.input_norm() - exact_norm).abs() < 1e-12 * exact_norm);
}

#[test]
fn empty_and_bondless_and_fit_smoke() {
    let default_report = PatchingReport::default();
    assert_eq!(default_report.error_bound(), DiscardedNorm::default());
    assert_eq!(default_report.input_norm(), 0.0);
    assert_eq!(
        default_report.relative_error_bound(),
        DiscardedNorm::default()
    );
    assert!(default_report.dropped_patches.is_empty());

    let (empty_res, empty_rep) =
        add_with_patching_with_report::<usize>(vec![], &0, &PatchingOptions::default()).unwrap();
    assert!(empty_res.is_empty());
    assert!(empty_rep.patches.is_empty());
    assert_eq!(empty_rep.error_bound(), DiscardedNorm::default());

    let site = DynIndex::new_dyn(2);
    let tensor = IdxTensor::from_dense(vec![site.clone()], vec![3.0_f64, 4.0]).unwrap();
    let single =
        SubDomainTreeTN::from_treetn(TreeTN::from_tensors(vec![tensor], vec![0]).unwrap()).unwrap();
    let (single_res, single_rep) = add_with_patching_with_report(
        vec![single],
        &0,
        &PatchingOptions {
            cutoff: 0.0,
            max_bond_dim: Some(1),
            ..PatchingOptions::default()
        },
    )
    .unwrap();
    assert_eq!(single_res.len(), 1);
    assert!((single_rep.input_norm() - 5.0).abs() < 1e-14);
    assert_eq!(single_rep.error_bound(), DiscardedNorm::default());
    assert!(!single_rep.patches[0].cap_truncated);

    // Fit contraction returns a finite report covering only post-sum and
    // closing truncations.
    let (patch, patch_site, _, _) = diagonal_two_site_patch(&[4.0, 3.0], real_scalar);
    let (op, out_to_in) = tree_identity_operator(patch.data(), real_unit);
    let out_patch_site = out_to_in
        .iter()
        .find(|(_, input)| input == &patch_site)
        .unwrap()
        .0
        .clone();
    let state = PartitionedTreeTN::from_subdomain(patch).unwrap();
    let fit_options = ContractionOptions::new(ContractionMethod::Fit).with_max_bond_dim(1);
    let (_, fit_report) = contract_adaptive_with_report(
        &op,
        &state,
        &0,
        &fit_options,
        &PatchingOptions {
            cutoff: 0.0,
            allocation: BudgetAllocation::Norm,
            max_bond_dim: Some(1),
            patch_order: vec![out_patch_site],
            split_strategy: PatchSplitStrategy::Sequential,
            ..PatchingOptions::default()
        },
    )
    .unwrap();
    assert_eq!(fit_report.patches.len(), 1);
    assert!(fit_report.error_bound().total.is_finite());
    assert!(fit_report.error_bound().by_max_bond_dim.is_finite());
}

#[test]
fn add_with_patching_tiny_patch_relative_bounds_stay_finite() {
    let scale = 1e-170_f64;
    let (patch, patch_site, _, _) =
        diagonal_two_site_patch(&[4.0 * scale, 3.0 * scale], real_scalar);
    assert_eq!(patch.norm_squared().unwrap(), 0.0);
    let norm_options = PatchingOptions {
        cutoff: 0.0,
        allocation: BudgetAllocation::Norm,
        max_bond_dim: Some(1),
        patch_order: vec![patch_site.clone()],
        split_strategy: PatchSplitStrategy::Sequential,
        ..PatchingOptions::default()
    };
    let (_, report) =
        add_with_patching_with_report(vec![patch.clone()], &0, &norm_options).unwrap();
    let rec = &report.patches[0];
    assert!(
        (rec.input_norm - 5.0 * scale).abs() <= 1e-13 * (5.0 * scale),
        "input_norm = {:e}",
        rec.input_norm
    );
    for rel in [rec.relative_error_bound(), report.relative_error_bound()] {
        assert!(
            rel.total.is_finite() && rel.by_max_bond_dim.is_finite(),
            "{rel:?}"
        );
        assert!((rel.total - 0.6).abs() < 1e-13, "{rel:?}");
        // `with_squared_values()` underflows both squares to `0.0`, so the
        // policy itself already keeps rank 1 before `max_bond_dim` applies.
        assert_eq!(rel.by_max_bond_dim, 0.0, "{rel:?}");
    }

    // Under Volume with cutoff 0, the squared norm underflows to 0.0 so the
    // existing keep/drop decision still drops the patch, while the report
    // records its true unsquared norm (5e-170) instead of 0.0.
    let vol_options = PatchingOptions {
        allocation: BudgetAllocation::Volume,
        ..norm_options
    };
    let (dropped, vol_report) =
        add_with_patching_with_report(vec![patch], &0, &vol_options).unwrap();
    assert!(dropped.is_empty());
    assert_eq!(vol_report.patches.len(), 0);
    assert_eq!(vol_report.dropped_patches.len(), 1);
    assert!(
        (vol_report.dropped_patches[0].1 - 5.0 * scale).abs() <= 1e-13 * (5.0 * scale),
        "dropped norm = {:e}",
        vol_report.dropped_patches[0].1
    );
    assert!(
        (vol_report.input_norm() - 5.0 * scale).abs() <= 1e-13 * (5.0 * scale),
        "input_norm = {:e}",
        vol_report.input_norm()
    );
    assert!(
        (vol_report.error_bound().total - 5.0 * scale).abs() <= 1e-13 * (5.0 * scale),
        "error_bound = {:?}",
        vol_report.error_bound()
    );
    assert_eq!(vol_report.error_bound().by_max_bond_dim, 0.0);
    assert!((vol_report.relative_error_bound().total - 1.0).abs() <= 1e-13);
    assert_eq!(vol_report.relative_error_bound().by_max_bond_dim, 0.0);
}

#[test]
fn contract_adaptive_capped_then_dropped_preserves_cap_share() {
    // Two rank-1 state patches summed inside one unprojected output group by
    // an orthogonal operator on node 0. The exact sum is diag(4, 3); the group
    // truncation caps it to rank 1 (discarding 3.0 as cap loss and leaving
    // norm 4.0), and the closing Volume pass at cutoff 1.0 then drops the
    // group. The earlier cap share (3.0) must survive in error_bound().
    let (s0, s1) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
    let state = PartitionedTreeTN::from_subdomains(vec![
        {
            let b = DynIndex::new_bond(1).unwrap();
            let l = IdxTensor::from_dense(vec![s0.clone(), b.clone()], vec![1.0, 0.0]).unwrap();
            let r = IdxTensor::from_dense(vec![b, s1.clone()], vec![4.0, 0.0]).unwrap();
            SubDomainTreeTN::new(
                TreeTN::from_tensors(vec![l, r], vec![0, 1]).unwrap(),
                Projector::from_pairs([(s0.clone(), 0)]).unwrap(),
            )
            .unwrap()
        },
        {
            let b = DynIndex::new_bond(1).unwrap();
            let l = IdxTensor::from_dense(vec![s0.clone(), b.clone()], vec![0.0, 1.0]).unwrap();
            let r = IdxTensor::from_dense(vec![b, s1.clone()], vec![0.0, 3.0]).unwrap();
            SubDomainTreeTN::new(
                TreeTN::from_tensors(vec![l, r], vec![0, 1]).unwrap(),
                Projector::from_pairs([(s0.clone(), 1)]).unwrap(),
            )
            .unwrap()
        },
    ])
    .unwrap();
    let (out0, out1) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    let op_bond = DynIndex::new_bond(1).unwrap();
    let op_left = IdxTensor::from_dense(
        vec![out0, s0, op_bond.clone()],
        vec![inv_sqrt2, inv_sqrt2, inv_sqrt2, -inv_sqrt2],
    )
    .unwrap();
    let op_right =
        IdxTensor::from_dense(vec![op_bond, out1, s1], vec![1.0, 0.0, 0.0, 1.0]).unwrap();
    let op = PartitionedTreeTN::from_subdomain(
        SubDomainTreeTN::from_treetn(
            TreeTN::from_tensors(vec![op_left, op_right], vec![0, 1]).unwrap(),
        )
        .unwrap(),
    )
    .unwrap();
    let contract_options = ContractionOptions::default().with_max_bond_dim(1);
    let patching_options = PatchingOptions {
        cutoff: 1.0,
        allocation: BudgetAllocation::Volume,
        max_bond_dim: Some(2),
        ..PatchingOptions::default()
    };

    let (result, report) =
        contract_adaptive_with_report(&op, &state, &0, &contract_options, &patching_options)
            .unwrap();
    assert!(result.is_empty());
    assert!(report.patches.is_empty());
    assert_eq!(report.dropped_patches.len(), 1);
    assert!((report.dropped_patches[0].1 - 7.0).abs() < 1e-13);
    assert!((report.input_norm() - 5.0).abs() < 1e-13);
    assert!((report.error_bound().total - 7.0).abs() < 1e-13);
    assert!(
        (report.error_bound().by_max_bond_dim - 3.0).abs() < 1e-13,
        "error_bound = {:?}",
        report.error_bound()
    );
    assert!((report.relative_error_bound().total - 1.4).abs() < 1e-13);
    assert!((report.relative_error_bound().by_max_bond_dim - 0.6).abs() < 1e-13);
}
