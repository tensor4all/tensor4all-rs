//! Tests for [`GroupSum`] in [`PartitionedTreeTN::contract`] and
//! [`PartitionedTreeTN::contract_selected`].

use num_complex::Complex64;
use tensor4all_core::{DynIndex, IdxTensor, IndexLike, SvdTruncationPolicy};
use tensor4all_partitionedtreetn::{
    GroupSum, PairwiseSumOrder, PartitionedContractionOptions, PartitionedTreeTN,
    PartitionedTreeTNError, Projector, SubDomainTreeTN,
};
use tensor4all_treetn::{contraction::ContractionOptions, SumEngine, TreeTN};

fn values(len: usize, seed: usize) -> Vec<f64> {
    (0..len)
        .map(|k| ((seed * 37 + k) as f64 * 0.731).sin())
        .collect()
}

/// A chain `0 - 1 - ... - (n_nodes - 1)` with site `k` on node `0`, a local
/// site of dimension 2 on each remaining node, and uniform bond dimension `d`.
fn chain_with_split_head(
    n_nodes: usize,
    k: &DynIndex,
    sites: &[DynIndex],
    bond_dim: usize,
    seed: usize,
) -> TreeTN<IdxTensor, usize> {
    assert_eq!(sites.len(), n_nodes - 1);
    let bonds: Vec<DynIndex> = (0..n_nodes - 1)
        .map(|_| DynIndex::new_dyn(bond_dim))
        .collect();
    let mut tensors = Vec::with_capacity(n_nodes);
    let mut nodes = Vec::with_capacity(n_nodes);

    tensors.push(
        IdxTensor::from_dense(
            vec![k.clone(), bonds[0].clone()],
            values(k.dim() * bond_dim, seed),
        )
        .unwrap(),
    );
    nodes.push(0);

    for i in 1..n_nodes - 1 {
        let len = bond_dim * sites[i - 1].dim() * bond_dim;
        tensors.push(
            IdxTensor::from_dense(
                vec![bonds[i - 1].clone(), sites[i - 1].clone(), bonds[i].clone()],
                values(len, seed + i * 13),
            )
            .unwrap(),
        );
        nodes.push(i);
    }

    let last = n_nodes - 1;
    let len = bond_dim * sites[last - 1].dim();
    tensors.push(
        IdxTensor::from_dense(
            vec![bonds[last - 1].clone(), sites[last - 1].clone()],
            values(len, seed + last * 13),
        )
        .unwrap(),
    );
    nodes.push(last);

    TreeTN::from_tensors(tensors, nodes).unwrap()
}

fn split_on(tree: &TreeTN<IdxTensor, usize>, index: &DynIndex) -> PartitionedTreeTN<usize> {
    PartitionedTreeTN::from_subdomains(
        (0..index.dim())
            .map(|value| {
                let projector = Projector::from_pairs([(index.clone(), value)]).unwrap();
                SubDomainTreeTN::new(tree.clone(), projector).unwrap()
            })
            .collect(),
    )
    .unwrap()
}

/// Two chains of length `n_nodes` split on a contracted index `k` of dimension
/// `n_patches`, so all `n_patches` pair contractions land in one output patch.
fn many_contribution_case(
    n_nodes: usize,
    n_patches: usize,
    bond_dim: usize,
) -> (PartitionedTreeTN<usize>, PartitionedTreeTN<usize>) {
    let k = DynIndex::new_dyn(n_patches);
    let left_sites: Vec<DynIndex> = (0..n_nodes - 1).map(|_| DynIndex::new_dyn(2)).collect();
    let right_sites: Vec<DynIndex> = (0..n_nodes - 1).map(|_| DynIndex::new_dyn(2)).collect();
    let left = chain_with_split_head(n_nodes, &k, &left_sites, bond_dim, 1);
    let right = chain_with_split_head(n_nodes, &k, &right_sites, bond_dim, 100);
    (split_on(&left, &k), split_on(&right, &k))
}

fn relative_error(actual: &PartitionedTreeTN<usize>, reference: &PartitionedTreeTN<usize>) -> f64 {
    let a = actual.to_treetn().unwrap().to_dense().unwrap();
    let r = reference.to_treetn().unwrap().to_dense().unwrap();
    a.distance(&r).unwrap() / r.norm().unwrap()
}

#[test]
fn group_sum_exact_and_deprecated_sum_engine_preserve_results() {
    let (left, right) = many_contribution_case(4, 4, 2);

    let baseline = left
        .contract(&right, &1, PartitionedContractionOptions::default())
        .unwrap();

    for engine in [SumEngine::Binary, SumEngine::Balanced, SumEngine::Nary] {
        let via_group_sum = left
            .contract(
                &right,
                &1,
                PartitionedContractionOptions {
                    group_sum: GroupSum::Exact(engine),
                    ..PartitionedContractionOptions::default()
                },
            )
            .unwrap();
        assert!(relative_error(&via_group_sum, &baseline) < 1e-12);

        #[allow(deprecated)]
        let via_deprecated = left
            .contract(
                &right,
                &1,
                PartitionedContractionOptions {
                    sum_engine: engine,
                    ..PartitionedContractionOptions::default()
                },
            )
            .unwrap();
        assert!(relative_error(&via_deprecated, &baseline) < 1e-12);
    }
}

#[test]
fn group_sum_pairwise_and_fit_bound_rank_and_match_exact() {
    // 6-node chains, bond 3 -> contribution bond <= 9; 16 patches all sum into
    // one output patch. Use a binding max_bond_dim = 4 (< 9) so truncation is
    // exercised on every add.
    let (left, right) = many_contribution_case(6, 16, 3);
    let policy = SvdTruncationPolicy::new(1e-8)
        .with_relative()
        .with_squared_values()
        .with_discarded_tail_sum();
    let base_contraction = ContractionOptions::zipup()
        .with_svd_policy(policy)
        .with_max_bond_dim(4);

    let exact_ref = left
        .contract(
            &right,
            &1,
            PartitionedContractionOptions {
                contraction: base_contraction.clone(),
                group_sum: GroupSum::Exact(SumEngine::Nary),
                ..PartitionedContractionOptions::default()
            },
        )
        .unwrap();

    for order in [PairwiseSumOrder::Sequential, PairwiseSumOrder::Balanced] {
        let pairwise = left
            .contract(
                &right,
                &1,
                PartitionedContractionOptions {
                    contraction: base_contraction.clone(),
                    group_sum: GroupSum::Pairwise { order },
                    ..PartitionedContractionOptions::default()
                },
            )
            .unwrap();
        assert_eq!(pairwise.len(), 1);
        let max_bond = pairwise.iter().next().unwrap().1.max_bond_dim();
        assert!(
            max_bond <= 4,
            "Pairwise({order:?}) exceeded max_bond_dim: {max_bond}"
        );
        let err = relative_error(&pairwise, &exact_ref);
        assert!(err < 1e-2, "Pairwise({order:?}) relative error {err}");

        let fit = left
            .contract(
                &right,
                &1,
                PartitionedContractionOptions {
                    contraction: base_contraction.clone(),
                    group_sum: GroupSum::fit_with_pairwise_seed(order),
                    ..PartitionedContractionOptions::default()
                },
            )
            .unwrap();
        assert_eq!(fit.len(), 1);
        let fit_max_bond = fit.iter().next().unwrap().1.max_bond_dim();
        assert!(
            fit_max_bond <= 4,
            "FitWithPairwiseSeed({order:?}) exceeded max_bond_dim: {fit_max_bond}"
        );
        let fit_err = relative_error(&fit, &exact_ref);
        assert!(
            fit_err < 1e-2,
            "FitWithPairwiseSeed({order:?}) relative error {fit_err}"
        );

        let fit_zero_sweeps = left
            .contract(
                &right,
                &1,
                PartitionedContractionOptions {
                    contraction: base_contraction.clone(),
                    group_sum: GroupSum::FitWithPairwiseSeed { order, sweeps: 0 },
                    ..PartitionedContractionOptions::default()
                },
            )
            .unwrap();
        assert!(relative_error(&fit_zero_sweeps, &pairwise) < 1e-12);

        let selected = left
            .contract_selected(
                &right,
                &1,
                PartitionedContractionOptions {
                    contraction: base_contraction.clone(),
                    group_sum: GroupSum::fit_with_pairwise_seed(order),
                    ..PartitionedContractionOptions::default()
                },
                &[Projector::new()],
            )
            .unwrap();
        assert!(relative_error(&selected, &fit) < 1e-12);
    }
}

#[test]
fn group_sum_limit_bytes_refuses_approximate_methods() {
    let (left, right) = many_contribution_case(4, 4, 2);

    for group_sum in [
        GroupSum::Exact(SumEngine::Binary),
        GroupSum::Pairwise {
            order: PairwiseSumOrder::Balanced,
        },
        GroupSum::fit_with_pairwise_seed(PairwiseSumOrder::Sequential),
    ] {
        let err = left
            .contract(
                &right,
                &1,
                PartitionedContractionOptions {
                    group_sum,
                    group_sum_limit_bytes: 1,
                    ..PartitionedContractionOptions::default()
                },
            )
            .unwrap_err();
        assert!(
            matches!(err, PartitionedTreeTNError::GroupSumLimit { .. }),
            "expected GroupSumLimit for {group_sum:?}, got {err:?}"
        );
    }
}

#[test]
fn group_sum_default_and_value_policy_precision_and_absolute_rejection() {
    let (left, right) = many_contribution_case(4, 6, 2);
    let exact_ref = left
        .contract(&right, &1, PartitionedContractionOptions::default())
        .unwrap();

    // Default ContractionOptions uses SvdTruncationPolicy::new(1e-12) (Value
    // measure). Ensure Pairwise and FitWithPairwiseSeed square the threshold
    // so they achieve << 1e-8 rather than sqrt(1e-12) = 1e-6.
    for group_sum in [
        GroupSum::Pairwise {
            order: PairwiseSumOrder::Balanced,
        },
        GroupSum::fit_with_pairwise_seed(PairwiseSumOrder::Balanced),
    ] {
        let res = left
            .contract(
                &right,
                &1,
                PartitionedContractionOptions {
                    group_sum,
                    ..PartitionedContractionOptions::default()
                },
            )
            .unwrap();
        let err = relative_error(&res, &exact_ref);
        assert!(
            err < 1e-9,
            "{group_sum:?} with default policy had relative error {err}"
        );
    }

    // Absolute threshold scaling must be rejected explicitly rather than
    // silently reinterpreted as relative squared tail weight.
    let abs_opts = PartitionedContractionOptions {
        contraction: ContractionOptions::zipup()
            .with_svd_policy(SvdTruncationPolicy::new(1e-8).with_absolute()),
        group_sum: GroupSum::Pairwise {
            order: PairwiseSumOrder::Sequential,
        },
        ..PartitionedContractionOptions::default()
    };
    let err = left.contract(&right, &1, abs_opts).unwrap_err();
    assert!(
        matches!(err, PartitionedTreeTNError::InvalidOptions { .. }),
        "expected InvalidOptions for absolute policy, got {err:?}"
    );
}

#[test]
fn group_sum_capped_seed_limit_allows_approximate_when_exact_refuses() {
    // 6-node chains, 16 patches, bond 3 -> exact sum bond is 16 * 9 = 144 on
    // interior edges (exact estimate ~ 2.7 MB), while capped pairwise seed with
    // max_bond_dim = 4 has bounded bond <= 18 (~ 45 KB).
    let (left, right) = many_contribution_case(6, 16, 3);
    let cap_contraction = ContractionOptions::zipup().with_max_bond_dim(4);
    let mid_limit = 200_000;

    let exact_err = left
        .contract(
            &right,
            &1,
            PartitionedContractionOptions {
                contraction: cap_contraction.clone(),
                group_sum: GroupSum::Exact(SumEngine::Nary),
                group_sum_limit_bytes: mid_limit,
                ..PartitionedContractionOptions::default()
            },
        )
        .unwrap_err();
    assert!(matches!(
        exact_err,
        PartitionedTreeTNError::GroupSumLimit { .. }
    ));

    for group_sum in [
        GroupSum::Pairwise {
            order: PairwiseSumOrder::Balanced,
        },
        GroupSum::fit_with_pairwise_seed(PairwiseSumOrder::Balanced),
    ] {
        let res = left
            .contract(
                &right,
                &1,
                PartitionedContractionOptions {
                    contraction: cap_contraction.clone(),
                    group_sum,
                    group_sum_limit_bytes: mid_limit,
                    ..PartitionedContractionOptions::default()
                },
            )
            .unwrap();
        assert_eq!(res.len(), 1);
        assert!(res.iter().next().unwrap().1.max_bond_dim() <= 4);
    }
}

#[test]
fn group_sum_approximate_preserves_nonempty_projector_mask_and_canonical_invariant() {
    let k = DynIndex::new_dyn(4);
    let x = DynIndex::new_dyn(2);
    let y = DynIndex::new_dyn(2);
    let b_l = DynIndex::new_dyn(2);
    let b_r = DynIndex::new_dyn(2);

    let left_tree = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![k.clone(), b_l.clone()], values(8, 1)).unwrap(),
            IdxTensor::from_dense(vec![b_l, x.clone()], values(4, 2)).unwrap(),
        ],
        vec![0, 1],
    )
    .unwrap();
    let right_tree = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![k.clone(), b_r.clone()], values(8, 3)).unwrap(),
            IdxTensor::from_dense(vec![b_r, y.clone()], values(4, 4)).unwrap(),
        ],
        vec![0, 1],
    )
    .unwrap();

    // Split left on both k and x so output patches carry a non-empty projector on x.
    let mut left_patches = Vec::new();
    for ik in 0..k.dim() {
        for ix in 0..x.dim() {
            let proj = Projector::from_pairs([(k.clone(), ik), (x.clone(), ix)]).unwrap();
            left_patches.push(SubDomainTreeTN::new(left_tree.clone(), proj).unwrap());
        }
    }
    let left = PartitionedTreeTN::from_subdomains(left_patches).unwrap();
    let right = split_on(&right_tree, &k);

    for group_sum in [
        GroupSum::Pairwise {
            order: PairwiseSumOrder::Balanced,
        },
        GroupSum::fit_with_pairwise_seed(PairwiseSumOrder::Balanced),
    ] {
        let out = left
            .contract(
                &right,
                &1,
                PartitionedContractionOptions {
                    group_sum,
                    ..PartitionedContractionOptions::default()
                },
            )
            .unwrap();
        assert_eq!(out.len(), 2);
        for (proj, patch) in out.iter() {
            assert!(!proj.is_empty());
            assert!(
                patch.data().canonical_region().is_empty(),
                "non-empty projector must clear canonical_region"
            );
            let ix = proj.get(&x).unwrap();
            let dense = patch.data().to_dense().unwrap();
            let vals = dense.to_vec::<f64>().unwrap();
            let off_ix = 1 - ix;
            for iy in 0..y.dim() {
                // Verify off-projector entries are exact 0.0.
                let idx = off_ix + iy * x.dim();
                assert_eq!(
                    vals[idx], 0.0,
                    "off-projector entry ({off_ix}, {iy}) was non-zero: {}",
                    vals[idx]
                );
            }
        }
    }
}

#[test]
fn group_sum_approximate_supports_complex64() {
    let k = DynIndex::new_dyn(4);
    let x = DynIndex::new_dyn(2);
    let y = DynIndex::new_dyn(2);
    let b_l = DynIndex::new_dyn(2);
    let b_r = DynIndex::new_dyn(2);

    let cvals = |len: usize, seed: usize| -> Vec<Complex64> {
        (0..len)
            .map(|i| {
                Complex64::new(
                    ((seed * 19 + i) as f64 * 0.51).sin(),
                    ((seed * 23 + i) as f64 * 0.37).cos(),
                )
            })
            .collect()
    };

    let left_tree = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![k.clone(), b_l.clone()], cvals(8, 1)).unwrap(),
            IdxTensor::from_dense(vec![b_l, x.clone()], cvals(4, 2)).unwrap(),
        ],
        vec![0, 1],
    )
    .unwrap();
    let right_tree = TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(vec![k.clone(), b_r.clone()], cvals(8, 3)).unwrap(),
            IdxTensor::from_dense(vec![b_r, y.clone()], cvals(4, 4)).unwrap(),
        ],
        vec![0, 1],
    )
    .unwrap();
    let left = split_on(&left_tree, &k);
    let right = split_on(&right_tree, &k);

    let exact_ref = left
        .contract(&right, &1, PartitionedContractionOptions::default())
        .unwrap();
    let fit = left
        .contract(
            &right,
            &1,
            PartitionedContractionOptions {
                group_sum: GroupSum::fit_with_pairwise_seed(PairwiseSumOrder::Balanced),
                ..PartitionedContractionOptions::default()
            },
        )
        .unwrap();
    assert!(relative_error(&fit, &exact_ref) < 1e-10);
}
