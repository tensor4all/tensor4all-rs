//! Tests for [`GroupSum`] in [`PartitionedTreeTN::contract`] and
//! [`PartitionedTreeTN::contract_selected`].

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
    // one output patch (exact sum bond would be 16 * 9 = 144, capped at 32).
    let (left, right) = many_contribution_case(6, 16, 3);
    let policy = SvdTruncationPolicy::new(1e-8)
        .with_relative()
        .with_squared_values()
        .with_discarded_tail_sum();
    let base_contraction = ContractionOptions::zipup()
        .with_svd_policy(policy)
        .with_max_bond_dim(32);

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
            max_bond <= 32,
            "Pairwise({order:?}) exceeded max_bond_dim: {max_bond}"
        );
        let err = relative_error(&pairwise, &exact_ref);
        assert!(err < 1e-3, "Pairwise({order:?}) relative error {err}");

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
            fit_max_bond <= 32,
            "FitWithPairwiseSeed({order:?}) exceeded max_bond_dim: {fit_max_bond}"
        );
        let fit_err = relative_error(&fit, &exact_ref);
        assert!(
            fit_err < 1e-4,
            "FitWithPairwiseSeed({order:?}) relative error {fit_err}"
        );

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
