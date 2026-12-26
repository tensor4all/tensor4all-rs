//! [`GroupSum::ExactUpTo`] picks the sum of each output projector by its
//! number of contributions, within one `contract_selected` call.
//!
//! Without the `mid = 2` patches outside row 2 of `A` and column 2 of `B`,
//! block (2, 2) has three contributions and the other eight blocks two, so
//! `max_terms = 2` sums eight groups exactly and one with the `beyond` method.

use super::*;
use crate::ApproximateGroupSum;
use hataori_tenferro::TenferroLanes;
use tenferro_cpu::CpuEngine;
use tensor4all_treetn::PairwiseSumOrder;

/// Bond cap of the truncated sums. A pairwise sum truncates to it after each
/// add, so on block (2, 2) it differs from the exact sum, which truncates once.
/// The fitted sum need not differ: on this two-node chain, one bond, a fit
/// reaches the same best approximation as the exact sum.
const CAP: usize = 2;
const LARGE_BLOCK: (usize, usize) = (2, 2);
/// Smallest entry difference that tells the pairwise from the exact sum of
/// block (2, 2), whose entries are of order one; far above rounding.
const DISTINCT: f64 = 1e-3;
const PAIRWISE: ApproximateGroupSum = ApproximateGroupSum::Pairwise {
    order: PairwiseSumOrder::Sequential,
};
const FIT: ApproximateGroupSum =
    ApproximateGroupSum::fit_with_pairwise_seed(PairwiseSumOrder::Sequential);

fn capped(group_sum: GroupSum) -> PartitionedContractionOptions {
    PartitionedContractionOptions {
        contraction: ContractionOptions::default().with_max_bond_dim(CAP),
        group_sum,
        ..PartitionedContractionOptions::default()
    }
}

/// Check that each block of `by_size` is identical to the same block of
/// `exact` when it has two contributions, and of `approximate` when it has
/// three.
fn assert_blocks_follow_group_size(
    product: &BlockProduct,
    by_size: &PartitionedTreeTN,
    exact: &PartitionedTreeTN,
    approximate: &PartitionedTreeTN,
) {
    assert_eq!(by_size.len(), 9);
    for block in all_blocks() {
        let key = product.key(block);
        let expected = if block == LARGE_BLOCK {
            approximate
        } else {
            exact
        };
        let patch = by_size.get(&key).unwrap();
        assert_eq!(
            dense_difference(patch, expected.get(&key).unwrap()),
            0.0,
            "block {block:?}"
        );
        assert!(patch.max_bond_dim() <= CAP);
    }
}

/// Check that the exact and the pairwise sum of block (2, 2) differ by more
/// than rounding, so that comparing with one of them excludes the other.
fn assert_pairwise_is_distinct(
    product: &BlockProduct,
    exact: &PartitionedTreeTN,
    pairwise: &PartitionedTreeTN,
) {
    let key = product.key(LARGE_BLOCK);
    let difference = dense_difference(exact.get(&key).unwrap(), pairwise.get(&key).unwrap());
    assert!(
        difference > DISTINCT,
        "the pairwise sum is within {difference:e} of the exact one"
    );
}

#[test]
fn exact_up_to_resolves_each_group_by_its_number_of_contributions() {
    let beyond = ApproximateGroupSum::fit_with_pairwise_seed(PairwiseSumOrder::Sequential);
    let by_size = GroupSum::exact_up_to(4, beyond);
    assert_eq!(
        by_size,
        GroupSum::ExactUpTo {
            max_terms: 4,
            engine: SumEngine::Binary,
            beyond,
        }
    );
    for terms in 2..=4 {
        assert_eq!(
            by_size.method_for(terms),
            GroupSumMethod::Exact(SumEngine::Binary)
        );
    }
    for terms in [5, 6, 100] {
        assert_eq!(
            by_size.method_for(terms),
            GroupSumMethod::Approximate(beyond)
        );
    }
    // `max_terms` below two sends every summed group to `beyond`.
    assert_eq!(
        GroupSum::exact_up_to(1, beyond).method_for(2),
        GroupSumMethod::Approximate(beyond)
    );

    // The other variants do not depend on the group size.
    for terms in [2, 5] {
        assert_eq!(
            GroupSum::Exact(SumEngine::Nary).method_for(terms),
            GroupSumMethod::Exact(SumEngine::Nary)
        );
        assert_eq!(
            GroupSum::Pairwise {
                order: PairwiseSumOrder::Balanced
            }
            .method_for(terms),
            GroupSumMethod::Approximate(ApproximateGroupSum::Pairwise {
                order: PairwiseSumOrder::Balanced
            })
        );
        assert_eq!(
            GroupSum::fit_with_pairwise_seed(PairwiseSumOrder::Balanced).method_for(terms),
            GroupSumMethod::Approximate(ApproximateGroupSum::fit_with_pairwise_seed(
                PairwiseSumOrder::Balanced
            ))
        );
    }
    assert_eq!(
        GroupSum::from(beyond),
        GroupSum::fit_with_pairwise_seed(PairwiseSumOrder::Sequential)
    );
}

#[test]
fn contract_selected_sums_small_groups_exactly_and_larger_groups_with_beyond() {
    let product = BlockProduct::new(None, 1.0);
    let a = without_mid_2(&product.a, &product.mid, &product.row);
    let b = without_mid_2(&product.b, &product.mid, &product.col);
    let wanted = product.keys(&all_blocks());
    let contract = |group_sum| {
        a.contract_selected(&b, &0, capped(group_sum), &wanted)
            .unwrap()
    };

    let exact = contract(GroupSum::Exact(SumEngine::Binary));
    assert_pairwise_is_distinct(&product, &exact, &contract(PAIRWISE.into()));
    for beyond in [PAIRWISE, FIT] {
        let (by_size, exact_sums) = count_sums(|| contract(GroupSum::exact_up_to(2, beyond)));
        // The eight two-term groups are summed exactly; the three-term group is not.
        assert_eq!(exact_sums, 8, "{beyond:?}");
        assert_blocks_follow_group_size(&product, &by_size, &exact, &contract(beyond.into()));
    }
}

#[test]
fn contract_selected_on_lanes_sums_small_groups_exactly_and_larger_groups_with_beyond() {
    let product = BlockProduct::new(None, 1.0);
    let a = without_mid_2(&product.a, &product.mid, &product.row);
    let b = without_mid_2(&product.b, &product.mid, &product.col);
    let wanted = product.keys(&all_blocks());
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
    let mut contract = |group_sum| {
        a.contract_selected_on_lanes(&b, &0, capped(group_sum), &wanted, None, &mut lanes)
            .unwrap()
    };

    let exact = contract(GroupSum::Exact(SumEngine::Binary));
    let pairwise = contract(PAIRWISE.into());
    assert_pairwise_is_distinct(&product, &exact, &pairwise);
    let by_size = contract(GroupSum::exact_up_to(2, PAIRWISE));
    assert_blocks_follow_group_size(&product, &by_size, &exact, &pairwise);
}

#[test]
fn exact_up_to_rejects_an_absolute_svd_policy() {
    let product = BlockProduct::new(None, 1.0);
    let options = PartitionedContractionOptions {
        contraction: ContractionOptions::default()
            .with_svd_policy(tensor4all_core::SvdTruncationPolicy::new(1e-12).with_absolute()),
        group_sum: GroupSum::exact_up_to(
            4,
            ApproximateGroupSum::fit_with_pairwise_seed(PairwiseSumOrder::Sequential),
        ),
        ..PartitionedContractionOptions::default()
    };
    let result = product
        .a
        .contract_selected(&product.b, &0, options, &product.keys(&all_blocks()));
    assert!(
        matches!(result, Err(PartitionedTreeTNError::InvalidOptions { .. })),
        "expected InvalidOptions, got {:?}",
        result.map(|partition| partition.len())
    );
}
