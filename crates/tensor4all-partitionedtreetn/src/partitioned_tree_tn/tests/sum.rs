//! [`PartitionedTreeTN::sum`] and [`PartitionedTreeTN::sum_on_lanes`]: the sum
//! of many partitions in one call, with the group sum of each key chosen by
//! [`PartitionedSumOptions::group_sum`].
//!
//! The terms are partitions of independent random four-node chains, patched on
//! the index `k` of the first node. A key is a value of `k`, and the number of
//! terms that hold it is the size of its group.

use super::*;
use crate::{ApproximateGroupSum, PartitionedSumOptions};
use hataori_tenferro::TenferroLanes;
use tenferro_cpu::CpuEngine;
use tensor4all_core::SvdTruncationPolicy;
use tensor4all_treetn::{FitOptions, PairwiseSumOrder, PerAddCutoff, TruncationOptions};

const NODES: usize = 4;
/// Site dimension of every node; the middle bond of a sum can reach 9 at a
/// fixed `k`.
const SITE_DIM: usize = 3;
const CENTER: usize = 1;
/// Bond cap below the bond of any sum of two terms.
const CAP: usize = 2;
const CUTOFF: f64 = 1e-14;
/// Largest entry difference attributed to rounding; the entries are of order one.
const ROUNDING: f64 = 1e-12;
/// Smallest entry difference that tells two sums apart, far above rounding.
const DISTINCT: f64 = 1e-3;
const PAIRWISE: ApproximateGroupSum = ApproximateGroupSum::Pairwise {
    order: PairwiseSumOrder::Sequential,
};
const FIT: ApproximateGroupSum =
    ApproximateGroupSum::fit_with_pairwise_seed(PairwiseSumOrder::Sequential);

/// The site indices shared by all terms: `k` and one site per node.
struct Sites {
    k: DynIndex,
    sites: Vec<DynIndex>,
}

impl Sites {
    fn new() -> Self {
        Self {
            k: DynIndex::new_dyn(BRANCHES),
            sites: (0..NODES).map(|_| DynIndex::new_dyn(SITE_DIM)).collect(),
        }
    }

    /// The key `k = value`, further split by `sites[0] = site` when given.
    fn key(&self, value: usize, site: Option<usize>) -> Projector {
        Projector::from_pairs(
            [(self.k.clone(), value)]
                .into_iter()
                .chain(site.map(|site| (self.sites[0].clone(), site))),
        )
        .unwrap()
    }

    /// A partition with an independent random chain on each key of `keys`.
    fn term(&self, keys: &[Projector], rng: &mut Lcg) -> PartitionedTreeTN {
        let mut nodes: Vec<Vec<DynIndex>> =
            self.sites.iter().map(|site| vec![site.clone()]).collect();
        nodes[0].push(self.k.clone());
        PartitionedTreeTN::from_subdomains(
            keys.iter()
                .map(|key| SubDomainTreeTN::new(chain(&nodes, rng, 1.0), key.clone()).unwrap())
                .collect(),
        )
        .unwrap()
    }
}

/// Five terms: all hold `k = 0`, the first two `k = 1`, the last one `k = 2`.
fn five_terms(sites: &Sites) -> Vec<PartitionedTreeTN> {
    let mut rng = Lcg(0x5eed_1874);
    [&[0, 1][..], &[0, 1], &[0], &[0], &[0, 2]]
        .into_iter()
        .map(|values| {
            let keys: Vec<_> = values.iter().map(|&value| sites.key(value, None)).collect();
            sites.term(&keys, &mut rng)
        })
        .collect()
}

fn capped() -> TruncationOptions {
    TruncationOptions::default()
        .with_svd_policy(
            SvdTruncationPolicy::new(CUTOFF)
                .with_squared_values()
                .with_discarded_tail_sum(),
        )
        .with_max_bond_dim(CAP)
}

fn options(group_sum: GroupSum) -> PartitionedSumOptions {
    PartitionedSumOptions {
        truncation: capped(),
        group_sum,
        ..PartitionedSumOptions::default()
    }
}

fn sum(terms: &[PartitionedTreeTN], options: &PartitionedSumOptions) -> Result<PartitionedTreeTN> {
    PartitionedTreeTN::sum(&terms.iter().collect::<Vec<_>>(), &CENTER, options)
}

fn lanes(count: usize) -> TenferroLanes {
    TenferroLanes::new((0..count).map(|_| CpuEngine::serial()).collect()).unwrap()
}

/// `terms[0] + terms[1] + ...` through a chain of exact `add`.
fn add_chain(terms: &[PartitionedTreeTN]) -> PartitionedTreeTN {
    let (first, rest) = terms.split_first().unwrap();
    rest.iter()
        .fold(first.clone(), |sum, term| sum.add(term).unwrap())
}

/// Check that both partitions have the same keys and coverage, and entries
/// that differ by at most `tolerance`.
fn assert_same_sum(actual: &PartitionedTreeTN, expected: &PartitionedTreeTN, tolerance: f64) {
    assert_eq!(actual.coverage(), expected.coverage());
    assert_eq!(
        sorted(actual.projectors().cloned().collect()),
        sorted(expected.projectors().cloned().collect())
    );
    for (key, patch) in actual.iter() {
        let difference = dense_difference(patch, expected.get(key).unwrap());
        assert!(difference <= tolerance, "{key:?}: {difference:e}");
    }
}

#[test]
fn exact_sum_equals_an_add_chain_with_one_truncation_of_the_shared_keys() {
    let sites = Sites::new();
    let terms = five_terms(&sites);
    let expected = PartitionedTreeTN::from_subdomains(
        add_chain(&terms)
            .into_iter()
            .map(|(key, mut patch)| {
                if key != sites.key(2, None) {
                    assert!(patch.max_bond_dim() > CAP);
                    patch.truncate(&CENTER, capped()).unwrap();
                }
                patch
            })
            .collect(),
    )
    .unwrap();

    for engine in [SumEngine::Binary, SumEngine::Balanced, SumEngine::Nary] {
        let actual = sum(&terms, &options(GroupSum::Exact(engine))).unwrap();
        assert_same_sum(&actual, &expected, ROUNDING);
    }
}

#[test]
fn default_options_sum_exactly_with_the_default_limit() {
    let options = PartitionedSumOptions::default();
    assert_eq!(options.group_sum, GroupSum::Exact(SumEngine::Binary));
    assert_eq!(options.group_sum_limit_bytes, DEFAULT_GROUP_SUM_LIMIT_BYTES);
    assert_eq!(options.truncation.max_bond_dim(), None);
    assert_eq!(options.truncation.svd_policy(), None);
}

#[test]
fn a_key_of_one_term_is_returned_unchanged() {
    let sites = Sites::new();
    let terms = five_terms(&sites);
    let key = sites.key(2, None);
    let original = terms[4].get(&key).unwrap();
    // The cap is below the bond of the single term, which is not truncated.
    let options = PartitionedSumOptions {
        truncation: capped().with_max_bond_dim(1),
        group_sum_limit_bytes: usize::MAX,
        ..PartitionedSumOptions::default()
    };
    assert_eq!(original.max_bond_dim(), BOND);

    let refs: Vec<_> = terms.iter().collect();
    let serial = PartitionedTreeTN::sum(&refs, &CENTER, &options).unwrap();
    let on_lanes =
        PartitionedTreeTN::sum_on_lanes(&refs, &CENTER, &options, None, &mut lanes(2)).unwrap();
    for sum in [serial, on_lanes] {
        let single = sum.get(&key).unwrap();
        assert_eq!(single.data().link_dims(), original.data().link_dims());
        assert_eq!(dense_difference(single, original), 0.0);
        assert_eq!(sum.get(&sites.key(0, None)).unwrap().max_bond_dim(), 1);
    }

    // A sum of one term is that term.
    let alone = PartitionedTreeTN::sum(&refs[..1], &CENTER, &options).unwrap();
    assert_same_sum(&alone, &terms[0], 0.0);
}

/// The approximate sum `method` of the patches of `key`, computed by the
/// tree-network sums it names.
fn approximate_reference(
    terms: &[PartitionedTreeTN],
    key: &Projector,
    method: ApproximateGroupSum,
) -> SubDomainTreeTN {
    let patches: Vec<_> = terms
        .iter()
        .filter_map(|term| term.get(key))
        .map(|patch| patch.data().clone())
        .collect();
    let per_add = PerAddCutoff {
        center: &CENTER,
        cutoff: CUTOFF,
        max_bond_dim: Some(CAP),
    };
    let network = match method {
        ApproximateGroupSum::Pairwise { order } => {
            TreeTN::pairwise_sum(&patches.iter().collect::<Vec<_>>(), order, Some(per_add)).unwrap()
        }
        ApproximateGroupSum::FitWithPairwiseSeed { order, sweeps } => {
            let fit = FitOptions::new(sweeps)
                .with_svd_policy(capped().svd_policy().unwrap())
                .with_max_bond_dim(CAP);
            TreeTN::fit_sum_with_pairwise_seed(&patches, order, per_add, fit)
                .unwrap()
                .network
        }
    };
    SubDomainTreeTN::new(network, key.clone()).unwrap()
}

#[test]
fn exact_up_to_sums_each_key_by_its_number_of_terms() {
    let sites = Sites::new();
    let terms = five_terms(&sites);
    let (five, two) = (sites.key(0, None), sites.key(1, None));
    let exact = sum(&terms, &options(GroupSum::Exact(SumEngine::Binary))).unwrap();
    // The pairwise sum is told from the exact one, so equality with one of
    // them excludes the other.
    let difference = dense_difference(
        &approximate_reference(&terms, &five, PAIRWISE),
        exact.get(&five).unwrap(),
    );
    assert!(difference > DISTINCT, "{difference:e}");

    for beyond in [PAIRWISE, FIT] {
        let (by_size, exact_sums) =
            count_sums(|| sum(&terms, &options(GroupSum::exact_up_to(4, beyond))).unwrap());
        assert_eq!(exact_sums, 1, "{beyond:?}");
        assert_eq!(
            dense_difference(by_size.get(&two).unwrap(), exact.get(&two).unwrap()),
            0.0
        );
        let approximate = by_size.get(&five).unwrap();
        let reference = approximate_reference(&terms, &five, beyond);
        let difference = dense_difference(approximate, &reference);
        assert!(difference <= ROUNDING, "{beyond:?}: {difference:e}");
        assert!(approximate.max_bond_dim() <= CAP);
    }

    // With five terms allowed an exact sum, every key is summed exactly.
    let (all_exact, exact_sums) =
        count_sums(|| sum(&terms, &options(GroupSum::exact_up_to(5, PAIRWISE))).unwrap());
    assert_eq!(exact_sums, 2);
    assert_same_sum(&all_exact, &exact, 0.0);
}

/// Three terms with different layouts: the whole domain; `k = 0`; and
/// `k = 0` and `k = 1` split by the first site.
fn terms_with_different_layouts(sites: &Sites) -> Vec<PartitionedTreeTN> {
    let mut rng = Lcg(0x5eed_4781);
    vec![
        sites.term(&[Projector::new()], &mut rng),
        sites.term(&[sites.key(0, None)], &mut rng),
        sites.term(&[sites.key(0, Some(0)), sites.key(1, Some(2))], &mut rng),
    ]
}

/// An exact sum whose truncation discards rounding only.
fn uncapped() -> PartitionedSumOptions {
    PartitionedSumOptions {
        truncation: TruncationOptions::default().with_svd_policy(SvdTruncationPolicy::new(1e-14)),
        ..PartitionedSumOptions::default()
    }
}

#[test]
fn different_layouts_are_refined_onto_their_common_refinement() {
    let sites = Sites::new();
    let terms = terms_with_different_layouts(&sites);
    let refs: Vec<_> = terms.iter().collect();
    let atoms = PartitionedTreeTN::common_refinement(&refs).unwrap();

    let sum = sum(&terms, &uncapped()).unwrap();
    assert_eq!(
        sorted(sum.projectors().cloned().collect()),
        sorted(atoms.clone())
    );
    let dense = |partition: &PartitionedTreeTN| partition.to_treetn().unwrap().to_dense().unwrap();
    let expected = dense(&terms[0])
        .add(&dense(&terms[1]))
        .unwrap()
        .add(&dense(&terms[2]))
        .unwrap();
    let difference = dense(&sum).sub(&expected).unwrap().maxabs().unwrap();
    assert!(difference <= 100.0 * ROUNDING, "{difference:e}");

    // The refinement is refused one atom above the limit.
    let sum_with_limit =
        |limit| PartitionedTreeTN::sum_with(&refs, &CENTER, &uncapped(), limit).map(|_| ());
    sum_with_limit(atoms.len()).unwrap();
    match sum_with_limit(atoms.len() - 1) {
        Err(PartitionedTreeTNError::RefinementTooLarge { atoms: count, .. }) => {
            assert_eq!(count, atoms.len());
        }
        other => panic!("expected RefinementTooLarge, got {other:?}"),
    }
}

#[test]
fn the_coverage_is_the_intersection_of_the_coverages_of_all_terms() {
    let sites = Sites::new();
    let mut terms = terms_with_different_layouts(&sites);
    // Known on `k = 0` or `k = 1`, and known on `k = 0` alone.
    terms[2] = terms[2]
        .clone()
        .with_coverage(vec![sites.key(0, None), sites.key(1, None)])
        .unwrap();
    terms[1] = terms[1]
        .clone()
        .with_coverage(vec![sites.key(0, None)])
        .unwrap();
    let refs: Vec<_> = terms.iter().collect();

    let expected = add_chain(&terms);
    let serial = sum(&terms, &uncapped()).unwrap();
    assert_eq!(serial.coverage(), Some(&[sites.key(0, None)][..]));
    assert!(serial.projectors().all(|key| key.get(&sites.k) == Some(0)));
    assert_same_sum(&serial, &expected, 100.0 * ROUNDING);

    let on_lanes =
        PartitionedTreeTN::sum_on_lanes(&refs, &CENTER, &uncapped(), None, &mut lanes(2)).unwrap();
    assert_same_sum(&on_lanes, &expected, 100.0 * ROUNDING);
}

/// The operation, term count and estimate of a `GroupSumLimit` error.
fn refused(result: Result<PartitionedTreeTN>) -> (&'static str, usize, usize) {
    match result {
        Err(PartitionedTreeTNError::GroupSumLimit {
            operation,
            terms,
            estimated_bytes,
            ..
        }) => (operation, terms, estimated_bytes),
        other => panic!(
            "expected GroupSumLimit, got {:?}",
            other.map(|partition| partition.len())
        ),
    }
}

#[test]
fn every_group_is_checked_against_the_limit_before_any_sum_is_built() {
    let sites = Sites::new();
    let terms = five_terms(&sites);
    let refs: Vec<_> = terms.iter().collect();
    let with_limit = |group_sum, group_sum_limit_bytes| PartitionedSumOptions {
        group_sum_limit_bytes,
        ..options(group_sum)
    };
    let exact = GroupSum::Exact(SumEngine::Binary);
    let (operation, count, large) = refused(sum(
        &terms
            .iter()
            .map(|term| select(term, &sites.k, 0))
            .collect::<Vec<_>>(),
        &with_limit(exact, 0),
    ));
    assert_eq!((operation, count), ("sum", 5));

    // The two-term group fits this limit, but is not built.
    let (result, built) = count_sums(|| sum(&terms, &with_limit(exact, large - 1)));
    assert_eq!(refused(result), ("sum", 5, large));
    assert_eq!(built, 0);
    sum(&terms, &with_limit(exact, large)).unwrap();

    let on_lanes = PartitionedTreeTN::sum_on_lanes(
        &refs,
        &CENTER,
        &with_limit(exact, large - 1),
        None,
        &mut lanes(2),
    );
    assert_eq!(refused(on_lanes), ("sum_on_lanes", 5, large));

    // Keys of one term are not summed, so no limit refuses them.
    let one_term_each = [
        select(&terms[0], &sites.k, 1),
        select(&terms[4], &sites.k, 2),
    ];
    let no_sum = with_limit(exact, 0);
    let copied = sum(&one_term_each, &no_sum).unwrap();
    let copied_on_lanes = PartitionedTreeTN::sum_on_lanes(
        &one_term_each.iter().collect::<Vec<_>>(),
        &CENTER,
        &no_sum,
        None,
        &mut lanes(2),
    )
    .unwrap();
    assert_same_sum(&copied, &add_chain(&one_term_each), 0.0);
    assert_same_sum(&copied_on_lanes, &copied, 0.0);

    // The capped seed of an approximate sum is within it.
    let fitted = sum(
        &terms,
        &with_limit(GroupSum::exact_up_to(4, FIT), large - 1),
    )
    .unwrap();
    assert!(fitted.get(&sites.key(0, None)).unwrap().max_bond_dim() <= CAP);
}

#[test]
fn the_sum_on_lanes_equals_the_serial_one() {
    let sites = Sites::new();
    let equal_layouts = five_terms(&sites);
    let different_layouts = terms_with_different_layouts(&sites);
    for (terms, options) in [
        (&equal_layouts, options(GroupSum::Exact(SumEngine::Binary))),
        (&equal_layouts, options(GroupSum::exact_up_to(4, PAIRWISE))),
        (&equal_layouts, options(GroupSum::exact_up_to(4, FIT))),
        (&different_layouts, uncapped()),
    ] {
        let refs: Vec<_> = terms.iter().collect();
        let serial = sum(terms, &options).unwrap();
        let k = [sites.k.clone()];
        for item_sites in [None, Some(&[][..]), Some(&k[..])] {
            let on_lanes = |count| {
                PartitionedTreeTN::sum_on_lanes(
                    &refs,
                    &CENTER,
                    &options,
                    item_sites,
                    &mut lanes(count),
                )
                .unwrap()
            };
            let one_lane = on_lanes(1);
            assert_same_sum(&one_lane, &serial, 100.0 * ROUNDING);
            assert_same_sum(&on_lanes(2), &one_lane, 0.0);
        }
    }
}

#[test]
fn the_sum_on_lanes_refuses_item_sites_that_a_key_does_not_fix() {
    let sites = Sites::new();
    let mut rng = Lcg(0x5eed_0009);
    // Each term is known on its own key only, so the sum has no key left, and
    // the item sites are still refused.
    let mut known_on = |value| {
        let key = sites.key(value, None);
        sites
            .term(std::slice::from_ref(&key), &mut rng)
            .with_coverage(vec![key])
            .unwrap()
    };
    let without_common_key = vec![known_on(0), known_on(1)];
    let sum_on_lanes = |terms: &[PartitionedTreeTN], item_site: &DynIndex| {
        PartitionedTreeTN::sum_on_lanes(
            &terms.iter().collect::<Vec<_>>(),
            &CENTER,
            &options(GroupSum::default()),
            Some(std::slice::from_ref(item_site)),
            &mut lanes(2),
        )
    };
    let empty = sum_on_lanes(&without_common_key, &sites.k).unwrap();
    assert_eq!((empty.len(), empty.coverage()), (0, Some(&[][..])));

    for terms in [five_terms(&sites), without_common_key] {
        for index in [sites.sites[0].clone(), DynIndex::new_dyn(2)] {
            assert!(matches!(
                sum_on_lanes(&terms, &index),
                Err(PartitionedTreeTNError::InvalidItemSites { index: refused }) if refused == index
            ));
        }
    }
}

#[test]
fn invalid_operands_and_options_are_refused() {
    let sites = Sites::new();
    let terms = five_terms(&sites);
    let exact = options(GroupSum::default());

    assert!(matches!(
        sum(&[], &exact),
        Err(PartitionedTreeTNError::Empty)
    ));
    assert!(matches!(
        sum(&[terms[0].clone(), PartitionedTreeTN::default()], &exact),
        Err(PartitionedTreeTNError::Empty)
    ));
    assert!(matches!(
        PartitionedTreeTN::sum(&[&terms[0], &terms[1]], &NODES, &exact),
        Err(PartitionedTreeTNError::InvalidCenter)
    ));
    // Only the third term has other site indices.
    let other_sites = five_terms(&Sites::new());
    assert!(matches!(
        sum(
            &[terms[0].clone(), terms[1].clone(), other_sites[0].clone()],
            &exact
        ),
        Err(PartitionedTreeTNError::SiteIndexMismatch)
    ));
    assert!(matches!(
        sum(
            &terms,
            &PartitionedSumOptions {
                truncation: capped().with_max_bond_dim(0),
                ..exact
            }
        ),
        Err(PartitionedTreeTNError::InvalidOptions { .. })
    ));

    // An approximate sum needs a relative policy, whatever the group sizes.
    let absolute = PartitionedSumOptions {
        truncation: capped().with_svd_policy(SvdTruncationPolicy::new(1e-12).with_absolute()),
        group_sum: GroupSum::exact_up_to(5, FIT),
        ..exact
    };
    let refs: Vec<_> = terms.iter().collect();
    for (result, name) in [
        (PartitionedTreeTN::sum(&refs, &CENTER, &absolute), "sum"),
        (
            PartitionedTreeTN::sum_on_lanes(&refs, &CENTER, &absolute, None, &mut lanes(1)),
            "sum_on_lanes",
        ),
    ] {
        assert!(matches!(
            result,
            Err(PartitionedTreeTNError::InvalidOptions { operation, .. }) if operation == name
        ));
    }
}

/// A two-node operator in one patch. Its second node holds the matrix
/// `values`, or is an implicit identity.
fn operator_patch(sites: &[DynIndex], values: Option<[f64; 4]>) -> PartitionedTreeTN {
    let head = |bond: &DynIndex| {
        IdxTensor::from_dense(
            vec![sites[0].clone(), sites[1].clone(), bond.clone()],
            vec![1.0, 2.0, 3.0, 4.0],
        )
        .unwrap()
    };
    let bond = DynIndex::new_dyn(1);
    let patch = match values {
        Some(values) => {
            let tail = IdxTensor::from_dense(
                vec![sites[2].clone(), sites[3].clone(), bond.clone()],
                values.to_vec(),
            )
            .unwrap();
            let tree = TreeTN::from_tensors(vec![head(&bond), tail], vec![0, 1]).unwrap();
            SubDomainTreeTN::from_treetn(tree).unwrap()
        }
        None => {
            let tail = IdxTensor::from_dense(vec![bond.clone()], vec![1.0]).unwrap();
            let tree = TreeTN::from_tensors(vec![head(&bond), tail], vec![0, 1]).unwrap();
            SubDomainTreeTN::with_implicit_identity_nodes(tree, Projector::new(), [1]).unwrap()
        }
    };
    PartitionedTreeTN::from_subdomain(patch).unwrap()
}

#[test]
fn implicit_identity_patches_sum_with_each_other_but_not_with_full_patches() {
    let sites: Vec<_> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let implicit = operator_patch(&sites, None);
    let full = operator_patch(&sites, Some([1.0, 0.0, 0.0, 1.0]));
    let options = uncapped();

    let sum = PartitionedTreeTN::sum(&[&implicit, &implicit, &implicit], &0, &options).unwrap();
    let patch = sum.get(&Projector::new()).unwrap();
    assert!(patch.has_implicit_identity_nodes());
    let expected = implicit.add(&implicit).unwrap().add(&implicit).unwrap();
    let difference = dense_difference(patch, expected.get(&Projector::new()).unwrap());
    assert!(difference <= ROUNDING, "{difference:e}");

    let mixed = [&implicit, &full];
    for result in [
        PartitionedTreeTN::sum(&mixed, &0, &options),
        PartitionedTreeTN::sum_on_lanes(&mixed, &0, &options, None, &mut lanes(2)),
    ] {
        assert!(matches!(
            result,
            Err(PartitionedTreeTNError::ImplicitIdentityUnsupported { .. })
        ));
    }
}
