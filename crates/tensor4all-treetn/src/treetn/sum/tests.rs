//! `TreeTN::exact_sum`: the engines build the same network, `NaryWithin`
//! switches at its limit, and the size estimate is the built sum's.

use tensor4all_core::{AnyScalar, DynIndex, IdxTensor, IndexLike, TensorElement};

use super::*;
use crate::{fit_sum_with_report, FitOptions};

fn diagonal_term<T: TensorElement + From<f64> + Copy>(
    site: &[DynIndex],
    values: [T; 2],
) -> TreeTN<IdxTensor, usize> {
    let bond = DynIndex::new_dyn(2);
    TreeTN::from_tensors(
        vec![
            IdxTensor::from_dense(
                vec![site[0].clone(), bond.clone()],
                vec![T::from(1.0), T::from(0.0), T::from(0.0), T::from(1.0)],
            )
            .unwrap(),
            IdxTensor::from_dense(
                vec![bond, site[1].clone()],
                vec![values[0], T::from(0.0), T::from(0.0), values[1]],
            )
            .unwrap(),
        ],
        vec![0, 1],
    )
    .unwrap()
}

#[test]
fn pairwise_fit_recovers_all_summands_after_seed_truncation() {
    let sites: Vec<_> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    for phase in [AnyScalar::new_real(1.0), AnyScalar::new_complex(0.0, 1.0)] {
        let term = if phase.is_complex() {
            diagonal_term(
                &sites,
                [
                    num_complex::Complex64::new(0.0, 3.0),
                    num_complex::Complex64::new(0.0, 1.0),
                ],
            )
        } else {
            diagonal_term(&sites, [3.0, 1.0])
        };
        let terms = vec![term; 3];
        for order in [PairwiseSumOrder::Sequential, PairwiseSumOrder::Balanced] {
            let result = TreeTN::fit_sum_with_pairwise_seed(
                &terms,
                order,
                PerAddCutoff {
                    center: &0,
                    cutoff: 0.0,
                    max_bond_dim: Some(1),
                },
                FitOptions::new(1).with_max_bond_dim(2),
            )
            .unwrap();
            let expected = IdxTensor::from_dense(sites.clone(), vec![9.0, 0.0, 0.0, 3.0])
                .unwrap()
                .scale(phase.clone())
                .unwrap();
            assert!(
                result
                    .network
                    .to_dense()
                    .unwrap()
                    .sub(&expected)
                    .unwrap()
                    .maxabs()
                    .unwrap()
                    < 1e-12
            );
            assert_eq!(result.network.link_dims(), vec![2]);
        }
    }
}

#[test]
fn sum_fit_reports_discarded_norm_for_each_region() {
    let sites: Vec<_> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    for phase in [AnyScalar::new_real(1.0), AnyScalar::new_complex(0.0, 1.0)] {
        let terms = vec![diagonal_term(&sites, [3.0, 1.0])
            .scale(phase.clone())
            .unwrap()];
        let result = fit_sum_with_report(
            &terms,
            &terms[0],
            &0,
            FitOptions::new(1).with_max_bond_dim(1),
        )
        .unwrap();
        assert_eq!(result.truncations.len(), 2);
        for report in &result.truncations {
            assert!(report.region == [0, 1] || report.region == [1, 0]);
            assert!((report.discarded_norm - 1.0).abs() < 1e-12, "{report:?}");
        }
        let expected = IdxTensor::from_dense(sites.clone(), vec![3.0, 0.0, 0.0, 0.0])
            .unwrap()
            .scale(phase.clone())
            .unwrap();
        assert!(
            result
                .network
                .to_dense()
                .unwrap()
                .sub(&expected)
                .unwrap()
                .maxabs()
                .unwrap()
                < 1e-12
        );
    }
}

#[test]
fn pairwise_fit_zero_sweeps_returns_the_seed_and_one_site_has_no_regions() {
    let sites: Vec<_> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    let terms = vec![diagonal_term(&sites, [3.0, 1.0]); 3];
    let result = TreeTN::fit_sum_with_pairwise_seed(
        &terms,
        PairwiseSumOrder::Sequential,
        PerAddCutoff {
            center: &0,
            cutoff: 0.0,
            max_bond_dim: Some(1),
        },
        FitOptions::new(0).with_max_bond_dim(2),
    )
    .unwrap();
    let expected = IdxTensor::from_dense(sites, vec![9.0, 0.0, 0.0, 0.0]).unwrap();
    assert!(
        result
            .network
            .to_dense()
            .unwrap()
            .sub(&expected)
            .unwrap()
            .maxabs()
            .unwrap()
            < 1e-12
    );
    assert!(result.truncations.is_empty());

    let site = DynIndex::new_dyn(2);
    let term = TreeTN::<IdxTensor, usize>::from_tensors(
        vec![IdxTensor::from_dense(vec![site], vec![1.0, 2.0]).unwrap()],
        vec![0],
    )
    .unwrap();
    let result = TreeTN::fit_sum_with_pairwise_seed(
        &[term.clone(), term],
        PairwiseSumOrder::Balanced,
        PerAddCutoff {
            center: &0,
            cutoff: 0.0,
            max_bond_dim: None,
        },
        FitOptions::new(1),
    )
    .unwrap();
    assert_eq!(
        result.network.to_dense().unwrap().to_vec::<f64>().unwrap(),
        vec![2.0, 4.0]
    );
    assert!(result.truncations.is_empty());
}

#[test]
fn pairwise_fit_rejects_invalid_seed_and_fit_options_before_shortcuts() {
    let sites: Vec<_> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    let terms = vec![diagonal_term(&sites, [3.0, 1.0])];
    let seed = || PerAddCutoff {
        center: &0,
        cutoff: 0.0,
        max_bond_dim: None,
    };
    for options in [
        FitOptions::new(0).with_max_bond_dim(0),
        FitOptions::new(0).with_convergence_tol(f64::NAN),
    ] {
        assert!(TreeTN::fit_sum_with_pairwise_seed(
            &terms,
            PairwiseSumOrder::Sequential,
            seed(),
            options
        )
        .is_err());
    }
    for invalid in [
        PerAddCutoff {
            cutoff: f64::NAN,
            ..seed()
        },
        PerAddCutoff {
            max_bond_dim: Some(0),
            ..seed()
        },
        PerAddCutoff {
            center: &99,
            ..seed()
        },
    ] {
        assert!(TreeTN::fit_sum_with_pairwise_seed(
            &terms,
            PairwiseSumOrder::Sequential,
            invalid,
            FitOptions::new(0)
        )
        .is_err());
    }
    assert!(TreeTN::<IdxTensor, usize>::fit_sum_with_pairwise_seed(
        &[],
        PairwiseSumOrder::Sequential,
        seed(),
        FitOptions::new(0)
    )
    .is_err());
}

#[test]
fn pairwise_fit_branching_result_and_ranks_repeat() {
    let sites = star_sites();
    let terms = star_terms(&sites);
    let run = || {
        TreeTN::fit_sum_with_pairwise_seed(
            &terms,
            PairwiseSumOrder::Balanced,
            PerAddCutoff {
                center: &0,
                cutoff: 1e-3,
                max_bond_dim: Some(1),
            },
            FitOptions::new(2).with_max_bond_dim(2),
        )
        .unwrap()
    };
    let first = run();
    let second = run();
    assert_eq!(first.network.link_dims(), second.network.link_dims());
    assert_eq!(first.truncations.len(), 12);
    assert_eq!(first.truncations.len(), second.truncations.len());
    let expected = TreeTN::add_many(&terms.iter().collect::<Vec<_>>())
        .unwrap()
        .to_dense()
        .unwrap();
    let dense = first.network.to_dense().unwrap();
    assert!(dense.sub(&expected).unwrap().maxabs().unwrap() < 1e-10);
    assert!(
        dense
            .sub(&second.network.to_dense().unwrap())
            .unwrap()
            .maxabs()
            .unwrap()
            < 1e-12
    );
}

/// A four-node star `1 - 0 - 2, 0 - 3` over `sites`, with bond dimensions
/// `bonds` to the leaves and values derived from `seed`.
fn star_term(sites: &[DynIndex], bonds: [usize; 3], seed: usize) -> TreeTN<IdxTensor, usize> {
    let values = |len: usize, seed: usize| -> Vec<f64> {
        (0..len)
            .map(|k| ((seed * 31 + k) as f64 * 0.618).sin())
            .collect()
    };
    let links: Vec<DynIndex> = bonds.iter().map(|&dim| DynIndex::new_dyn(dim)).collect();
    let mut tensors = vec![IdxTensor::from_dense(
        vec![
            sites[0].clone(),
            links[0].clone(),
            links[1].clone(),
            links[2].clone(),
        ],
        values(2 * bonds.iter().product::<usize>(), seed),
    )
    .unwrap()];
    for (leaf, link) in links.iter().enumerate() {
        tensors.push(
            IdxTensor::from_dense(
                vec![link.clone(), sites[leaf + 1].clone()],
                values(2 * link.dim(), seed + leaf + 1),
            )
            .unwrap(),
        );
    }
    TreeTN::from_tensors(tensors, vec![0, 1, 2, 3]).unwrap()
}

fn star_sites() -> Vec<DynIndex> {
    (0..4).map(|_| DynIndex::new_dyn(2)).collect()
}

const BONDS: [[usize; 3]; 3] = [[1, 2, 3], [2, 1, 1], [3, 2, 2]];

/// Summed bonds 6, 5, 6: center 2 * 6 * 5 * 6 elements, leaves 6 * 2, 5 * 2
/// and 6 * 2, at 16 bytes each.
const STAR_ESTIMATE: usize = (2 * 6 * 5 * 6 + 6 * 2 + 5 * 2 + 6 * 2) * 16;

fn star_terms(sites: &[DynIndex]) -> Vec<TreeTN<IdxTensor, usize>> {
    BONDS
        .iter()
        .enumerate()
        .map(|(seed, &bonds)| star_term(sites, bonds, 10 * seed))
        .collect()
}

fn assert_same_tensors(left: &TreeTN<IdxTensor, usize>, right: &TreeTN<IdxTensor, usize>) {
    for node in left.node_names() {
        let a = left.tensor(left.node_index(&node).unwrap()).unwrap();
        let b = right.tensor(right.node_index(&node).unwrap()).unwrap();
        assert_eq!(a.dims(), b.dims(), "node {node}");
        assert_eq!(
            a.to_vec::<f64>().unwrap(),
            b.to_vec::<f64>().unwrap(),
            "node {node}"
        );
    }
}

#[test]
fn exact_sum_engines_build_the_same_network() {
    let sites = star_sites();
    let terms = star_terms(&sites);
    let refs: Vec<_> = terms.iter().collect();

    let binary = TreeTN::exact_sum(&refs, SumEngine::Binary).unwrap();
    let nary = TreeTN::exact_sum(&refs, SumEngine::Nary).unwrap();

    assert!(!binary.used_nary);
    assert!(nary.used_nary);
    assert_eq!(binary.estimated_nary_bytes, STAR_ESTIMATE);
    assert_eq!(nary.estimated_nary_bytes, STAR_ESTIMATE);
    assert_same_tensors(&binary.network, &nary.network);
}

#[test]
fn exact_sum_default_engine_is_binary() {
    let sites = star_sites();
    let terms = star_terms(&sites);
    let refs: Vec<_> = terms.iter().collect();

    let sum = TreeTN::exact_sum(&refs, SumEngine::default()).unwrap();

    assert!(!sum.used_nary);
}

#[test]
fn nary_within_switches_exactly_at_its_limit() {
    let sites = star_sites();
    let terms = star_terms(&sites);
    let refs: Vec<_> = terms.iter().collect();

    let at_limit = TreeTN::exact_sum(
        &refs,
        SumEngine::NaryWithin {
            limit_bytes: STAR_ESTIMATE,
        },
    )
    .unwrap();
    let below_limit = TreeTN::exact_sum(
        &refs,
        SumEngine::NaryWithin {
            limit_bytes: STAR_ESTIMATE - 1,
        },
    )
    .unwrap();

    assert!(at_limit.used_nary);
    assert!(!below_limit.used_nary);
    assert_same_tensors(&at_limit.network, &below_limit.network);
}

#[test]
fn exact_sum_of_one_term_returns_it() {
    let sites = star_sites();
    let term = star_term(&sites, [1, 2, 3], 0);

    for engine in [SumEngine::Binary, SumEngine::Nary] {
        let sum = TreeTN::exact_sum(&[&term], engine).unwrap();
        assert_same_tensors(&sum.network, &term);
        assert_eq!(sum.network.link_dims(), term.link_dims());
    }
}

#[test]
fn exact_sum_checks_the_terms_before_estimating() {
    let sites = star_sites();
    let term = star_term(&sites, [1, 1, 1], 0);
    let single = TreeTN::<IdxTensor, usize>::from_tensors(
        vec![IdxTensor::from_dense(vec![sites[0].clone()], vec![1.0, 2.0]).unwrap()],
        vec![0],
    )
    .unwrap();

    let no_terms = TreeTN::<IdxTensor, usize>::exact_sum(&[], SumEngine::Nary).unwrap_err();
    assert!(
        format!("{no_terms:#}").contains("at least one term"),
        "{no_terms:#}"
    );
    let mismatch = TreeTN::exact_sum(&[&term, &single], SumEngine::Nary).unwrap_err();
    assert!(
        format!("{mismatch:#}").contains("different topologies"),
        "{mismatch:#}"
    );
}

#[test]
fn the_sum_estimate_matches_exact_sum_and_checks_the_terms() {
    let sites = star_sites();
    let terms = star_terms(&sites);
    let refs: Vec<_> = terms.iter().collect();
    assert_eq!(
        TreeTN::estimate_exact_sum_bytes(&refs).unwrap(),
        STAR_ESTIMATE
    );

    let single = TreeTN::<IdxTensor, usize>::from_tensors(
        vec![IdxTensor::from_dense(vec![sites[0].clone()], vec![1.0, 2.0]).unwrap()],
        vec![0],
    )
    .unwrap();
    let no_terms = TreeTN::<IdxTensor, usize>::estimate_exact_sum_bytes(&[]).unwrap_err();
    assert!(
        format!("{no_terms:#}").contains("at least one term"),
        "{no_terms:#}"
    );
    let mismatch = TreeTN::estimate_exact_sum_bytes(&[&terms[0], &single]).unwrap_err();
    assert!(
        format!("{mismatch:#}").contains("different topologies"),
        "{mismatch:#}"
    );
}

#[test]
fn balanced_engine_builds_the_same_network() {
    let sites = star_sites();
    let terms = star_terms(&sites);
    let refs: Vec<_> = terms.iter().collect();

    let binary = TreeTN::exact_sum(&refs, SumEngine::Binary).unwrap();
    let balanced = TreeTN::exact_sum(&refs, SumEngine::Balanced).unwrap();
    let nary = TreeTN::exact_sum(&refs, SumEngine::Nary).unwrap();

    assert!(!balanced.used_nary);
    assert_eq!(balanced.estimated_nary_bytes, STAR_ESTIMATE);
    assert_same_tensors(&balanced.network, &binary.network);
    assert_same_tensors(&balanced.network, &nary.network);
}

#[test]
fn pairwise_sum_without_cutoff_equals_the_exact_engines() {
    let sites = star_sites();
    let terms = star_terms(&sites);
    let refs: Vec<_> = terms.iter().collect();

    let sequential = TreeTN::pairwise_sum(&refs, PairwiseSumOrder::Sequential, None).unwrap();
    let balanced = TreeTN::pairwise_sum(&refs, PairwiseSumOrder::Balanced, None).unwrap();
    let nary = TreeTN::exact_sum(&refs, SumEngine::Nary).unwrap();

    assert_same_tensors(&sequential, &balanced);
    assert_same_tensors(&sequential, &nary.network);
    assert_eq!(sequential.link_dims(), balanced.link_dims());
}

#[test]
fn pairwise_sum_balanced_odd_level_carries_a_term_up() {
    let sites = star_sites();
    let terms = star_terms(&sites);
    for count in 1..=terms.len() {
        let refs: Vec<_> = terms[..count].iter().collect();
        let balanced = TreeTN::pairwise_sum(&refs, PairwiseSumOrder::Balanced, None).unwrap();
        let sequential = TreeTN::pairwise_sum(&refs, PairwiseSumOrder::Sequential, None).unwrap();
        let nary = TreeTN::exact_sum(&refs, SumEngine::Nary).unwrap();
        assert_same_tensors(&balanced, &sequential);
        assert_same_tensors(&balanced, &nary.network);
    }
}

#[test]
fn pairwise_sum_truncates_after_every_add() {
    let sites = star_sites();
    let terms = star_terms(&sites);
    let refs: Vec<_> = terms.iter().collect();
    let exact = TreeTN::exact_sum(&refs, SumEngine::Nary).unwrap().network;

    for order in [PairwiseSumOrder::Sequential, PairwiseSumOrder::Balanced] {
        let truncated = TreeTN::pairwise_sum(
            &refs,
            order,
            Some(PerAddCutoff {
                center: &0,
                cutoff: 1.0e-20,
                max_bond_dim: Some(2),
            }),
        )
        .unwrap();
        // The per-add cap holds on every bond of the result.
        assert!(truncated.link_dims().iter().all(|&dim| dim <= 2));
        // An unattainably small per-add cutoff still reproduces the sum to
        // round-off on this fixture.
        let exact_dense = exact.to_dense().unwrap();
        assert!(
            truncated
                .to_dense()
                .unwrap()
                .distance(&exact_dense)
                .unwrap()
                < 1.0e-10
        );
    }
}

#[test]
fn pairwise_sum_rejects_invalid_per_add_cutoffs() {
    let sites = star_sites();
    let terms = star_terms(&sites);
    let refs: Vec<_> = terms.iter().collect();

    for cutoff in [-1.0, f64::NAN, f64::INFINITY] {
        let error = TreeTN::pairwise_sum(
            &refs,
            PairwiseSumOrder::Balanced,
            Some(PerAddCutoff {
                center: &0,
                cutoff,
                max_bond_dim: None,
            }),
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("threshold"), "{error:#}");
    }

    let zero_cap = TreeTN::pairwise_sum(
        &refs,
        PairwiseSumOrder::Sequential,
        Some(PerAddCutoff {
            center: &0,
            cutoff: 1.0e-12,
            max_bond_dim: Some(0),
        }),
    )
    .unwrap_err();
    assert!(
        format!("{zero_cap:#}").contains("max_bond_dim"),
        "{zero_cap:#}"
    );

    let no_terms = TreeTN::<IdxTensor, usize>::pairwise_sum(
        &[],
        PairwiseSumOrder::Balanced,
        Some(PerAddCutoff {
            center: &0,
            cutoff: 1.0e-12,
            max_bond_dim: None,
        }),
    )
    .unwrap_err();
    assert!(
        format!("{no_terms:#}").contains("at least one term"),
        "{no_terms:#}"
    );

    for inputs in [&refs[..1], refs.as_slice()] {
        let bad_center = TreeTN::pairwise_sum(
            inputs,
            PairwiseSumOrder::Balanced,
            Some(PerAddCutoff {
                center: &99,
                cutoff: 1.0e-12,
                max_bond_dim: None,
            }),
        )
        .unwrap_err();
        assert!(matches!(
            bad_center,
            TreeTNOperationError::InvalidGraph { .. }
        ));
    }
}

#[test]
fn pairwise_sum_on_session_matches_pairwise_sum_across_orders_and_cutoffs() {
    use tensor4all_tensorbackend::{explicit::Session, CpuBackend};

    let sites = star_sites();
    let terms = star_terms(&sites);
    let refs: Vec<_> = terms.iter().collect();

    let mut backend = CpuBackend::with_threads(1).unwrap();
    let mut session = Session::new(backend.engine_mut());

    for order in [PairwiseSumOrder::Sequential, PairwiseSumOrder::Balanced] {
        // Exact (no per-add cutoff)
        let expected = TreeTN::pairwise_sum(&refs, order, None).unwrap();
        let actual = TreeTN::pairwise_sum_on_session(&refs, order, None, &mut session).unwrap();
        assert_same_tensors(&actual, &expected);

        // Binding max_bond_dim cap (exact star sum has bond dim 4 > 2)
        let capped_opts = Some(PerAddCutoff {
            center: &0,
            cutoff: 1.0e-20,
            max_bond_dim: Some(2),
        });
        let expected_capped = TreeTN::pairwise_sum(&refs, order, capped_opts).unwrap();
        let actual_capped =
            TreeTN::pairwise_sum_on_session(&refs, order, capped_opts, &mut session).unwrap();
        assert!(actual_capped.link_dims().iter().all(|&dim| dim <= 2));
        assert_eq!(actual_capped.link_dims(), expected_capped.link_dims());
        assert!(
            actual_capped
                .to_dense()
                .unwrap()
                .distance(&expected_capped.to_dense().unwrap())
                .unwrap()
                < 1.0e-12
        );

        // Binding cutoff without max_bond_dim
        let cutoff_opts = Some(PerAddCutoff {
            center: &0,
            cutoff: 0.2,
            max_bond_dim: None,
        });
        let expected_cut = TreeTN::pairwise_sum(&refs, order, cutoff_opts).unwrap();
        let actual_cut =
            TreeTN::pairwise_sum_on_session(&refs, order, cutoff_opts, &mut session).unwrap();
        assert_eq!(actual_cut.link_dims(), expected_cut.link_dims());
        assert!(
            actual_cut
                .to_dense()
                .unwrap()
                .distance(&expected_cut.to_dense().unwrap())
                .unwrap()
                < 1.0e-12
        );
    }
}

#[test]
fn fit_sum_with_pairwise_seed_on_session_matches_global_and_improves_over_seed() {
    use tensor4all_tensorbackend::{explicit::Session, CpuBackend};

    let mut backend = CpuBackend::with_threads(1).unwrap();
    let mut session = Session::new(backend.engine_mut());

    // Multi-term fixture where per_add.max_bond_dim = Some(1) strictly binds and
    // degrades the seed, while the fit with max_bond_dim = 2 recovers the exact sum.
    let sites: Vec<_> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    for phase in [AnyScalar::new_real(1.0), AnyScalar::new_complex(0.0, 1.0)] {
        let term = if phase.is_complex() {
            diagonal_term(
                &sites,
                [
                    num_complex::Complex64::new(0.0, 3.0),
                    num_complex::Complex64::new(0.0, 1.0),
                ],
            )
        } else {
            diagonal_term(&sites, [3.0, 1.0])
        };
        let terms = vec![term; 4];
        let refs: Vec<_> = terms.iter().collect();
        let exact_dense = TreeTN::exact_sum(&refs, SumEngine::Nary)
            .unwrap()
            .network
            .to_dense()
            .unwrap();

        for order in [PairwiseSumOrder::Sequential, PairwiseSumOrder::Balanced] {
            let per_add = PerAddCutoff {
                center: &0,
                cutoff: 0.0,
                max_bond_dim: Some(1),
            };
            let seed =
                TreeTN::pairwise_sum_on_session(&refs, order, Some(per_add), &mut session).unwrap();
            assert_eq!(seed.link_dims(), vec![1]);
            let seed_err = seed.to_dense().unwrap().distance(&exact_dense).unwrap();
            assert!(
                seed_err > 0.25,
                "fixture must bind max_bond_dim on seed (seed_err = {seed_err})"
            );

            let fit_opts = FitOptions::new(2)
                .with_max_bond_dim(2)
                .with_convergence_tol(1.0e-12);
            let expected =
                TreeTN::fit_sum_with_pairwise_seed(&terms, order, per_add, fit_opts.clone())
                    .unwrap();
            let actual = TreeTN::fit_sum_with_pairwise_seed_on_session(
                &terms,
                order,
                per_add,
                fit_opts,
                &mut session,
            )
            .unwrap();

            let fit_err = actual
                .network
                .to_dense()
                .unwrap()
                .distance(&exact_dense)
                .unwrap();
            assert!(
                fit_err < 1.0e-11 && fit_err < seed_err * 1.0e-6,
                "fit_on_session must improve over seed: fit_err={fit_err}, seed_err={seed_err}"
            );
            assert!(
                actual
                    .network
                    .to_dense()
                    .unwrap()
                    .distance(&expected.network.to_dense().unwrap())
                    .unwrap()
                    < 1.0e-12
            );
            assert_eq!(actual.network.link_dims(), expected.network.link_dims());
            assert_eq!(actual.truncations.len(), expected.truncations.len());
            for (got, want) in actual.truncations.iter().zip(expected.truncations.iter()) {
                assert_eq!(got.region, want.region);
                assert!((got.discarded_norm - want.discarded_norm).abs() < 1.0e-12);
            }
        }
    }

    // One-node path (exercises single-node accumulation on session) and zero-sweep shortcut.
    let site = DynIndex::new_dyn(2);
    let one_node = TreeTN::<IdxTensor, usize>::from_tensors(
        vec![IdxTensor::from_dense(vec![site], vec![1.0_f64, 2.0]).unwrap()],
        vec![0],
    )
    .unwrap();
    let one_node_res = TreeTN::fit_sum_with_pairwise_seed_on_session(
        &[one_node.clone(), one_node.clone(), one_node],
        PairwiseSumOrder::Balanced,
        PerAddCutoff {
            center: &0,
            cutoff: 1.0e-12,
            max_bond_dim: None,
        },
        FitOptions::new(1),
        &mut session,
    )
    .unwrap();
    assert_eq!(
        one_node_res
            .network
            .to_dense()
            .unwrap()
            .to_vec::<f64>()
            .unwrap(),
        vec![3.0, 6.0]
    );
    assert!(one_node_res.truncations.is_empty());
}

#[test]
fn pairwise_sum_and_fit_on_session_complete_while_global_backend_is_held() {
    use std::sync::mpsc;
    use std::time::Duration;
    use tensor4all_tensorbackend::{explicit::Session, with_default_backend, CpuBackend};

    let sites: Vec<_> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    let terms = vec![diagonal_term(&sites, [3.0_f64, 1.0]); 3];
    let one_site = DynIndex::new_dyn(2);
    let one_node_terms = vec![
        TreeTN::<IdxTensor, usize>::from_tensors(
            vec![IdxTensor::from_dense(vec![one_site], vec![1.5_f64, -0.5]).unwrap()],
            vec![0],
        )
        .unwrap();
        3
    ];

    // A fixture with a site-free node: the two-site fit update splits with an
    // empty side, which needs singleton-boundary stack/select moves. Those
    // must run on the session too.
    let free_site = DynIndex::new_dyn(2);
    let site_free_terms: Vec<TreeTN<IdxTensor, usize>> = (0..3)
        .map(|k| {
            let bond = DynIndex::new_dyn(2);
            let scale = 1.0 + k as f64;
            TreeTN::from_tensors(
                vec![
                    IdxTensor::from_dense(
                        vec![free_site.clone(), bond.clone()],
                        vec![scale, 0.5, -1.0, 2.0],
                    )
                    .unwrap(),
                    IdxTensor::from_dense(vec![bond], vec![1.0_f64, 0.25]).unwrap(),
                ],
                vec![0, 1],
            )
            .unwrap()
        })
        .collect();

    // Warm global runtime and compute reference norms before holding the global backend.
    let expected_sum_norm = {
        let refs: Vec<_> = terms.iter().collect();
        TreeTN::exact_sum(&refs, SumEngine::Nary)
            .unwrap()
            .network
            .norm()
            .unwrap()
    };
    let expected_one_node_norm = {
        let refs: Vec<_> = one_node_terms.iter().collect();
        TreeTN::exact_sum(&refs, SumEngine::Nary)
            .unwrap()
            .network
            .norm()
            .unwrap()
    };

    let expected_site_free_norm = {
        let refs: Vec<_> = site_free_terms.iter().collect();
        TreeTN::exact_sum(&refs, SumEngine::Nary)
            .unwrap()
            .network
            .norm()
            .unwrap()
    };
    // Reference for the per-add cap that binds (bond 2 -> 1): the capped seed
    // differs from the exact sum, so this pins that the cap ran.
    let (expected_capped_norm, capped_link_dims) = {
        let refs: Vec<_> = terms.iter().collect();
        let mut capped = TreeTN::pairwise_sum(
            &refs,
            PairwiseSumOrder::Balanced,
            Some(PerAddCutoff {
                center: &0,
                cutoff: 0.0,
                max_bond_dim: Some(1),
            }),
        )
        .unwrap();
        (capped.norm().unwrap(), capped.link_dims())
    };
    assert_eq!(capped_link_dims, vec![1]);
    assert!((expected_capped_norm - expected_sum_norm).abs() > 1.0e-3);

    let (pairwise_norm, fit_norm, one_node_fit_norm, site_free_norm, discarded_count) =
        with_default_backend(|_global| {
            let (ready_tx, ready_rx) = mpsc::channel();
            let (go_tx, go_rx) = mpsc::channel::<()>();
            let (done_tx, done_rx) = mpsc::channel::<Result<(f64, f64, f64, f64, usize), String>>();

            let worker = std::thread::spawn(move || {
                let outcome = (|| -> Result<(f64, f64, f64, f64, usize), String> {
                    let mut backend =
                        CpuBackend::with_threads(1).map_err(|error| error.to_string())?;
                    ready_tx.send(()).expect("signal session ready");
                    go_rx.recv().expect("start session work");
                    let mut session = Session::new(backend.engine_mut());

                    let refs: Vec<_> = terms.iter().collect();
                    let mut pairwise = TreeTN::pairwise_sum_on_session(
                        &refs,
                        PairwiseSumOrder::Balanced,
                        Some(PerAddCutoff {
                            center: &0,
                            cutoff: 0.0,
                            max_bond_dim: Some(1),
                        }),
                        &mut session,
                    )
                    .map_err(|error| error.to_string())?;
                    if pairwise.link_dims() != vec![1] {
                        return Err("per-add cap did not bind on the session route".into());
                    }
                    let pairwise_norm = pairwise
                        .norm_on_session(&mut session)
                        .map_err(|error| error.to_string())?;

                    let mut fitted = TreeTN::fit_sum_with_pairwise_seed_on_session(
                        &terms,
                        PairwiseSumOrder::Sequential,
                        PerAddCutoff {
                            center: &0,
                            cutoff: 0.0,
                            max_bond_dim: Some(1),
                        },
                        FitOptions::new(2)
                            .with_max_bond_dim(2)
                            .with_convergence_tol(1.0e-12),
                        &mut session,
                    )
                    .map_err(|error| error.to_string())?;
                    let fit_norm = fitted
                        .network
                        .norm_on_session(&mut session)
                        .map_err(|error| error.to_string())?;

                    let mut one_node_fitted = TreeTN::fit_sum_with_pairwise_seed_on_session(
                        &one_node_terms,
                        PairwiseSumOrder::Balanced,
                        PerAddCutoff {
                            center: &0,
                            cutoff: 0.0,
                            max_bond_dim: None,
                        },
                        FitOptions::new(1),
                        &mut session,
                    )
                    .map_err(|error| error.to_string())?;
                    let one_node_fit_norm = one_node_fitted
                        .network
                        .norm_on_session(&mut session)
                        .map_err(|error| error.to_string())?;

                    let mut site_free_fitted = TreeTN::fit_sum_with_pairwise_seed_on_session(
                        &site_free_terms,
                        PairwiseSumOrder::Sequential,
                        PerAddCutoff {
                            center: &0,
                            cutoff: 0.0,
                            max_bond_dim: Some(1),
                        },
                        FitOptions::new(2)
                            .with_max_bond_dim(2)
                            .with_convergence_tol(1.0e-12),
                        &mut session,
                    )
                    .map_err(|error| error.to_string())?;
                    let site_free_norm = site_free_fitted
                        .network
                        .norm_on_session(&mut session)
                        .map_err(|error| error.to_string())?;

                    Ok((
                        pairwise_norm,
                        fit_norm,
                        one_node_fit_norm,
                        site_free_norm,
                        fitted.truncations.len(),
                    ))
                })();
                let _ = done_tx.send(outcome);
            });

            ready_rx
                .recv_timeout(Duration::from_secs(30))
                .expect("session worker ready");
            go_tx.send(()).expect("start session worker");
            let result = match done_rx.recv_timeout(Duration::from_secs(60)) {
                Ok(result) => result,
                Err(_) => panic!(
                    "pairwise_sum_on_session / fit_sum_with_pairwise_seed_on_session did not finish while \
                     the process-global backend was held: a numerical path still entered the \
                     global backend"
                ),
            };
            worker.join().expect("session worker thread");
            result.expect("session route result")
        });

    assert!((pairwise_norm - expected_capped_norm).abs() < 1.0e-10);
    assert!((fit_norm - expected_sum_norm).abs() < 1.0e-10);
    assert!((one_node_fit_norm - expected_one_node_norm).abs() < 1.0e-10);
    assert!((site_free_norm - expected_site_free_norm).abs() < 1.0e-10);
    assert!(discarded_count >= 2);
}

#[test]
#[allow(deprecated)]
fn pairwise_sum_fit_deprecated_alias_matches_fit_sum_with_pairwise_seed() {
    let sites: Vec<_> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    let terms = vec![diagonal_term(&sites, [3.0_f64, 1.0]); 3];
    let per_add = PerAddCutoff {
        center: &0,
        cutoff: 0.0,
        max_bond_dim: Some(1),
    };
    let options = FitOptions::new(1).with_max_bond_dim(2);
    let canonical = TreeTN::fit_sum_with_pairwise_seed(
        &terms,
        PairwiseSumOrder::Balanced,
        per_add,
        options.clone(),
    )
    .unwrap();
    let alias =
        TreeTN::pairwise_sum_fit(&terms, PairwiseSumOrder::Balanced, per_add, options).unwrap();
    assert_eq!(alias.network.link_dims(), canonical.network.link_dims());
    assert!(
        alias
            .network
            .to_dense()
            .unwrap()
            .distance(&canonical.network.to_dense().unwrap())
            .unwrap()
            < 1.0e-12
    );
    assert_eq!(alias.truncations.len(), canonical.truncations.len());
}
