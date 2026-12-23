//! The optional SRC error check from the lost norm (#1872).
use std::collections::{HashMap, HashSet};

use num_complex::Complex64;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use tensor4all_core::{tensor::RandomScalar, AnyScalar, DynIndex, IdxTensor, SvdTruncationPolicy};
use tensor4all_tensorbackend::{explicit::Session, CpuEngine};
use tensor4all_treetn::{
    apply_linear_operator_to_indices, apply_linear_operator_to_indices_on_session,
    contraction::{contract, contract_on_session, ContractionOptions},
    random_treetn, ApplyOptions, IndexMapping, LinearOperator, LinearOperatorIndexApplyError,
    LinkSpace, SiteIndexNetwork, SrcErrorAboveLimit, SrcErrorCheck, SrcImageNorm, SrcOptions,
    TreeTNOperationError,
};

use crate::src_stopping::{branched_tree, long_chain, spiked_identity_problem, Network, RTOL};

const CHAIN: [(usize, usize); 4] = [(0, 1), (1, 2), (2, 3), (3, 4)];
/// Node 1 has degree three.
const TREE: [(usize, usize); 4] = [(0, 1), (1, 2), (1, 3), (3, 4)];

fn network<T: RandomScalar>(
    sites: &[Vec<DynIndex>],
    edges: &[(usize, usize)],
    rng: &mut ChaCha8Rng,
) -> Network {
    let mut net = SiteIndexNetwork::new();
    for (node, sites) in sites.iter().enumerate() {
        net.add_node(node, sites.iter().cloned().collect::<HashSet<_>>())
            .unwrap();
    }
    for (a, b) in edges {
        net.add_edge(a, b).unwrap();
    }
    random_treetn::<T, _, _>(rng, &net, LinkSpace::uniform(3)).unwrap()
}

/// A random state and a random operator, which does not keep the norm.
fn random_problem<T: RandomScalar>(edges: &[(usize, usize)]) -> (Network, Network) {
    let mut rng = ChaCha8Rng::seed_from_u64(1872);
    let fresh = || -> Vec<DynIndex> { (0..5).map(|_| DynIndex::new_dyn(3)).collect() };
    let (input, output) = (fresh(), fresh());
    let state: Vec<_> = input.iter().map(|i| vec![i.clone()]).collect();
    let operator: Vec<_> = input
        .into_iter()
        .zip(output)
        .map(|(i, o)| vec![i, o])
        .collect();
    (
        network::<T>(&state, edges, &mut rng),
        network::<T>(&operator, edges, &mut rng),
    )
}

fn options(src: SrcOptions, cap: usize) -> ContractionOptions {
    ContractionOptions::src()
        .with_max_bond_dim(cap)
        .with_src_options(src)
}

fn payload(result: Result<Network, TreeTNOperationError>) -> SrcErrorAboveLimit {
    match result {
        Err(TreeTNOperationError::SrcErrorAboveLimit { payload, .. }) => payload,
        other => panic!("expected SrcErrorAboveLimit, got {other:?}"),
    }
}

/// The measured error agrees with the error against the dense product, for both
/// sources of the image norm, and the check never changes an accepted result.
fn check_against_dense<T: RandomScalar>(edges: &[(usize, usize)], center: usize) {
    let (state, operator) = random_problem::<T>(edges);
    let dense = state.contract_naive(&operator).unwrap();
    let image_norm = dense.norm().unwrap();
    // The random operator is far from an isometry.
    let ratio = image_norm / state.clone().norm().unwrap();
    assert!((ratio - 1.0).abs() > 0.1, "ratio {ratio}");

    for src in [SrcOptions::fixed(), SrcOptions::adaptive(0.1, 4)] {
        let src = src.with_seed(5);
        let plain = contract(&state, &operator, &center, options(src.clone(), 4)).unwrap();
        let plain_dense = plain.to_dense().unwrap();
        let error = dense.distance(&plain_dense).unwrap();
        assert!(error > 1.0e-3 && error < 1.0, "relative error {error}");

        // The formula documented for an accepted result.
        let result_norm = plain.clone().norm().unwrap();
        let lost = (image_norm * image_norm - result_norm * result_norm)
            .max(0.0)
            .sqrt();
        assert!((lost / image_norm - error).abs() < 1.0e-9);

        for image in [
            SrcImageNorm::Given(image_norm),
            SrcImageNorm::Computed {
                memory_limit: SrcImageNorm::DEFAULT_MEMORY_LIMIT,
            },
        ] {
            let run = |limit: f64| {
                let check = SrcErrorCheck {
                    max_relative_error: limit,
                    image_norm: image,
                };
                let src = src.clone().with_error_check(check);
                contract(&state, &operator, &center, options(src, 4))
            };
            let measured = payload(run(0.99 * error));
            assert!(
                (measured.relative_error - error).abs() < 1.0e-9,
                "{image:?}: measured {} but dense {error}",
                measured.relative_error
            );
            assert_eq!(measured.limit, 0.99 * error);
            assert!((measured.image_norm - image_norm).abs() < 1.0e-10 * image_norm);
            assert!((measured.result_norm - result_norm).abs() < 1.0e-10 * image_norm);

            let accepted = run(1.01 * error).unwrap().to_dense().unwrap();
            assert_eq!(accepted.distance(&plain_dense).unwrap(), 0.0);
        }
    }
}

#[test]
fn measured_error_matches_the_dense_error_on_a_chain() {
    // An endpoint center takes the chain route, an interior one the tree route.
    for center in [0, 2, 4] {
        check_against_dense::<f64>(&CHAIN, center);
        check_against_dense::<Complex64>(&CHAIN, center);
    }
}

#[test]
fn measured_error_matches_the_dense_error_on_a_tree() {
    for center in [1, 4] {
        check_against_dense::<f64>(&TREE, center);
        check_against_dense::<Complex64>(&TREE, center);
    }
}

#[test]
fn error_of_the_final_svd_is_not_part_of_the_check() {
    // The sketch of width cap + 10 is exact (exact ranks are at most 9), so the
    // whole error comes from the final truncation to rank 2.
    for (edges, center) in [(&CHAIN, 0), (&TREE, 1)] {
        let (state, operator) = random_problem::<f64>(edges);
        let dense = state.contract_naive(&operator).unwrap();
        let src = SrcOptions::fixed()
            .with_final_svd(true)
            .with_error_check(SrcErrorCheck::computed(1.0e-6));
        let result = contract(
            &state,
            &operator,
            &center,
            options(src, 2).with_svd_policy(SvdTruncationPolicy::new(1.0e-14)),
        )
        .unwrap();
        let error = dense.distance(&result.to_dense().unwrap()).unwrap();
        assert!(error > 1.0e-3, "relative error {error}");
    }
}

#[test]
fn session_route_reports_the_same_error() {
    for (edges, center) in [(&CHAIN, 0), (&TREE, 1)] {
        let (state, operator) = random_problem::<Complex64>(edges);
        let src = SrcOptions::fixed().with_error_check(SrcErrorCheck::computed(1.0e-6));
        let expected = payload(contract(
            &state,
            &operator,
            &center,
            options(src.clone(), 4),
        ));
        let mut engine = CpuEngine::serial();
        let mut session = Session::new(&mut engine);
        let actual = payload(contract_on_session(
            &state,
            &operator,
            &center,
            options(src, 4),
            &mut session,
        ));
        assert!((actual.relative_error - expected.relative_error).abs() < 1.0e-9);
    }
}

/// Relative distance of two long networks, without a dense tensor.
fn relative_distance(actual: &Network, exact: &Network) -> f64 {
    let difference = actual
        .axpby(AnyScalar::new_real(1.0), exact, AnyScalar::new_real(-1.0))
        .unwrap();
    difference.clone().norm().unwrap() / exact.clone().norm().unwrap()
}

/// `failing` loses a spike without a warning; the check reports it. `passing`
/// is a seed that stays near the tolerance.
fn check_stopping_failure(edges: &[(usize, usize)], failing: u64, passing: u64) {
    let [state, identity, exact] = spiked_identity_problem(edges);
    // The identity keeps the norm.
    let norm = state.clone().norm().unwrap();
    let limit = 10.0 * RTOL;
    let src = |seed| SrcOptions::adaptive(RTOL, 64).with_seed(seed);

    let silent = contract(&state, &identity, &0, options(src(failing), 64)).unwrap();
    let error = relative_distance(&silent, &exact);
    assert!(error > limit, "seed {failing} no longer fails: {error:e}");

    for check in [
        SrcErrorCheck::given(limit, norm),
        SrcErrorCheck::computed(limit),
    ] {
        let run = |seed| {
            let src = src(seed).with_error_check(check);
            contract(&state, &identity, &0, options(src, 64))
        };
        let measured = payload(run(failing));
        assert!(
            (measured.relative_error - error).abs() < 1.0e-6,
            "measured {} but exact {error}",
            measured.relative_error
        );
        run(passing).unwrap();
    }
}

#[test]
fn lost_spike_on_a_long_chain_is_an_error() {
    check_stopping_failure(&long_chain(), 5, 0);
}

#[test]
fn lost_spike_on_a_branched_tree_is_an_error() {
    check_stopping_failure(&branched_tree(), 17, 0);
}

#[test]
fn single_site_product_passes_and_a_wrong_given_norm_is_rejected() {
    let (i, o) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
    let single = |indices, data| {
        Network::from_tensors(vec![IdxTensor::from_dense(indices, data).unwrap()], vec![0]).unwrap()
    };
    let state = single(vec![i.clone()], vec![3.0, 4.0]);
    let swap = single(vec![i, o], vec![0.0, 1.0, 1.0, 0.0]);
    let run = |check| {
        let src = SrcOptions::fixed().with_error_check(check);
        contract(&state, &swap, &0, options(src, 1))
    };
    run(SrcErrorCheck::given(1.0e-6, 5.0)).unwrap();
    run(SrcErrorCheck::computed(1.0e-6)).unwrap();
    // Too large: an error that is not there, sqrt(1 - 1/4).
    let measured = payload(run(SrcErrorCheck::given(1.0e-6, 10.0)));
    assert!((measured.relative_error - 0.75_f64.sqrt()).abs() < 1.0e-12);
    // Smaller than the norm of the result, which a projection cannot exceed.
    for norm in [4.0, 0.0] {
        let error = run(SrcErrorCheck::given(1.0e-6, norm)).unwrap_err();
        assert!(
            matches!(error, TreeTNOperationError::InvalidConfiguration { .. }),
            "{error:?}"
        );
    }
}

#[test]
fn a_computed_norm_above_its_memory_limit_is_refused() {
    let (state, operator) = random_problem::<f64>(&CHAIN);
    let check = SrcErrorCheck {
        max_relative_error: 0.5,
        image_norm: SrcImageNorm::Computed { memory_limit: 1000 },
    };
    let src = SrcOptions::fixed().with_error_check(check);
    let error = contract(&state, &operator, &0, options(src, 4)).unwrap_err();
    assert!(
        matches!(&error, TreeTNOperationError::InvalidConfiguration { .. })
            && error.to_string().contains("memory limit of 1000"),
        "{error:?}"
    );
}

#[test]
fn applying_to_indices_keeps_the_typed_error() {
    let mut rng = ChaCha8Rng::seed_from_u64(3);
    let fresh = || -> Vec<DynIndex> { (0..5).map(|_| DynIndex::new_dyn(3)).collect() };
    let (sites, input, output) = (fresh(), fresh(), fresh());
    let state: Vec<_> = sites.iter().map(|site| vec![site.clone()]).collect();
    let state = network::<f64>(&state, &CHAIN, &mut rng);
    let mpo: Vec<_> = (0..5)
        .map(|k| vec![input[k].clone(), output[k].clone()])
        .collect();
    let mpo = network::<f64>(&mpo, &CHAIN, &mut rng);
    let mapping = |internal: &[DynIndex]| -> HashMap<_, _> {
        (0..5)
            .map(|k| {
                let mapping = IndexMapping {
                    true_index: sites[k].clone(),
                    internal_index: internal[k].clone(),
                };
                (k, mapping)
            })
            .collect()
    };
    let operator = LinearOperator::new(mpo, mapping(&input), mapping(&output)).unwrap();
    let src = SrcOptions::fixed().with_error_check(SrcErrorCheck::computed(1.0e-6));
    let options = ApplyOptions::src()
        .with_max_bond_dim(2)
        .with_src_options(src);

    let error =
        apply_linear_operator_to_indices(&operator, &state, &[], &[], options.clone()).unwrap_err();
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let on_session = apply_linear_operator_to_indices_on_session(
        &operator,
        &state,
        &[],
        &[],
        options,
        &mut session,
    )
    .unwrap_err();
    for error in [error, on_session] {
        assert!(
            matches!(&error, LinearOperatorIndexApplyError::SrcErrorAboveLimit(payload)
                if payload.relative_error > payload.limit && payload.limit == 1.0e-6),
            "{error:?}"
        );
    }
}
