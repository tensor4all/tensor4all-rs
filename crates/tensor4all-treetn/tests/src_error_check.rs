//! The optional SRC error check from the lost norm (#1872).
use std::collections::{HashMap, HashSet};

use num_complex::Complex64;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use tensor4all_core::{
    tensor::RandomScalar, AnyScalar, DynId, DynIndex, IdxTensor, SvdTruncationPolicy,
};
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

pub(crate) fn network<T: RandomScalar>(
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

/// `count` indices with the IDs `first..first + count`.
///
/// `random_treetn` orders the site legs of a node by index identity. With the
/// random IDs of `new_dyn`, one seed gives another network in every run.
pub(crate) fn fixed_indices(first: u64, count: u64, dim: usize) -> Vec<DynIndex> {
    (first..first + count)
        .map(|id| DynIndex::new(DynId(id), dim))
        .collect()
}

/// A random state and a random operator, which does not keep the norm.
fn random_problem<T: RandomScalar>(edges: &[(usize, usize)]) -> (Network, Network) {
    let mut rng = ChaCha8Rng::seed_from_u64(1872);
    let (input, output) = (fixed_indices(0, 5, 3), fixed_indices(5, 5, 3));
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
fn single_site_extreme_norms_match_given_through_computed_check() {
    let (i, o) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
    let identity = Network::from_tensors(
        vec![IdxTensor::from_dense(vec![i.clone(), o], vec![1.0_f64, 0.0, 0.0, 1.0]).unwrap()],
        vec![0],
    )
    .unwrap();

    for &(a, b, expected_norm) in &[
        (1.0e-170_f64, 0.0_f64, 1.0e-170_f64),
        (3.0e-171_f64, 4.0e-171_f64, 5.0e-171_f64),
        (1.0e170_f64, 0.0_f64, 1.0e170_f64),
        (3.0e170_f64, 4.0e170_f64, 5.0e170_f64),
        (f64::MIN_POSITIVE, 0.0_f64, f64::MIN_POSITIVE),
    ] {
        let state = Network::from_tensors(
            vec![IdxTensor::from_dense(vec![i.clone()], vec![a, b]).unwrap()],
            vec![0],
        )
        .unwrap();
        let computed_src = SrcOptions::fixed().with_error_check(SrcErrorCheck::computed(1.0e-6));
        let given_src =
            SrcOptions::fixed().with_error_check(SrcErrorCheck::given(1.0e-6, expected_norm));

        let computed = contract(&state, &identity, &0, options(computed_src.clone(), 1)).unwrap();
        let given = contract(&state, &identity, &0, options(given_src.clone(), 1)).unwrap();
        let computed_dense = computed.to_dense().unwrap();
        let given_dense = given.to_dense().unwrap();
        let computed_norm = computed_dense.norm().unwrap();
        assert!(
            (computed_norm - expected_norm).abs() <= 4.0 * f64::EPSILON * expected_norm,
            "computed_norm {computed_norm:e} != expected {expected_norm:e}"
        );
        assert_eq!(computed_norm, given_dense.norm().unwrap());
        assert_eq!(
            computed_dense.to_vec::<f64>().unwrap(),
            given_dense.to_vec::<f64>().unwrap()
        );

        let mut engine = CpuEngine::serial();
        let mut session = Session::new(&mut engine);
        let session_computed = contract_on_session(
            &state,
            &identity,
            &0,
            options(computed_src, 1),
            &mut session,
        )
        .unwrap();
        let session_given =
            contract_on_session(&state, &identity, &0, options(given_src, 1), &mut session)
                .unwrap();
        let session_computed_dense = session_computed.to_dense().unwrap();
        let session_given_dense = session_given.to_dense().unwrap();
        assert_eq!(session_computed_dense.norm().unwrap(), computed_norm);
        assert_eq!(
            session_computed_dense.to_vec::<f64>().unwrap(),
            session_given_dense.to_vec::<f64>().unwrap()
        );
    }

    // Subnormal and opposing-scale one-site counterexamples on both routes:
    // - state `2^-1074`, operator `2^1000` -> true norm `2^-74`
    // - state `2^-1010`, operator `2^1022` -> true norm `2^12`
    // - state `f64::MAX`, operator `2^-1001` -> true norm `f64::MAX * 2^-1001`
    for &(state_val, op_val, expected_norm) in &[
        (f64::from_bits(1), 2.0_f64.powi(1000), 2.0_f64.powi(-74)),
        (2.0_f64.powi(-1010), 2.0_f64.powi(1022), 2.0_f64.powi(12)),
        (
            f64::MAX,
            2.0_f64.powi(-1001),
            f64::MAX * 2.0_f64.powi(-1001),
        ),
    ] {
        let (s, t) = (DynIndex::new_dyn(1), DynIndex::new_dyn(1));
        let state = Network::from_tensors(
            vec![IdxTensor::from_dense(vec![s.clone()], vec![state_val]).unwrap()],
            vec![0],
        )
        .unwrap();
        let op = Network::from_tensors(
            vec![IdxTensor::from_dense(vec![s, t], vec![op_val]).unwrap()],
            vec![0],
        )
        .unwrap();
        let computed_src = SrcOptions::fixed().with_error_check(SrcErrorCheck::computed(1.0e-6));
        let given_src =
            SrcOptions::fixed().with_error_check(SrcErrorCheck::given(1.0e-6, expected_norm));

        let computed = contract(&state, &op, &0, options(computed_src.clone(), 1)).unwrap();
        let given = contract(&state, &op, &0, options(given_src.clone(), 1)).unwrap();
        assert_eq!(computed.to_dense().unwrap().norm().unwrap(), expected_norm);
        assert_eq!(
            computed.to_dense().unwrap().to_vec::<f64>().unwrap(),
            given.to_dense().unwrap().to_vec::<f64>().unwrap()
        );

        let mut engine = CpuEngine::serial();
        let mut session = Session::new(&mut engine);
        let session_computed =
            contract_on_session(&state, &op, &0, options(computed_src, 1), &mut session).unwrap();
        let session_given =
            contract_on_session(&state, &op, &0, options(given_src, 1), &mut session).unwrap();
        assert_eq!(
            session_computed.to_dense().unwrap().norm().unwrap(),
            expected_norm
        );
        assert_eq!(
            session_computed
                .to_dense()
                .unwrap()
                .to_vec::<f64>()
                .unwrap(),
            session_given.to_dense().unwrap().to_vec::<f64>().unwrap()
        );
    }
}

#[test]
fn single_site_f32_exact_result_passes_with_tight_limit() {
    let (i, o) = (DynIndex::new_dyn(1), DynIndex::new_dyn(1));
    let state = Network::from_tensors(
        vec![IdxTensor::from_dense(vec![i.clone()], vec![1.6_f32]).unwrap()],
        vec![0],
    )
    .unwrap();
    let identity = Network::from_tensors(
        vec![IdxTensor::from_dense(vec![i, o], vec![1.0_f32]).unwrap()],
        vec![0],
    )
    .unwrap();

    // `1.6_f32 * 1.6_f32` rounds in f32 to a ~2.0e-4 apparent relative error;
    // precision-tracked roundoff accepts the exact result even with a 1e-6 limit.
    let computed_src = SrcOptions::fixed().with_error_check(SrcErrorCheck::computed(1.0e-6));
    let given_src =
        SrcOptions::fixed().with_error_check(SrcErrorCheck::given(1.0e-6, f64::from(1.6_f32)));

    let computed = contract(&state, &identity, &0, options(computed_src.clone(), 1)).unwrap();
    let given = contract(&state, &identity, &0, options(given_src.clone(), 1)).unwrap();
    assert_eq!(
        computed.to_dense().unwrap().to_vec::<f32>().unwrap(),
        vec![1.6_f32]
    );
    assert_eq!(
        given.to_dense().unwrap().to_vec::<f32>().unwrap(),
        vec![1.6_f32]
    );

    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let session_computed = contract_on_session(
        &state,
        &identity,
        &0,
        options(computed_src, 1),
        &mut session,
    )
    .unwrap();
    let session_given =
        contract_on_session(&state, &identity, &0, options(given_src, 1), &mut session).unwrap();
    assert_eq!(
        session_computed
            .to_dense()
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        vec![1.6_f32]
    );
    assert_eq!(
        session_given.to_dense().unwrap().to_vec::<f32>().unwrap(),
        vec![1.6_f32]
    );

    // `Given` must not apply the f32 roundoff allowance: a supplied-norm
    // mismatch of 5e-7 (~1.0e-3 apparent relative error, inside 16 * f32::EPSILON
    // squared loss) is still rejected on both routes.
    let given_too_large = SrcOptions::fixed().with_error_check(SrcErrorCheck::given(
        1.0e-6,
        f64::from(1.6_f32) * (1.0 + 5.0e-7),
    ));
    let given_too_small = SrcOptions::fixed().with_error_check(SrcErrorCheck::given(
        1.0e-6,
        f64::from(1.6_f32) * (1.0 - 5.0e-7),
    ));
    let measured = payload(contract(
        &state,
        &identity,
        &0,
        options(given_too_large.clone(), 1),
    ));
    assert!(measured.relative_error > 1.0e-4 && measured.limit == 1.0e-6);
    let session_measured = payload(contract_on_session(
        &state,
        &identity,
        &0,
        options(given_too_large, 1),
        &mut session,
    ));
    assert!(session_measured.relative_error > 1.0e-4 && session_measured.limit == 1.0e-6);
    for err in [
        contract(&state, &identity, &0, options(given_too_small.clone(), 1)).unwrap_err(),
        contract_on_session(
            &state,
            &identity,
            &0,
            options(given_too_small, 1),
            &mut session,
        )
        .unwrap_err(),
    ] {
        assert!(
            matches!(err, TreeTNOperationError::InvalidConfiguration { .. }),
            "{err:?}"
        );
    }

    // Genuine approximation error in f32 with `SrcImageNorm::Computed` is still
    // rejected on both default and session routes (rank-1 approximation of the
    // rank-2 f32 state `4|00> + 3|11>`, losing at least 3 of 5 = 0.6).
    let [s0, s1, t0, t1, bond] = [(); 5].map(|_| DynIndex::new_dyn(2));
    let link = DynIndex::new_dyn(1);
    let two_site_state = Network::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0.clone(), bond.clone()], vec![4.0_f32, 0.0, 0.0, 3.0])
                .unwrap(),
            IdxTensor::from_dense(vec![bond, s1.clone()], vec![1.0_f32, 0.0, 0.0, 1.0]).unwrap(),
        ],
        vec![0, 1],
    )
    .unwrap();
    let two_site_identity = Network::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0, t0, link.clone()], vec![1.0_f32, 0.0, 0.0, 1.0])
                .unwrap(),
            IdxTensor::from_dense(vec![link, s1, t1], vec![1.0_f32, 0.0, 0.0, 1.0]).unwrap(),
        ],
        vec![0, 1],
    )
    .unwrap();
    let exact_src = SrcOptions::fixed()
        .with_seed(0)
        .with_error_check(SrcErrorCheck::computed(1.0e-6));
    contract(
        &two_site_state,
        &two_site_identity,
        &0,
        options(exact_src.clone(), 2),
    )
    .unwrap();
    contract_on_session(
        &two_site_state,
        &two_site_identity,
        &0,
        options(exact_src, 2),
        &mut session,
    )
    .unwrap();

    let strict_src = SrcOptions::fixed()
        .with_seed(0)
        .with_error_check(SrcErrorCheck::computed(1.0e-3));
    for measured in [
        payload(contract(
            &two_site_state,
            &two_site_identity,
            &0,
            options(strict_src.clone(), 1),
        )),
        payload(contract_on_session(
            &two_site_state,
            &two_site_identity,
            &0,
            options(strict_src, 1),
            &mut session,
        )),
    ] {
        assert!(
            measured.relative_error > 0.6 - 1.0e-5,
            "expected >= 0.6, got {}",
            measured.relative_error
        );
        assert!((measured.image_norm - 5.0).abs() < 1.0e-5);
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

/// A random state on `edges` and a random operator on the state nodes `nodes`,
/// connected by `operator_edges`, that keeps each site index.
fn random_application<T: RandomScalar>(
    edges: &[(usize, usize)],
    nodes: &[usize],
    operator_edges: &[(usize, usize)],
) -> (LinearOperator<IdxTensor, usize>, Network) {
    let mut rng = ChaCha8Rng::seed_from_u64(3);
    let sites: Vec<_> = fixed_indices(0, 5, 3)
        .into_iter()
        .map(|i| vec![i])
        .collect();
    let (input, output) = (fixed_indices(5, 5, 3), fixed_indices(10, 5, 3));
    let state = network::<T>(&sites, edges, &mut rng);
    let mut net = SiteIndexNetwork::new();
    let (mut inputs, mut outputs) = (HashMap::new(), HashMap::new());
    for &node in nodes {
        let (input, output) = (input[node].clone(), output[node].clone());
        net.add_node(node, HashSet::from([input.clone(), output.clone()]))
            .unwrap();
        let mapping = |internal_index| IndexMapping {
            true_index: sites[node][0].clone(),
            internal_index,
        };
        inputs.insert(node, mapping(input));
        outputs.insert(node, mapping(output));
    }
    for (a, b) in operator_edges {
        net.add_edge(a, b).unwrap();
    }
    let mpo = random_treetn::<T, _, _>(&mut rng, &net, LinkSpace::uniform(3)).unwrap();
    (LinearOperator::new(mpo, inputs, outputs).unwrap(), state)
}

/// Both apply routes report the typed error, measured against `||A x||`.
fn check_application<T: RandomScalar>(
    edges: &[(usize, usize)],
    nodes: &[usize],
    operator_edges: &[(usize, usize)],
    center: usize,
) {
    let (operator, state) = random_application::<T>(edges, nodes, operator_edges);
    let exact =
        apply_linear_operator_to_indices(&operator, &state, &[], &[], ApplyOptions::naive());
    let exact_norm = exact.unwrap().to_dense().unwrap().norm().unwrap();
    let src = SrcOptions::fixed().with_error_check(SrcErrorCheck::computed(1.0e-6));
    let mut options = ApplyOptions::src()
        .with_max_bond_dim(2)
        .with_src_options(src);
    options.center = Some(center);

    let default_route =
        apply_linear_operator_to_indices(&operator, &state, &[], &[], options.clone());
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let session_route = apply_linear_operator_to_indices_on_session(
        &operator,
        &state,
        &[],
        &[],
        options,
        &mut session,
    );
    for result in [default_route, session_route] {
        let Err(LinearOperatorIndexApplyError::SrcErrorAboveLimit(payload)) = result else {
            panic!("operator nodes {nodes:?}, center {center}: {result:?}");
        };
        assert!(payload.relative_error > payload.limit && payload.limit == 1.0e-6);
        assert!((payload.image_norm - exact_norm).abs() < 1.0e-10 * exact_norm);
    }
}

#[test]
fn applying_to_indices_keeps_the_typed_error() {
    check_application::<f64>(&CHAIN, &[0, 1, 2, 3, 4], &CHAIN, 0);
    check_application::<Complex64>(&CHAIN, &[0, 1, 2, 3, 4], &CHAIN, 0);
}

#[test]
fn computed_norm_covers_the_structured_identities_of_a_partial_operator() {
    // Nodes the operator does not cover hold structured identity tensors: a
    // spectator next to it, or a bridge between two of its nodes.
    for center in 0..5 {
        for (edges, nodes, operator_edges) in [
            (&CHAIN, &[1, 2], &[(1, 2)]),
            (&CHAIN, &[1, 3], &[(1, 3)]),
            (&TREE, &[0, 2], &[(0, 2)]),
        ] {
            check_application::<f64>(edges, nodes, operator_edges, center);
            check_application::<Complex64>(edges, nodes, operator_edges, center);
        }
    }
}

/// Run the computed check through the default and the session route, and
/// compare the dense result with `expected`.
fn assert_computed_check_passes(state: &Network, op: &Network, expected: &[f64]) {
    let src = SrcOptions::fixed().with_error_check(SrcErrorCheck::computed(1.0e-6));
    let default = contract(state, op, &0, options(src.clone(), 1)).unwrap();
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let on_session = contract_on_session(state, op, &0, options(src, 1), &mut session).unwrap();
    for result in [default, on_session] {
        assert_eq!(
            result.to_dense().unwrap().to_vec::<f64>().unwrap(),
            expected
        );
    }
}

#[test]
fn computed_check_keeps_an_image_norm_whose_partial_product_underflows() {
    // `A x` is about 1e-100 and `||A x||^2` about 1e-200, both representable,
    // but the partial product `(x A) A`, about 1e-400, is not.
    let (i, o) = (DynIndex::new_dyn(1), DynIndex::new_dyn(1));
    let state = Network::from_tensors(
        vec![IdxTensor::from_dense(vec![i.clone()], vec![1.0e200_f64]).unwrap()],
        vec![0],
    )
    .unwrap();
    let op = Network::from_tensors(
        vec![IdxTensor::from_dense(vec![i, o], vec![1.0e-300_f64]).unwrap()],
        vec![0],
    )
    .unwrap();
    let src = SrcOptions::fixed().with_error_check(SrcErrorCheck::computed(1.0e-6));
    let default = contract(&state, &op, &0, options(src.clone(), 1)).unwrap();
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let on_session = contract_on_session(&state, &op, &0, options(src, 1), &mut session).unwrap();
    let exact = 1.0e-100_f64;
    for result in [default, on_session] {
        let values = result.to_dense().unwrap().to_vec::<f64>().unwrap();
        assert_eq!(values.len(), 1);
        assert!(
            (values[0] - exact).abs() <= 1.0e-12 * exact,
            "{:e} != {exact:e}",
            values[0]
        );
    }
}

#[test]
fn computed_check_keeps_an_entry_that_rescaling_would_erase() {
    let (i, o) = (DynIndex::new_dyn(2), DynIndex::new_dyn(1));
    let state = Network::from_tensors(
        vec![
            IdxTensor::from_dense(vec![i.clone()], vec![2.0_f64.powi(600), 2.0_f64.powi(-600)])
                .unwrap(),
        ],
        vec![0],
    )
    .unwrap();
    let op = Network::from_tensors(
        vec![IdxTensor::from_dense(vec![i, o], vec![0.0, 2.0_f64.powi(600)]).unwrap()],
        vec![0],
    )
    .unwrap();
    assert_computed_check_passes(&state, &op, &[1.0]);
}

#[test]
fn computed_check_rejects_nonzero_product_whose_image_norm_underflows_to_zero() {
    // One-site scalar product `X = A = 2^-600`: exact `||AX|| = 2^-1200` is
    // nonzero, while both the restored image norm and the direct product
    // round to 0.0 in f64. Must fail instead of succeeding via the 0/0 branch.
    let (i, o) = (DynIndex::new_dyn(1), DynIndex::new_dyn(1));
    let tiny = 2.0_f64.powi(-600);
    let state = Network::from_tensors(
        vec![IdxTensor::from_dense(vec![i.clone()], vec![tiny]).unwrap()],
        vec![0],
    )
    .unwrap();
    let op = Network::from_tensors(
        vec![IdxTensor::from_dense(vec![i, o], vec![tiny]).unwrap()],
        vec![0],
    )
    .unwrap();
    let src = SrcOptions::fixed().with_error_check(SrcErrorCheck::computed(1.0e-6));
    let default_err = contract(&state, &op, &0, options(src.clone(), 1)).unwrap_err();
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let session_err =
        contract_on_session(&state, &op, &0, options(src, 1), &mut session).unwrap_err();
    for err in [default_err, session_err] {
        assert!(
            matches!(err, TreeTNOperationError::Operation { .. }),
            "expected Operation error on scale underflow, got {err:?}"
        );
        assert!(
            err.to_string().contains("underflow"),
            "expected underflow message, got: {err}"
        );
    }
}

/// The identity applied to a sum of `RANK` orthogonal product states whose
/// weights fall to 1e-8, on a star with three leaves. Nothing is truncated. The
/// norm of the result is that of a center with 65536 entries, most of them
/// small, and the check failed when the norm lost them (#1973).
#[test]
fn an_untruncated_result_with_a_large_center_passes_a_tight_limit() {
    const RANK: usize = 32;
    let sites = |first: u64| {
        let mut sites = fixed_indices(first, 1, 2);
        sites.extend(fixed_indices(first + 1, 3, RANK));
        sites
    };
    let (input, output) = (sites(0), sites(4));
    let (bonds, links) = (fixed_indices(8, 3, RANK), fixed_indices(11, 3, 1));
    let dense = |indices: Vec<DynIndex>, data| IdxTensor::from_dense(indices, data).unwrap();
    let unit = |n: usize| -> Vec<f64> { (0..n * n).map(|x| f64::from(x % (n + 1) == 0)).collect() };

    let mut center = vec![0.0; 2 * RANK.pow(3)];
    for term in 0..RANK {
        center[2 * term * (1 + RANK + RANK * RANK)] =
            10.0_f64.powf(-8.0 * term as f64 / RANK as f64);
    }
    let mut state = vec![dense([&input[..1], &bonds[..]].concat(), center)];
    let center_sites = [input[0].clone(), output[0].clone()];
    let mut identity = vec![dense([&center_sites[..], &links[..]].concat(), unit(2))];
    for leaf in 0..3 {
        let (i, o) = (input[leaf + 1].clone(), output[leaf + 1].clone());
        state.push(dense(vec![i.clone(), bonds[leaf].clone()], unit(RANK)));
        identity.push(dense(vec![i, o, links[leaf].clone()], unit(RANK)));
    }
    let state = Network::from_tensors(state, (0..4).collect()).unwrap();
    let identity = Network::from_tensors(identity, (0..4).collect()).unwrap();

    let src = SrcOptions::fixed().with_error_check(SrcErrorCheck::computed(1.0e-7));
    contract(&state, &identity, &0, options(src, RANK)).unwrap();
}
