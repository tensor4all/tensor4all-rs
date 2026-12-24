//! `linear_operator_image_norm_squared_on_session` against `<A x | A x>` of
//! the exact image.

use super::*;
use crate::random::{random_treetn, LinkSpace};
use crate::treetn::contraction::product_norm::{bytes, step, ENTRY_BYTES};
use crate::{apply_linear_operator, ApplyOptions, IndexMapping, SiteIndexNetwork};
use num_complex::Complex64;
use rand::SeedableRng;
use std::collections::{HashMap, HashSet};
use tensor4all_core::tensor::RandomScalar;
use tensor4all_core::IndexLike;
use tensor4all_tensorbackend::CpuEngine;

fn network(sites: &[DynIndex], edges: &[(usize, usize)]) -> SiteIndexNetwork<String, DynIndex> {
    let mut net = SiteIndexNetwork::new();
    for (position, site) in sites.iter().enumerate() {
        net.add_node(format!("site{position}"), HashSet::from([site.clone()]))
            .unwrap();
    }
    for &(a, b) in edges {
        net.add_edge(&format!("site{a}"), &format!("site{b}"))
            .unwrap();
    }
    net
}

fn chain(count: usize) -> Vec<(usize, usize)> {
    (1..count)
        .map(|position| (position - 1, position))
        .collect()
}

/// A random operator on the nodes `nodes` (connected by `edges`, given in
/// positions of the state), keeping each site index as input and output.
fn random_operator<T: RandomScalar>(
    sites: &[DynIndex],
    nodes: &[usize],
    edges: &[(usize, usize)],
    rng: &mut rand_chacha::ChaCha8Rng,
) -> LinearOperator<IdxTensor, String> {
    let internal: Vec<(DynIndex, DynIndex)> = nodes
        .iter()
        .map(|_| (DynIndex::new_dyn(2), DynIndex::new_dyn(2)))
        .collect();
    let mut net = SiteIndexNetwork::new();
    for (&node, (input, output)) in nodes.iter().zip(&internal) {
        net.add_node(
            format!("site{node}"),
            HashSet::from([input.clone(), output.clone()]),
        )
        .unwrap();
    }
    for &(a, b) in edges {
        net.add_edge(&format!("site{a}"), &format!("site{b}"))
            .unwrap();
    }
    let mpo = random_treetn::<T, _, _>(rng, &net, LinkSpace::uniform(3)).unwrap();
    let mut inputs = HashMap::new();
    let mut outputs = HashMap::new();
    for (&node, (input, output)) in nodes.iter().zip(internal) {
        let name = format!("site{node}");
        let mapping = |internal_index| IndexMapping {
            true_index: sites[node].clone(),
            internal_index,
        };
        inputs.insert(name.clone(), mapping(input));
        outputs.insert(name, mapping(output));
    }
    LinearOperator::new(mpo, inputs, outputs).unwrap()
}

/// The estimate the function compares with its limit.
fn estimated_peak(
    operator: &LinearOperator<IdxTensor, String>,
    state: &TreeTN<IdxTensor, String>,
    session: &mut Session<'_>,
) -> usize {
    usize::try_from(estimated_peak_u128(operator, state, session)).unwrap()
}

fn estimated_peak_u128(
    operator: &LinearOperator<IdxTensor, String>,
    state: &TreeTN<IdxTensor, String>,
    session: &mut Session<'_>,
) -> u128 {
    let rebound = bind_linear_operator_indices(operator, &[], &[]).unwrap();
    let prepared = prepare_session_application(
        &rebound,
        state,
        ContractionMethod::Fit,
        None,
        OPERATION,
        session,
    )
    .unwrap();
    let layers = Layers::new(prepared.full_operator.mpo(), &prepared.transformed_state).unwrap();
    let order = layers.order(&prepared.transformed_state).unwrap();
    layers.estimated_peak(&order).unwrap()
}

/// Compare with `<A x | A x>` of the exact image, and check that a limit just
/// below the estimate refuses while the estimate itself is accepted.
fn check<T: RandomScalar>(
    state_edges: &[(usize, usize)],
    operator_nodes: &[usize],
    operator_edges: &[(usize, usize)],
) {
    let count = state_edges.len() + 1;
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(1797);
    let sites: Vec<DynIndex> = (0..count).map(|_| DynIndex::new_dyn(2)).collect();
    let state = random_treetn::<T, _, _>(
        &mut rng,
        &network(&sites, state_edges),
        LinkSpace::uniform(3),
    )
    .unwrap();
    let operator = random_operator::<T>(&sites, operator_nodes, operator_edges, &mut rng);

    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let measured = linear_operator_image_norm_squared_on_session(
        &operator,
        &state,
        &[],
        &[],
        usize::MAX,
        &mut session,
    )
    .unwrap()
    .unwrap();

    let exact = apply_linear_operator(&operator, &state, ApplyOptions::naive()).unwrap();
    let reference = exact.inner(&exact).unwrap().real();
    assert!(
        (measured - reference).abs() <= 1e-12 * reference,
        "measured {measured} differs from <Ax|Ax> = {reference}"
    );
    // Not the trivial ||x||^2: the random operator is far from an isometry.
    let input = state.inner(&state).unwrap().real();
    assert!((measured - input).abs() > 1e-3 * input);

    let peak = estimated_peak(&operator, &state, &mut session);
    let at_limit = linear_operator_image_norm_squared_on_session(
        &operator,
        &state,
        &[],
        &[],
        peak,
        &mut session,
    )
    .unwrap();
    assert_eq!(
        at_limit,
        Some(measured),
        "bitwise reproducible at the limit"
    );
    let below = linear_operator_image_norm_squared_on_session(
        &operator,
        &state,
        &[],
        &[],
        peak - 1,
        &mut session,
    )
    .unwrap();
    assert_eq!(below, None);
}

#[test]
fn image_norm_matches_the_exact_image_on_a_chain() {
    let edges = chain(5);
    check::<f64>(&edges, &[0, 1, 2, 3, 4], &edges);
    check::<Complex64>(&edges, &[0, 1, 2, 3, 4], &edges);
}

#[test]
fn image_norm_matches_the_exact_image_of_a_partial_operator() {
    // Sites 0 and 4 are extended by the identity.
    let edges = chain(5);
    check::<f64>(&edges, &[1, 2, 3], &[(1, 2), (2, 3)]);
    check::<Complex64>(&edges, &[1, 2, 3], &[(1, 2), (2, 3)]);
}

#[test]
fn image_norm_matches_the_exact_image_on_a_tree() {
    // A star with three leaves, and a branch below one of them: node 1 has
    // two children, so an environment absorbs more than one child.
    let edges = [(0, 1), (1, 2), (1, 3), (0, 4)];
    check::<Complex64>(&edges, &[0, 1, 2, 3, 4], &edges);
    check::<Complex64>(&edges, &[1, 2, 3], &[(1, 2), (1, 3)]);
}

#[test]
fn the_peak_estimate_grows_like_the_environment() {
    // On a chain with uniform bonds the peak is a fixed multiple of one
    // environment chi_x^2 chi_A^2, so doubling chi_x quadruples it.
    let peak_for = |bond: usize| {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(7);
        let sites: Vec<DynIndex> = (0..6).map(|_| DynIndex::new_dyn(2)).collect();
        let edges = chain(6);
        let state = random_treetn::<Complex64, _, _>(
            &mut rng,
            &network(&sites, &edges),
            LinkSpace::uniform(bond),
        )
        .unwrap();
        let operator = random_operator::<Complex64>(&sites, &[0, 1, 2, 3, 4, 5], &edges, &mut rng);
        let mut engine = CpuEngine::serial();
        let mut session = Session::new(&mut engine);
        estimated_peak(&operator, &state, &mut session)
    };
    let (small, large) = (peak_for(8), peak_for(16));
    let environment = 16 * 16 * 3 * 3 * ENTRY_BYTES as usize;
    assert!(large >= 4 * environment, "{large} < 4 environments");
    assert!(large <= 12 * environment, "{large} > 12 environments");
    let ratio = large as f64 / small as f64;
    assert!((3.5..=4.5).contains(&ratio), "ratio {ratio}");
}

/// A one-node tensor over `indices` filled with ones.
fn ones(indices: Vec<DynIndex>) -> IdxTensor {
    let len = indices.iter().map(|index| index.dim()).product();
    IdxTensor::from_dense(indices, vec![1.0_f64; len]).unwrap()
}

#[test]
fn the_peak_counts_the_siblings_of_an_absorbed_child() {
    // Root 0 with leaves 1 and 2 over bonds of dimension d; the operator
    // layers are scalars, so only the ket layer has size. While the root
    // absorbs leaf 1, leaf 2's environment (d entries) is still live:
    //   live d + 2 * root d^2 + 2 * env d + result d = 2 d^2 + 4 d
    // entries. Without the sibling the peak would be 2 d^2 + 3 d.
    let d = 4_u128;
    let (b1, b2) = (DynIndex::new_dyn(4), DynIndex::new_dyn(4));
    let state = TreeTN::<IdxTensor, usize>::from_tensors(
        vec![
            ones(vec![b1.clone(), b2.clone()]),
            ones(vec![b1]),
            ones(vec![b2]),
        ],
        vec![0, 1, 2],
    )
    .unwrap();
    let scalar = || ones(vec![]);
    let mut layers = Layers {
        ket: HashMap::new(),
        operator: HashMap::new(),
        operator_bra: HashMap::new(),
        ket_bra: HashMap::new(),
    };
    for name in state.node_names() {
        let node = state.node_index(&name).unwrap();
        layers.ket.insert(name, state.tensor(node).unwrap().clone());
        layers.operator.insert(name, scalar());
        layers.operator_bra.insert(name, scalar());
        layers.ket_bra.insert(name, scalar());
    }
    let order = layers.order(&state).unwrap();
    assert_eq!(order.post_order, vec![1, 2, 0]);
    assert_eq!(
        layers.estimated_peak(&order).unwrap(),
        (2 * d * d + 4 * d) * ENTRY_BYTES
    );
}

#[test]
fn an_estimate_beyond_u128_saturates_and_is_refused() {
    let huge = DynIndex::new_dyn(1 << 62);
    // 16 * 2^62 bytes does not fit in a 64-bit usize but fits in u128.
    assert_eq!(bytes(std::slice::from_ref(&huge)), Some(1_u128 << 66));
    assert!(bytes(std::slice::from_ref(&huge)).unwrap() > usize::MAX as u128);
    // 16 * 2^124 = 2^128 does not fit in u128.
    assert_eq!(bytes(&[huge, DynIndex::new_dyn(1 << 62)]), None);
    let mut peak = 0;
    assert_eq!(
        step::<DynIndex>(u128::MAX, &[], 1, &[], 1, &mut peak),
        None,
        "an overflowing step is reported, not wrapped"
    );
    assert_eq!(peak, 0);
}

#[test]
fn a_state_that_is_not_a_connected_tree_is_refused() {
    // Two nodes with no shared bond: a traversal from node 0 would drop
    // node 1 and return only its component's norm.
    let (s0, s1) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
    // `from_tensors` refuses such a network, but `new` and `add_tensor`
    // build it.
    let mut state = TreeTN::<IdxTensor, usize>::new();
    state.add_tensor(0, ones(vec![s0.clone()])).unwrap();
    state.add_tensor(1, ones(vec![s1.clone()])).unwrap();
    let mut inputs = HashMap::new();
    let mut outputs = HashMap::new();
    let mut tensors = Vec::new();
    for (node, site) in [(0_usize, &s0), (1, &s1)] {
        let (input, output) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
        tensors.push(
            IdxTensor::from_dense(
                vec![input.clone(), output.clone()],
                vec![1.0_f64, 0.0, 0.0, 2.0],
            )
            .unwrap(),
        );
        let mapping = |internal_index| IndexMapping {
            true_index: site.clone(),
            internal_index,
        };
        inputs.insert(node, mapping(input));
        outputs.insert(node, mapping(output));
    }
    let mut mpo = TreeTN::<IdxTensor, usize>::new();
    for (node, tensor) in tensors.into_iter().enumerate() {
        mpo.add_tensor(node, tensor).unwrap();
    }
    let operator = LinearOperator::new(mpo, inputs, outputs).unwrap();
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let error = linear_operator_image_norm_squared_on_session(
        &operator,
        &state,
        &[],
        &[],
        usize::MAX,
        &mut session,
    )
    .unwrap_err();
    assert!(
        matches!(
            &error,
            LinearOperatorIndexApplyError::ApplyFailed { message }
                if message.contains("the state is not a tree")
        ),
        "{error:?}"
    );
}

#[test]
fn explicit_bindings_rebind_the_operator_onto_the_state() {
    // The operator's true indices are not the state's: `input_pairs` and
    // `output_pairs` bind them, as for the apply path. A = diag(1, 2) and
    // x = (3, 4) on one site, so ||A x||^2 = 9 + 64.
    let site = DynIndex::new_dyn(2);
    let state = TreeTN::<IdxTensor, usize>::from_tensors(
        vec![IdxTensor::from_dense(vec![site.clone()], vec![3.0_f64, 4.0]).unwrap()],
        vec![0],
    )
    .unwrap();
    let (op_input, op_output) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
    let (input, output) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
    let mpo = TreeTN::<IdxTensor, usize>::from_tensors(
        vec![IdxTensor::from_dense(
            vec![input.clone(), output.clone()],
            vec![1.0_f64, 0.0, 0.0, 2.0],
        )
        .unwrap()],
        vec![0],
    )
    .unwrap();
    let operator = LinearOperator::new(
        mpo,
        HashMap::from([(
            0,
            IndexMapping {
                true_index: op_input.clone(),
                internal_index: input,
            },
        )]),
        HashMap::from([(
            0,
            IndexMapping {
                true_index: op_output.clone(),
                internal_index: output,
            },
        )]),
    )
    .unwrap();
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let norm_sq = linear_operator_image_norm_squared_on_session(
        &operator,
        &state,
        &[(op_input.clone(), site.clone())],
        &[(op_output, site.clone())],
        usize::MAX,
        &mut session,
    )
    .unwrap()
    .unwrap();
    assert!((norm_sq - 73.0).abs() < 1e-12, "{norm_sq}");

    // A pair whose source is not one of the operator's true indices is a
    // binding error.
    let error = linear_operator_image_norm_squared_on_session(
        &operator,
        &state,
        &[(DynIndex::new_dyn(2), site)],
        &[],
        usize::MAX,
        &mut session,
    )
    .unwrap_err();
    assert!(
        matches!(error, LinearOperatorIndexApplyError::BindIndices(_)),
        "{error:?}"
    );
}

#[test]
fn a_spectator_site_on_an_operator_node_is_traced_with_the_state() {
    // Node site0 carries a second site index that the operator does not act
    // on, as the patched Fourier transform's leaves do: it must pair the ket
    // with the bra directly.
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(18);
    let sites: Vec<DynIndex> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let spectator = DynIndex::new_dyn(3);
    let mut net = network(&sites, &chain(3));
    net.add_site_index(&"site0".to_string(), spectator).unwrap();
    let state = random_treetn::<Complex64, _, _>(&mut rng, &net, LinkSpace::uniform(3)).unwrap();
    let operator = random_operator::<Complex64>(&sites, &[0, 1, 2], &chain(3), &mut rng);

    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let measured = linear_operator_image_norm_squared_on_session(
        &operator,
        &state,
        &[],
        &[],
        usize::MAX,
        &mut session,
    )
    .unwrap()
    .unwrap();
    let exact = apply_linear_operator(&operator, &state, ApplyOptions::naive()).unwrap();
    let reference = exact.inner(&exact).unwrap().real();
    assert!(
        (measured - reference).abs() <= 1e-12 * reference,
        "measured {measured} differs from <Ax|Ax> = {reference}"
    );
}

#[test]
fn a_non_finite_contraction_is_an_error_not_zero() {
    // `f64::max` maps NaN and -inf to 0.0, so the finiteness check must come
    // before the clamp at zero: NaN and inf in a real or complex state fail.
    let site = DynIndex::new_dyn(2);
    let (input, output) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
    let mpo = TreeTN::<IdxTensor, usize>::from_tensors(
        vec![IdxTensor::from_dense(
            vec![input.clone(), output.clone()],
            vec![1.0_f64, 0.0, 0.0, 2.0],
        )
        .unwrap()],
        vec![0],
    )
    .unwrap();
    let mapping = |internal_index| {
        HashMap::from([(
            0,
            IndexMapping {
                true_index: site.clone(),
                internal_index,
            },
        )])
    };
    let operator = LinearOperator::new(mpo, mapping(input), mapping(output)).unwrap();
    let states = [
        IdxTensor::from_dense(vec![site.clone()], vec![f64::NAN, 1.0]).unwrap(),
        IdxTensor::from_dense(vec![site.clone()], vec![f64::INFINITY, 1.0]).unwrap(),
        IdxTensor::from_dense(
            vec![site.clone()],
            vec![Complex64::new(1.0, f64::NAN), Complex64::new(0.0, 1.0)],
        )
        .unwrap(),
    ];
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    for tensor in states {
        let state = TreeTN::<IdxTensor, usize>::from_tensors(vec![tensor], vec![0]).unwrap();
        let result = linear_operator_image_norm_squared_on_session(
            &operator,
            &state,
            &[],
            &[],
            usize::MAX,
            &mut session,
        );
        assert!(
            matches!(
                &result,
                Err(LinearOperatorIndexApplyError::ApplyFailed { message })
                    if message.contains("not finite")
            ),
            "{result:?}"
        );
    }
}
