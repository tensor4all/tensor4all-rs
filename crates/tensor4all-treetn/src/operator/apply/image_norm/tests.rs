//! `linear_operator_image_norm_squared_on_session` against `<A x | A x>` of
//! the exact image.

use super::*;
use crate::random::{random_treetn, LinkSpace};
use crate::{apply_linear_operator, ApplyOptions, IndexMapping, SiteIndexNetwork};
use num_complex::Complex64;
use rand::SeedableRng;
use std::collections::HashSet;
use tensor4all_core::tensor::RandomScalar;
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
    let layers = Layers::new(
        &prepared.full_operator,
        &prepared.transformed_state,
        &prepared.identity_nodes,
    )
    .unwrap();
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
    let environment = 16 * 16 * 3 * 3 * ENTRY_BYTES;
    assert!(large >= 4 * environment, "{large} < 4 environments");
    assert!(large <= 12 * environment, "{large} > 12 environments");
    let ratio = large as f64 / small as f64;
    assert!((3.5..=4.5).contains(&ratio), "ratio {ratio}");
}
