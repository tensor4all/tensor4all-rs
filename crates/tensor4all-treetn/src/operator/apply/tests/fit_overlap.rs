//! `apply_linear_operator_to_indices_with_overlap_on_session`: the returned
//! overlap equals `<y | A x>` computed against the exact image.

use super::*;
use num_complex::Complex64;
use tensor4all_core::tensor::RandomScalar;
use tensor4all_tensorbackend::{explicit::Session, CpuEngine};

fn chain_network(sites: &[Vec<DynIndex>]) -> SiteIndexNetwork<String, DynIndex> {
    let mut net = SiteIndexNetwork::new();
    for (position, node_sites) in sites.iter().enumerate() {
        net.add_node(
            format!("site{position}"),
            node_sites.iter().cloned().collect::<HashSet<_>>(),
        )
        .unwrap();
    }
    for position in 1..sites.len() {
        net.add_edge(&format!("site{}", position - 1), &format!("site{position}"))
            .unwrap();
    }
    net
}

/// A random chain operator acting on `sites[first..first + count]` and keeping
/// each acted-on site index as both its input and output.
fn random_chain_operator<T: RandomScalar>(
    sites: &[DynIndex],
    first: usize,
    count: usize,
    rng: &mut rand_chacha::ChaCha8Rng,
) -> LinearOperator<IdxTensor, String> {
    let internal: Vec<(DynIndex, DynIndex)> =
        (0..count).map(|_| (make_index(2), make_index(2))).collect();
    let mut net = SiteIndexNetwork::new();
    for (offset, (input, output)) in internal.iter().enumerate() {
        net.add_node(
            format!("site{}", first + offset),
            HashSet::from([input.clone(), output.clone()]),
        )
        .unwrap();
    }
    for offset in 1..count {
        net.add_edge(
            &format!("site{}", first + offset - 1),
            &format!("site{}", first + offset),
        )
        .unwrap();
    }
    let mpo = random_treetn::<T, _, _>(rng, &net, LinkSpace::uniform(3)).unwrap();
    let mut input_mapping = HashMap::new();
    let mut output_mapping = HashMap::new();
    for (offset, (input, output)) in internal.into_iter().enumerate() {
        let node = format!("site{}", first + offset);
        let site = sites[first + offset].clone();
        input_mapping.insert(
            node.clone(),
            IndexMapping {
                true_index: site.clone(),
                internal_index: input,
            },
        );
        output_mapping.insert(
            node,
            IndexMapping {
                true_index: site,
                internal_index: output,
            },
        );
    }
    LinearOperator::new(mpo, input_mapping, output_mapping).unwrap()
}

/// Fit with a capped bond so that `y != A x`, then compare the returned
/// overlap with `<y | A x>` against the exact local image.
fn overlap_matches_exact_image<T: RandomScalar>(first: usize, count: usize) {
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(184);
    let sites: Vec<DynIndex> = (0..5).map(|_| make_index(2)).collect();
    let net = chain_network(&sites.iter().map(|s| vec![s.clone()]).collect::<Vec<_>>());
    let state = random_treetn::<T, _, _>(&mut rng, &net, LinkSpace::uniform(3)).unwrap();
    let operator = random_chain_operator::<T>(&sites, first, count, &mut rng);

    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let options = ApplyOptions::fit()
        .with_initial_max_bond_dim(2)
        .with_max_bond_dim(3)
        .with_nfullsweeps(2);
    let (image, overlap) = apply_linear_operator_to_indices_with_overlap_on_session(
        &operator,
        &state,
        &[],
        &[],
        options,
        &mut session,
    )
    .unwrap();

    let exact = apply_linear_operator(&operator, &state, ApplyOptions::naive()).unwrap();
    let reference = image.inner(&exact).unwrap();
    let difference = (overlap.real() - reference.real()).hypot(overlap.imag() - reference.imag());
    let scale = reference.real().hypot(reference.imag());
    assert!(
        difference <= 1e-12 * scale,
        "overlap {overlap:?} differs from <y|Ax> {reference:?} by {difference}"
    );
    // The cap makes the fit inexact, so the check is not the trivial <Ax|Ax>.
    let exact_norm_sq = exact.inner(&exact).unwrap().real();
    assert!((exact_norm_sq - overlap.real()).abs() > 1e-8 * exact_norm_sq);
}

#[test]
fn fit_overlap_matches_exact_image_for_full_operator() {
    overlap_matches_exact_image::<f64>(0, 5);
    overlap_matches_exact_image::<Complex64>(0, 5);
}

#[test]
fn fit_overlap_matches_exact_image_for_partial_operator() {
    // The operator covers sites 1..=3; sites 0 and 4 are extended by identity.
    overlap_matches_exact_image::<f64>(1, 3);
    overlap_matches_exact_image::<Complex64>(1, 3);
}

#[test]
fn fit_overlap_rejects_methods_other_than_fit() {
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(7);
    let sites: Vec<DynIndex> = (0..2).map(|_| make_index(2)).collect();
    let net = chain_network(&sites.iter().map(|s| vec![s.clone()]).collect::<Vec<_>>());
    let state = random_treetn::<f64, _, _>(&mut rng, &net, LinkSpace::uniform(2)).unwrap();
    let operator = random_chain_operator::<f64>(&sites, 0, 2, &mut rng);
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let error = apply_linear_operator_to_indices_with_overlap_on_session(
        &operator,
        &state,
        &[],
        &[],
        ApplyOptions::zipup(),
        &mut session,
    )
    .unwrap_err();
    assert!(
        matches!(&error, LinearOperatorIndexApplyError::ApplyFailed { message }
            if message.contains("requires ContractionMethod::Fit")),
        "{error}"
    );
}
