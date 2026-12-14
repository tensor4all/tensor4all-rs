//! Placing a `LinearOperator` on a state: `place_on`, and the input check
//! of the application entries.

use std::collections::{HashMap, HashSet};

use tensor4all_core::{DynIndex, IdxTensor, IndexLike, TagSet, TensorIndex};
use tensor4all_tensorbackend::{explicit::Session, CpuEngine};
use tensor4all_treetn::{
    apply_linear_operator, apply_linear_operator_certified,
    apply_linear_operator_to_indices_on_session, bind_linear_operator_indices, ApplyOptions,
    CertifiedApplyError, CertifiedApplyOptions, IndexMapping, LinearOperator, OutputPlacement,
    TreeTN, TreeTNOperationError,
};

/// A two-node chain state on nodes 0 - 1 with site indices `[s0, s1]`.
fn chain_state() -> (TreeTN<IdxTensor, usize>, [DynIndex; 2]) {
    let sites = [DynIndex::new_dyn(2), DynIndex::new_dyn(2)];
    let bond = DynIndex::new_dyn(1);
    let left = IdxTensor::from_dense(vec![sites[0].clone(), bond.clone()], vec![1.0, 2.0]).unwrap();
    let right = IdxTensor::from_dense(vec![bond, sites[1].clone()], vec![3.0, 4.0]).unwrap();
    let state = TreeTN::from_tensors(vec![left, right], vec![0, 1]).unwrap();
    (state, sites)
}

/// A two-node operator on nodes 0 - 1 whose input at node `n` has true index
/// `inputs[n]` and whose outputs are fresh.
fn chain_operator(inputs: [&DynIndex; 2]) -> LinearOperator<IdxTensor, usize> {
    let internal: Vec<(DynIndex, DynIndex)> = (0..2)
        .map(|_| (DynIndex::new_dyn(2), DynIndex::new_dyn(2)))
        .collect();
    let bond = DynIndex::new_dyn(1);
    let left = IdxTensor::from_dense(
        vec![internal[0].0.clone(), internal[0].1.clone(), bond.clone()],
        vec![1.0, 2.0, 3.0, 4.0],
    )
    .unwrap();
    let right = IdxTensor::from_dense(
        vec![bond, internal[1].0.clone(), internal[1].1.clone()],
        vec![5.0, 6.0, 7.0, 8.0],
    )
    .unwrap();
    let mpo = TreeTN::from_tensors(vec![left, right], vec![0, 1]).unwrap();
    let input = (0..2)
        .map(|node| {
            let mapping = IndexMapping {
                true_index: inputs[node].clone(),
                internal_index: internal[node].0.clone(),
            };
            (node, mapping)
        })
        .collect();
    let output = (0..2)
        .map(|node| {
            let mapping = IndexMapping {
                true_index: DynIndex::new_dyn(2),
                internal_index: internal[node].1.clone(),
            };
            (node, mapping)
        })
        .collect::<HashMap<_, _>>();
    LinearOperator::new(mpo, input, output).unwrap()
}

/// `index`'s identity (id, tags, prime level) with another dimension: index
/// equality ignores the dimension, so the two compare equal.
fn same_identity_other_dim(index: &DynIndex, dim: usize) -> DynIndex {
    DynIndex::new(index.id, dim)
}

/// A two-node operator whose inputs and outputs have dimension 3 and whose
/// true inputs carry the identity of the state's sites (dimension 2).
fn operator_on_sites_with_another_dim(sites: &[DynIndex; 2]) -> LinearOperator<IdxTensor, usize> {
    let built = chain_operator_with(&[vec![3], vec![3]], 0.9);
    let mut inputs = built.operator.input_mappings().clone();
    for (node, site) in sites.iter().enumerate() {
        inputs.get_mut(&node).unwrap()[0].true_index = same_identity_other_dim(site, 3);
    }
    LinearOperator::new_multi(
        built.operator.mpo().clone(),
        inputs,
        built.operator.output_mappings().clone(),
    )
    .unwrap()
}

fn assert_input_dimension_mismatch(error: &TreeTNOperationError) {
    assert!(matches!(
        error,
        TreeTNOperationError::InvalidConfiguration { .. }
    ));
    let text = format!("{error:#}");
    assert!(text.contains("at node 0 has dimension 3"), "{text}");
    assert!(text.contains("with dimension 2"), "{text}");
}

#[test]
fn apply_refuses_an_input_the_state_holds_with_another_dimension() {
    let (state, sites) = chain_state();
    let operator = operator_on_sites_with_another_dim(&sites);
    let error = apply_linear_operator(&operator, &state, ApplyOptions::naive()).unwrap_err();
    assert_input_dimension_mismatch(&error);
}

#[test]
fn certified_apply_refuses_an_input_the_state_holds_with_another_dimension() {
    let (state, sites) = chain_state();
    let operator = operator_on_sites_with_another_dim(&sites);
    let error = apply_linear_operator_certified(&operator, &state, CertifiedApplyOptions::new(0.0))
        .unwrap_err();
    match error {
        CertifiedApplyError::Operation { source } => assert_input_dimension_mismatch(&source),
        other => panic!("unexpected error {other:?}"),
    }
}

/// Indices with `index`'s id that differ from it by prime level or by tags;
/// full index equality keeps them distinct from `index`.
fn same_id_variants(index: &DynIndex) -> [(&'static str, DynIndex); 2] {
    [
        ("prime level", index.prime()),
        (
            "tags",
            DynIndex::new_with_tags(*index.id(), index.dim(), TagSet::from_str("Other").unwrap()),
        ),
    ]
}

#[test]
fn apply_refuses_an_input_of_the_same_id_with_other_prime_level_or_tags() {
    let (state, sites) = chain_state();
    for (differs_by, variant) in same_id_variants(&sites[0]) {
        assert_ne!(variant, sites[0], "{differs_by}");
        let operator = chain_operator([&variant, &sites[1]]);
        let error = apply_linear_operator(&operator, &state, ApplyOptions::naive()).unwrap_err();
        assert!(
            matches!(error, TreeTNOperationError::InvalidGraph { .. }),
            "{differs_by}"
        );
        let text = format!("{error:#}");
        assert!(
            text.contains("at node 0 is not a site index of the state there"),
            "{differs_by}: {text}"
        );
    }
}

fn assert_crossed_input(error: &TreeTNOperationError) {
    assert!(matches!(error, TreeTNOperationError::InvalidGraph { .. }));
    let text = format!("{error:#}");
    assert!(
        text.contains("at node 0 is not a site index of the state there"),
        "{text}"
    );
    assert!(text.contains("site index of state node 1"), "{text}");
}

#[test]
fn apply_refuses_an_input_bound_at_another_node() {
    let (state, sites) = chain_state();
    // Node 0's input is the state's site at node 1, and the other way round.
    let operator = chain_operator([&sites[1], &sites[0]]);
    let error = apply_linear_operator(&operator, &state, ApplyOptions::naive()).unwrap_err();
    assert_crossed_input(&error);
}

#[test]
fn certified_apply_refuses_an_input_bound_at_another_node() {
    let (state, sites) = chain_state();
    let operator = chain_operator([&sites[1], &sites[0]]);
    let error = apply_linear_operator_certified(&operator, &state, CertifiedApplyOptions::new(0.0))
        .unwrap_err();
    match error {
        CertifiedApplyError::Operation { source } => assert_crossed_input(&source),
        other => panic!("unexpected error {other:?}"),
    }
}

#[test]
fn session_apply_refuses_an_input_bound_at_another_node() {
    let (state, sites) = chain_state();
    let own = [DynIndex::new_dyn(2), DynIndex::new_dyn(2)];
    let operator = chain_operator([&own[0], &own[1]]);
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    // Bind node 0's input to the state's site at node 1, and the other way round.
    let error = apply_linear_operator_to_indices_on_session(
        &operator,
        &state,
        &[
            (own[0].clone(), sites[1].clone()),
            (own[1].clone(), sites[0].clone()),
        ],
        &[],
        ApplyOptions::naive(),
        &mut session,
    )
    .unwrap_err();
    let text = error.to_string();
    assert!(
        text.contains("at node 0 is not a site index of the state there"),
        "{text}"
    );
    assert!(text.contains("site index of state node 1"), "{text}");
}

#[test]
fn apply_accepts_inputs_bound_at_their_nodes() {
    let (state, sites) = chain_state();
    let operator = chain_operator([&sites[0], &sites[1]]);
    let result = apply_linear_operator(&operator, &state, ApplyOptions::naive()).unwrap();
    let outputs: HashSet<DynIndex> = (0..2)
        .map(|node| {
            operator
                .get_output_mapping(&node)
                .unwrap()
                .true_index
                .clone()
        })
        .collect();
    let result_sites: HashSet<DynIndex> = (0..2)
        .flat_map(|node| result.site_space(&node).unwrap().iter().cloned())
        .collect();
    assert_eq!(result_sites, outputs);
}

// ---------------------------------------------------------------------------
// LinearOperator::place_on
// ---------------------------------------------------------------------------

/// Deterministic, pairwise distinct tensor entries.
fn entries(len: usize, seed: f64) -> Vec<f64> {
    (0..len)
        .map(|k| ((k as f64 + 1.0) * seed).sin() + 0.1 * k as f64)
        .collect()
}

/// A chain of nodes `0..sites.len()` with the given site indices per node and
/// bonds of dimension 2.
fn chain_with_sites(sites: &[Vec<DynIndex>], seed: f64) -> TreeTN<IdxTensor, usize> {
    let bonds: Vec<DynIndex> = (1..sites.len()).map(|_| DynIndex::new_dyn(2)).collect();
    let tensors = sites
        .iter()
        .enumerate()
        .map(|(node, node_sites)| {
            let indices: Vec<DynIndex> = node
                .checked_sub(1)
                .map(|left| bonds[left].clone())
                .into_iter()
                .chain(node_sites.iter().cloned())
                .chain(bonds.get(node).cloned())
                .collect();
            let len = indices.iter().map(|index| index.dim()).product();
            IdxTensor::from_dense(indices, entries(len, seed + node as f64)).unwrap()
        })
        .collect();
    TreeTN::from_tensors(tensors, (0..sites.len()).collect()).unwrap()
}

/// An operator on a chain `0..dims.len()` whose node `n` has one input and one
/// output of each dimension in `dims[n]`, with fresh true indices.
struct ChainOperator {
    operator: LinearOperator<IdxTensor, usize>,
    inputs: Vec<Vec<DynIndex>>,
    outputs: Vec<Vec<DynIndex>>,
}

fn chain_operator_with(dims: &[Vec<usize>], seed: f64) -> ChainOperator {
    let fresh = |node_dims: &Vec<usize>| -> Vec<DynIndex> {
        node_dims
            .iter()
            .map(|&dim| DynIndex::new_dyn(dim))
            .collect()
    };
    let inputs: Vec<Vec<DynIndex>> = dims.iter().map(fresh).collect();
    let outputs: Vec<Vec<DynIndex>> = dims.iter().map(fresh).collect();
    let internal_in: Vec<Vec<DynIndex>> = dims.iter().map(fresh).collect();
    let internal_out: Vec<Vec<DynIndex>> = dims.iter().map(fresh).collect();
    let node_sites: Vec<Vec<DynIndex>> = internal_in
        .iter()
        .zip(&internal_out)
        .map(|(ins, outs)| ins.iter().chain(outs).cloned().collect())
        .collect();
    let mpo = chain_with_sites(&node_sites, seed);
    let mappings = |trues: &Vec<Vec<DynIndex>>, internal: &Vec<Vec<DynIndex>>| {
        trues
            .iter()
            .zip(internal)
            .enumerate()
            .map(|(node, (trues, internal))| {
                let list = trues
                    .iter()
                    .zip(internal)
                    .map(|(true_index, internal_index)| IndexMapping {
                        true_index: true_index.clone(),
                        internal_index: internal_index.clone(),
                    })
                    .collect();
                (node, list)
            })
            .collect::<HashMap<_, _>>()
    };
    let operator = LinearOperator::new_multi(
        mpo,
        mappings(&inputs, &internal_in),
        mappings(&outputs, &internal_out),
    )
    .unwrap();
    ChainOperator {
        operator,
        inputs,
        outputs,
    }
}

fn max_deviation(a: &TreeTN<IdxTensor, usize>, b: &TreeTN<IdxTensor, usize>) -> f64 {
    a.to_dense()
        .unwrap()
        .sub(&b.to_dense().unwrap())
        .unwrap()
        .maxabs()
        .unwrap()
}

fn sites_of(tree: &TreeTN<IdxTensor, usize>) -> HashSet<DynIndex> {
    tree.node_names()
        .iter()
        .flat_map(|node| tree.site_space(node).unwrap().iter().cloned())
        .collect()
}

fn text(error: &TreeTNOperationError) -> String {
    format!("{error:#}")
}

#[test]
fn place_on_reversed_nodes_matches_rename_and_align() {
    let sites: Vec<Vec<DynIndex>> = (0..4).map(|_| vec![DynIndex::new_dyn(2)]).collect();
    let state = chain_with_sites(&sites, 0.3);
    let built = chain_operator_with(&[vec![2], vec![2]], 0.7);
    let nodes = [(0, 3), (1, 2)];

    let placed = built
        .operator
        .clone()
        .place_on(
            state.site_index_network(),
            &nodes,
            &[],
            OutputPlacement::StateIndices,
        )
        .unwrap();
    for (op_node, state_node) in nodes {
        assert!(placed.get_input_mapping(&op_node).is_none() || op_node == state_node);
        let input = placed.get_input_mapping(&state_node).unwrap();
        let output = placed.get_output_mapping(&state_node).unwrap();
        assert_eq!(input.true_index, sites[state_node][0]);
        assert_eq!(output.true_index, sites[state_node][0]);
    }

    let mut legacy = built.operator.rename_nodes(&nodes).unwrap();
    legacy.align_to_state(&state).unwrap();
    let placed_result = apply_linear_operator(&placed, &state, ApplyOptions::naive()).unwrap();
    let legacy_result = apply_linear_operator(&legacy, &state, ApplyOptions::naive()).unwrap();
    assert!(max_deviation(&placed_result, &legacy_result) < 1e-12);
    assert_eq!(sites_of(&placed_result), sites_of(&state));
}

#[test]
fn place_on_matches_inputs_by_unique_dimension() {
    // One node with site indices of dimensions 2 and 3.
    let sites = vec![vec![DynIndex::new_dyn(2), DynIndex::new_dyn(3)]];
    let state = chain_with_sites(&sites, 0.2);
    let built = chain_operator_with(&[vec![3, 2]], 0.5);
    let placed = built
        .operator
        .place_on(state.site_index_network(), &[], &[], OutputPlacement::Own)
        .unwrap();
    let bound: Vec<DynIndex> = placed
        .get_input_mappings(&0)
        .unwrap()
        .iter()
        .map(|mapping| mapping.true_index.clone())
        .collect();
    assert_eq!(bound, vec![sites[0][1].clone(), sites[0][0].clone()]);
}

/// A one-node state with two site indices of dimension 2, and a one-node
/// operator with two inputs and two outputs of dimension 2.
fn two_equal_sites() -> (TreeTN<IdxTensor, usize>, Vec<DynIndex>, ChainOperator) {
    let sites = vec![DynIndex::new_dyn(2), DynIndex::new_dyn(2)];
    let state = chain_with_sites(std::slice::from_ref(&sites), 0.4);
    let built = chain_operator_with(&[vec![2, 2]], 0.9);
    (state, sites, built)
}

#[test]
fn place_on_with_pairs_equals_explicit_binding() {
    let (state, sites, built) = two_equal_sites();
    // Cross the pairing, so that a first-match binding would differ.
    let input_pairs = [
        (built.inputs[0][0].clone(), sites[1].clone()),
        (built.inputs[0][1].clone(), sites[0].clone()),
    ];
    let output_pairs = vec![
        (built.outputs[0][0].clone(), sites[1].clone()),
        (built.outputs[0][1].clone(), sites[0].clone()),
    ];
    let placed = built
        .operator
        .clone()
        .place_on(
            state.site_index_network(),
            &[],
            &input_pairs,
            OutputPlacement::Pairs(output_pairs.clone()),
        )
        .unwrap();
    let bound = bind_linear_operator_indices(&built.operator, &input_pairs, &output_pairs).unwrap();
    let placed_result = apply_linear_operator(&placed, &state, ApplyOptions::naive()).unwrap();
    let bound_result = apply_linear_operator(&bound, &state, ApplyOptions::naive()).unwrap();
    assert!(max_deviation(&placed_result, &bound_result) < 1e-12);
}

#[test]
fn place_on_refuses_equal_dimensions_without_pairs() {
    let (state, _sites, built) = two_equal_sites();
    let error = built
        .operator
        .place_on(state.site_index_network(), &[], &[], OutputPlacement::Own)
        .unwrap_err();
    assert!(matches!(
        error,
        TreeTNOperationError::InvalidConfiguration { .. }
    ));
    let message = text(&error);
    assert!(message.contains("node 0"), "{message}");
    assert!(message.contains("explicit"), "{message}");
}

#[test]
fn place_on_refuses_a_node_the_state_lacks() {
    let sites: Vec<Vec<DynIndex>> = (0..2).map(|_| vec![DynIndex::new_dyn(2)]).collect();
    let state = chain_with_sites(&sites, 0.3);
    let built = chain_operator_with(&[vec![2], vec![2]], 0.7);
    let error = built
        .operator
        .place_on(
            state.site_index_network(),
            &[(1, 5)],
            &[],
            OutputPlacement::Own,
        )
        .unwrap_err();
    assert!(matches!(error, TreeTNOperationError::InvalidGraph { .. }));
    assert!(text(&error).contains("operator node 5 is not a node of the state"));
}

#[test]
fn place_on_refuses_a_pair_whose_state_index_sits_at_another_node() {
    let sites: Vec<Vec<DynIndex>> = (0..2).map(|_| vec![DynIndex::new_dyn(2)]).collect();
    let state = chain_with_sites(&sites, 0.3);
    let built = chain_operator_with(&[vec![2], vec![2]], 0.7);
    let pairs = [(built.inputs[0][0].clone(), sites[1][0].clone())];
    let error = built
        .operator
        .place_on(
            state.site_index_network(),
            &[],
            &pairs,
            OutputPlacement::Own,
        )
        .unwrap_err();
    assert!(matches!(error, TreeTNOperationError::InvalidGraph { .. }));
    let message = text(&error);
    assert!(message.contains("at node 0"), "{message}");
    assert!(message.contains("site index of state node 1"), "{message}");
}

#[test]
fn place_on_refuses_a_dimension_mismatch() {
    let sites = vec![vec![DynIndex::new_dyn(3)]];
    let state = chain_with_sites(&sites, 0.3);
    let built = chain_operator_with(&[vec![2]], 0.7);
    let error = built
        .operator
        .clone()
        .place_on(state.site_index_network(), &[], &[], OutputPlacement::Own)
        .unwrap_err();
    assert!(text(&error).contains("dimension 2"), "{}", text(&error));
    let pairs = [(built.inputs[0][0].clone(), sites[0][0].clone())];
    let error = built
        .operator
        .place_on(
            state.site_index_network(),
            &[],
            &pairs,
            OutputPlacement::Own,
        )
        .unwrap_err();
    assert!(text(&error).contains("dimension"), "{}", text(&error));
}

#[test]
fn place_on_refuses_a_state_site_index_without_an_input() {
    let sites = vec![vec![DynIndex::new_dyn(2), DynIndex::new_dyn(3)]];
    let state = chain_with_sites(&sites, 0.3);
    let built = chain_operator_with(&[vec![2]], 0.7);
    let error = built
        .operator
        .place_on(state.site_index_network(), &[], &[], OutputPlacement::Own)
        .unwrap_err();
    assert!(matches!(error, TreeTNOperationError::InvalidGraph { .. }));
    let message = text(&error);
    assert!(message.contains(&format!("{:?}", sites[0][1])), "{message}");
    assert!(
        message.contains("at operator node 0 is not an operator input"),
        "{message}"
    );
}

#[test]
fn place_on_output_cases() {
    let sites: Vec<Vec<DynIndex>> = (0..3).map(|_| vec![DynIndex::new_dyn(2)]).collect();
    let state = chain_with_sites(&sites, 0.3);
    let built = chain_operator_with(&[vec![2], vec![2]], 0.7);
    let nodes = [(0, 1), (1, 2)];
    let place = |outputs| {
        built
            .operator
            .clone()
            .place_on(state.site_index_network(), &nodes, &[], outputs)
    };

    // The operator's own output indices.
    let own = place(OutputPlacement::Own).unwrap();
    let result = apply_linear_operator(&own, &state, ApplyOptions::naive()).unwrap();
    let expected: HashSet<DynIndex> = [
        sites[0][0].clone(),
        built.outputs[0][0].clone(),
        built.outputs[1][0].clone(),
    ]
    .into();
    assert_eq!(sites_of(&result), expected);

    // The state's indices: the result is in the state's site space.
    let in_state = place(OutputPlacement::StateIndices).unwrap();
    let result = apply_linear_operator(&in_state, &state, ApplyOptions::naive()).unwrap();
    assert_eq!(sites_of(&result), sites_of(&state));
    // Same values as with the operator's own outputs, renamed.
    let renamed = apply_linear_operator(&own, &state, ApplyOptions::naive())
        .unwrap()
        .replaceind(&built.outputs[0][0], &sites[1][0])
        .unwrap()
        .replaceind(&built.outputs[1][0], &sites[2][0])
        .unwrap();
    assert!(max_deviation(&result, &renamed) < 1e-12);

    // Caller-given indices; an output not named keeps its own index.
    let wanted = DynIndex::new_dyn(2);
    let pairs = place(OutputPlacement::Pairs(vec![(
        built.outputs[1][0].clone(),
        wanted.clone(),
    )]))
    .unwrap();
    let result = apply_linear_operator(&pairs, &state, ApplyOptions::naive()).unwrap();
    let expected: HashSet<DynIndex> =
        [sites[0][0].clone(), built.outputs[0][0].clone(), wanted].into();
    assert_eq!(sites_of(&result), expected);
}

#[test]
fn place_on_refuses_bad_outputs() {
    let sites: Vec<Vec<DynIndex>> = (0..3).map(|_| vec![DynIndex::new_dyn(2)]).collect();
    let state = chain_with_sites(&sites, 0.3);
    let built = chain_operator_with(&[vec![2], vec![2]], 0.7);
    let nodes = [(0, 1), (1, 2)];
    let place = |outputs| {
        built
            .operator
            .clone()
            .place_on(state.site_index_network(), &nodes, &[], outputs)
    };
    let refused = |outputs, needle: &str| {
        let error = place(outputs).unwrap_err();
        assert!(text(&error).contains(needle), "{needle}: {}", text(&error));
    };

    // A desired index of another dimension.
    refused(
        OutputPlacement::Pairs(vec![(built.outputs[0][0].clone(), DynIndex::new_dyn(3))]),
        "dimension",
    );
    // Two outputs on one index.
    let shared = DynIndex::new_dyn(2);
    refused(
        OutputPlacement::Pairs(vec![
            (built.outputs[0][0].clone(), shared.clone()),
            (built.outputs[1][0].clone(), shared),
        ]),
        "more than one output",
    );
    // An output on the site index of a node the operator leaves as identity.
    refused(
        OutputPlacement::Pairs(vec![(built.outputs[0][0].clone(), sites[0][0].clone())]),
        "identity",
    );
    // An index that is not an output of the operator.
    refused(
        OutputPlacement::Pairs(vec![(DynIndex::new_dyn(2), DynIndex::new_dyn(2))]),
        "not an output",
    );
}

#[test]
fn place_on_state_indices_refuses_a_node_with_several_mappings() {
    let (state, sites, built) = two_equal_sites();
    let pairs = [
        (built.inputs[0][0].clone(), sites[0].clone()),
        (built.inputs[0][1].clone(), sites[1].clone()),
    ];
    let error = built
        .operator
        .place_on(
            state.site_index_network(),
            &[],
            &pairs,
            OutputPlacement::StateIndices,
        )
        .unwrap_err();
    let message = text(&error);
    assert!(message.contains("node 0"), "{message}");
    assert!(
        message.contains("one input and one output mapping"),
        "{message}"
    );
}

#[test]
fn place_on_refuses_a_pair_state_index_the_state_holds_with_another_dimension() {
    let sites = vec![vec![DynIndex::new_dyn(2)]];
    let state = chain_with_sites(&sites, 0.3);
    let built = chain_operator_with(&[vec![3]], 0.7);
    // The state holds the site with dimension 2; the pair names it with the
    // operator input's dimension 3.
    let pairs = [(
        built.inputs[0][0].clone(),
        same_identity_other_dim(&sites[0][0], 3),
    )];
    let error = built
        .operator
        .place_on(
            state.site_index_network(),
            &[],
            &pairs,
            OutputPlacement::Own,
        )
        .unwrap_err();
    assert!(matches!(
        error,
        TreeTNOperationError::InvalidConfiguration { .. }
    ));
    let text = text(&error);
    assert!(text.contains("has dimension 3"), "{text}");
    assert!(text.contains("at node 0 with dimension 2"), "{text}");
}

#[test]
fn place_on_refuses_a_pair_operator_index_of_another_dimension() {
    let sites = vec![vec![DynIndex::new_dyn(2)]];
    let state = chain_with_sites(&sites, 0.3);
    let built = chain_operator_with(&[vec![2]], 0.7);
    // The pair names the operator's input with dimension 5.
    let pairs = [(
        same_identity_other_dim(&built.inputs[0][0], 5),
        sites[0][0].clone(),
    )];
    let error = built
        .operator
        .place_on(
            state.site_index_network(),
            &[],
            &pairs,
            OutputPlacement::Own,
        )
        .unwrap_err();
    assert!(matches!(
        error,
        TreeTNOperationError::InvalidConfiguration { .. }
    ));
    let text = text(&error);
    assert!(text.contains("with dimension 5"), "{text}");
    assert!(text.contains("has dimension 2"), "{text}");
}

#[test]
fn place_on_refuses_a_pair_state_index_of_the_same_id_with_other_prime_level_or_tags() {
    let sites = vec![vec![DynIndex::new_dyn(2)]];
    let state = chain_with_sites(&sites, 0.3);
    let built = chain_operator_with(&[vec![2]], 0.7);
    for (differs_by, variant) in same_id_variants(&sites[0][0]) {
        assert_ne!(variant, sites[0][0], "{differs_by}");
        let pairs = [(built.inputs[0][0].clone(), variant)];
        let error = built
            .operator
            .clone()
            .place_on(
                state.site_index_network(),
                &[],
                &pairs,
                OutputPlacement::Own,
            )
            .unwrap_err();
        assert!(
            matches!(error, TreeTNOperationError::InvalidGraph { .. }),
            "{differs_by}"
        );
        let text = text(&error);
        assert!(
            text.contains("is not a site index of the state at node 0"),
            "{differs_by}: {text}"
        );
    }
}

#[test]
fn place_on_state_indices_treats_an_empty_mapping_list_like_an_omitted_node() {
    // Node 1 has no site index in the state and no leg in the operator.
    let site = DynIndex::new_dyn(2);
    let state = chain_with_sites(&[vec![site.clone()], vec![]], 0.3);
    let (internal_in, internal_out) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
    let mpo = chain_with_sites(
        &[vec![internal_in.clone(), internal_out.clone()], vec![]],
        0.7,
    );
    let (true_in, true_out) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
    let place = |empty_lists_at_node_1: bool| {
        let mut inputs = HashMap::from([(
            0,
            vec![IndexMapping {
                true_index: true_in.clone(),
                internal_index: internal_in.clone(),
            }],
        )]);
        let mut outputs = HashMap::from([(
            0,
            vec![IndexMapping {
                true_index: true_out.clone(),
                internal_index: internal_out.clone(),
            }],
        )]);
        if empty_lists_at_node_1 {
            inputs.insert(1, Vec::new());
            outputs.insert(1, Vec::new());
        }
        LinearOperator::new_multi(mpo.clone(), inputs, outputs)
            .unwrap()
            .place_on(
                state.site_index_network(),
                &[],
                &[],
                OutputPlacement::StateIndices,
            )
    };
    let omitted = place(false).unwrap();
    let empty = place(true).unwrap();
    for placed in [&omitted, &empty] {
        assert_eq!(placed.get_input_mapping(&0).unwrap().true_index, site);
        assert_eq!(placed.get_output_mapping(&0).unwrap().true_index, site);
        assert!(placed
            .output_mappings()
            .get(&1)
            .is_none_or(|list| list.is_empty()));
    }
}
