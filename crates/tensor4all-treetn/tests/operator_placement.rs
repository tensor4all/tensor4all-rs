//! Placing a `LinearOperator` on a state: the input side owned by the state.

use std::collections::{HashMap, HashSet};

use tensor4all_core::{DynIndex, IdxTensor};
use tensor4all_tensorbackend::{explicit::Session, CpuEngine};
use tensor4all_treetn::{
    apply_linear_operator, apply_linear_operator_certified,
    apply_linear_operator_to_indices_on_session, ApplyOptions, CertifiedApplyError,
    CertifiedApplyOptions, IndexMapping, LinearOperator, TreeTN, TreeTNOperationError,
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
