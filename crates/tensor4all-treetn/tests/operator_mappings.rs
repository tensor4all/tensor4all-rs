//! `LinearOperator`'s mapping invariant: the checked constructors and
//! `map_mpo`.

use std::collections::HashMap;

use tensor4all_core::{AnyScalar, DynIndex, IdxTensor, TagSet, TensorIndex};
use tensor4all_treetn::{IndexMapping, LinearOperator, TreeTN, TreeTNOperationError};

/// A two-node MPO on nodes 0 - 1 with internal indices
/// `[(in0, out0), (in1, out1)]` of dimension 2 and distinct entries.
fn two_node_chain() -> (TreeTN<IdxTensor, usize>, [(DynIndex, DynIndex); 2]) {
    let internal = [
        (DynIndex::new_dyn(2), DynIndex::new_dyn(2)),
        (DynIndex::new_dyn(2), DynIndex::new_dyn(2)),
    ];
    let bond = DynIndex::new_dyn(1);
    let left = IdxTensor::from_dense(
        vec![internal[0].0.clone(), internal[0].1.clone(), bond.clone()],
        vec![1.0_f64, 2.0, 3.0, 4.0],
    )
    .unwrap();
    let right = IdxTensor::from_dense(
        vec![bond, internal[1].0.clone(), internal[1].1.clone()],
        vec![5.0_f64, 6.0, 7.0, 8.0],
    )
    .unwrap();
    let mpo = TreeTN::from_tensors(vec![left, right], vec![0, 1]).unwrap();
    (mpo, internal)
}

fn mapping(true_index: &DynIndex, internal_index: &DynIndex) -> IndexMapping<DynIndex> {
    IndexMapping {
        true_index: true_index.clone(),
        internal_index: internal_index.clone(),
    }
}

/// Input and output mappings of `two_node_chain`, with fresh true indices.
#[allow(clippy::type_complexity)]
fn valid_mappings(
    internal: &[(DynIndex, DynIndex); 2],
) -> (
    HashMap<usize, Vec<IndexMapping<DynIndex>>>,
    HashMap<usize, Vec<IndexMapping<DynIndex>>>,
) {
    let inputs = (0..2)
        .map(|node| {
            (
                node,
                vec![mapping(&DynIndex::new_dyn(2), &internal[node].0)],
            )
        })
        .collect();
    let outputs = (0..2)
        .map(|node| {
            (
                node,
                vec![mapping(&DynIndex::new_dyn(2), &internal[node].1)],
            )
        })
        .collect();
    (inputs, outputs)
}

fn message(error: &TreeTNOperationError) -> String {
    format!("{error:#}")
}

#[test]
fn new_multi_accepts_mappings_the_mpo_serves() {
    let (mpo, internal) = two_node_chain();
    let (inputs, outputs) = valid_mappings(&internal);
    let operator = LinearOperator::new_multi(mpo, inputs, outputs).unwrap();
    assert_eq!(
        operator.get_input_mapping(&1).unwrap().internal_index,
        internal[1].0
    );
    assert_eq!(
        operator.get_output_mapping(&0).unwrap().internal_index,
        internal[0].1
    );
}

#[test]
fn new_accepts_one_mapping_per_node() {
    let (mpo, internal) = two_node_chain();
    let site = DynIndex::new_dyn(2);
    let inputs = HashMap::from([(0, mapping(&site, &internal[0].0))]);
    let outputs = HashMap::from([(0, mapping(&site, &internal[0].1))]);
    let operator = LinearOperator::new(mpo, inputs, outputs).unwrap();
    assert_eq!(operator.get_input_mapping(&0).unwrap().true_index, site);
    assert!(operator.get_input_mapping(&1).is_none());
}

#[test]
fn constructors_refuse_a_mapping_at_a_node_the_mpo_lacks() {
    let (mpo, internal) = two_node_chain();
    let inputs = HashMap::from([(7, mapping(&DynIndex::new_dyn(2), &internal[0].0))]);
    let error = LinearOperator::new(mpo, inputs, HashMap::new()).unwrap_err();
    assert!(matches!(error, TreeTNOperationError::InvalidGraph { .. }));
    let text = message(&error);
    assert!(text.contains("input mapping at node 7"), "{text}");
    assert!(text.contains("not a node of the operator's MPO"), "{text}");
}

#[test]
fn constructors_refuse_an_internal_index_at_another_node() {
    let (mpo, internal) = two_node_chain();
    let (mut inputs, outputs) = valid_mappings(&internal);
    // Node 0's input points at node 1's internal input index.
    inputs.insert(0, vec![mapping(&DynIndex::new_dyn(2), &internal[1].0)]);
    inputs.remove(&1);
    let error = LinearOperator::new_multi(mpo, inputs, outputs).unwrap_err();
    assert!(matches!(error, TreeTNOperationError::InvalidGraph { .. }));
    let text = message(&error);
    assert!(text.contains("input mapping at node 0"), "{text}");
    assert!(text.contains("site index of MPO node 1"), "{text}");
}

#[test]
fn constructors_refuse_an_internal_index_outside_the_mpo() {
    let (mpo, internal) = two_node_chain();
    let (inputs, mut outputs) = valid_mappings(&internal);
    outputs
        .get_mut(&1)
        .unwrap()
        .push(mapping(&DynIndex::new_dyn(2), &DynIndex::new_dyn(2)));
    let error = LinearOperator::new_multi(mpo, inputs, outputs).unwrap_err();
    assert!(matches!(error, TreeTNOperationError::InvalidGraph { .. }));
    let text = message(&error);
    assert!(text.contains("output mapping at node 1"), "{text}");
    assert!(text.contains("not a site index of the MPO"), "{text}");
}

#[test]
fn constructors_refuse_a_true_index_of_another_dimension() {
    let (mpo, internal) = two_node_chain();
    let (mut inputs, outputs) = valid_mappings(&internal);
    inputs.insert(1, vec![mapping(&DynIndex::new_dyn(3), &internal[1].0)]);
    let error = LinearOperator::new_multi(mpo, inputs, outputs).unwrap_err();
    assert!(matches!(
        error,
        TreeTNOperationError::InvalidConfiguration { .. }
    ));
    let text = message(&error);
    assert!(text.contains("input mapping at node 1"), "{text}");
    assert!(text.contains("dimension 2 but its true index"), "{text}");
}

/// `index`'s identity (id, tags, prime level) with another dimension: index
/// equality ignores the dimension, so the two compare equal.
fn same_identity_other_dim(index: &DynIndex, dim: usize) -> DynIndex {
    DynIndex::new(index.id, dim)
}

#[test]
fn constructors_refuse_an_internal_index_the_mpo_holds_with_another_dimension() {
    let (mpo, internal) = two_node_chain();
    let (mut inputs, outputs) = valid_mappings(&internal);
    // The MPO holds `in1` with dimension 2; this mapping names it with
    // dimension 3, the dimension of its true index.
    let renamed = same_identity_other_dim(&internal[1].0, 3);
    assert_eq!(renamed, internal[1].0);
    inputs.insert(1, vec![mapping(&DynIndex::new_dyn(3), &renamed)]);
    let error = LinearOperator::new_multi(mpo, inputs, outputs).unwrap_err();
    assert!(matches!(
        error,
        TreeTNOperationError::InvalidConfiguration { .. }
    ));
    let text = message(&error);
    assert!(text.contains("input mapping at node 1"), "{text}");
    assert!(text.contains("has dimension 3"), "{text}");
    assert!(text.contains("with dimension 2"), "{text}");
}

/// Indices with `index`'s id that differ from it by prime level or by tags;
/// full index equality keeps them distinct from `index`.
fn same_id_variants(index: &DynIndex) -> [(&'static str, DynIndex); 2] {
    [
        ("prime level", index.prime()),
        (
            "tags",
            DynIndex::new_with_tags(index.id, index.dim, TagSet::from_str("Other").unwrap()),
        ),
    ]
}

#[test]
fn constructors_refuse_an_internal_index_of_the_same_id_with_other_prime_level_or_tags() {
    let (mpo, internal) = two_node_chain();
    for (differs_by, variant) in same_id_variants(&internal[1].0) {
        assert_ne!(variant, internal[1].0, "{differs_by}");
        let (mut inputs, outputs) = valid_mappings(&internal);
        inputs.insert(1, vec![mapping(&DynIndex::new_dyn(2), &variant)]);
        let error = LinearOperator::new_multi(mpo.clone(), inputs, outputs).unwrap_err();
        assert!(
            matches!(error, TreeTNOperationError::InvalidGraph { .. }),
            "{differs_by}"
        );
        let text = message(&error);
        assert!(
            text.contains("is not a site index of the MPO"),
            "{differs_by}: {text}"
        );
    }
}

#[test]
fn constructors_refuse_an_internal_index_mapped_twice() {
    let (mpo, internal) = two_node_chain();
    let (inputs, mut outputs) = valid_mappings(&internal);
    // Node 0's output reuses node 0's internal input index.
    outputs.insert(0, vec![mapping(&DynIndex::new_dyn(2), &internal[0].0)]);
    let error = LinearOperator::new_multi(mpo, inputs, outputs).unwrap_err();
    assert!(matches!(
        error,
        TreeTNOperationError::InvalidConfiguration { .. }
    ));
    let text = message(&error);
    assert!(text.contains("at node 0"), "{text}");
    assert!(text.contains("mapped more than once"), "{text}");
}

fn valid_operator() -> LinearOperator<IdxTensor, usize> {
    let (mpo, internal) = two_node_chain();
    let (inputs, outputs) = valid_mappings(&internal);
    LinearOperator::new_multi(mpo, inputs, outputs).unwrap()
}

#[test]
fn map_mpo_scales_an_operator_in_one_call() {
    let operator = valid_operator();
    let scaled = operator
        .clone()
        .map_mpo(|mpo| mpo.scale(AnyScalar::new_real(-2.5)))
        .unwrap();

    let expected = operator
        .mpo()
        .to_dense()
        .unwrap()
        .scale(AnyScalar::new_real(-2.5))
        .unwrap();
    let error = scaled
        .mpo()
        .to_dense()
        .unwrap()
        .sub(&expected)
        .unwrap()
        .maxabs()
        .unwrap();
    assert!(error < 1e-12, "max deviation {error:e}");
    for node in 0..2 {
        let pairs = |op: &LinearOperator<IdxTensor, usize>| {
            let input = op.get_input_mapping(&node).unwrap();
            let output = op.get_output_mapping(&node).unwrap();
            [
                input.true_index.clone(),
                input.internal_index.clone(),
                output.true_index.clone(),
                output.internal_index.clone(),
            ]
        };
        assert_eq!(pairs(&scaled), pairs(&operator));
    }
}

#[test]
fn map_mpo_returns_no_operator_when_the_callback_fails() {
    let result = valid_operator().map_mpo(|_| Err(anyhow::anyhow!("callback refused")));
    let error = result.unwrap_err();
    assert!(matches!(error, TreeTNOperationError::Operation { .. }));
    assert!(
        message(&error).contains("callback refused"),
        "{}",
        message(&error)
    );
}

#[test]
fn map_mpo_keeps_the_kind_of_a_typed_callback_error() {
    let result = valid_operator().map_mpo(|_| {
        Err(TreeTNOperationError::InvalidConfiguration {
            source: anyhow::anyhow!("bad option"),
        })
    });
    assert!(matches!(
        result.unwrap_err(),
        TreeTNOperationError::InvalidConfiguration { .. }
    ));
}

#[test]
fn map_mpo_refuses_an_mpo_that_breaks_a_mapping() {
    let operator = valid_operator();
    let internal = operator
        .get_input_mapping(&1)
        .unwrap()
        .internal_index
        .clone();
    // The callback renames node 1's internal input index, which its input
    // mapping still names.
    let error = operator
        .map_mpo(|mpo| mpo.replaceind(&internal, &DynIndex::new_dyn(2)))
        .unwrap_err();
    assert!(matches!(error, TreeTNOperationError::InvalidGraph { .. }));
    let text = message(&error);
    assert!(text.contains("input mapping at node 1"), "{text}");
    assert!(text.contains("not a site index of the MPO"), "{text}");
}
