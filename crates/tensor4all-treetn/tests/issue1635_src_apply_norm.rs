//! Regression test for tensor4all-rs#1635.
//!
//! An SRC application used to record the requested endpoint as the canonical
//! center while the chain recurrence left the non-isometric factor at the
//! opposite endpoint. `TreeTN::norm()` then took the single-center shortcut
//! and returned that unrelated factor's norm (sqrt(2) instead of the dense
//! norm here). The represented tensor was always correct; only the canonical
//! certificate was stale.
//!
//! The operator below is a dense MPO covering every node of a 3-node chain,
//! which exercises the chain SRC path with an endpoint center.

use std::collections::HashMap;

use tensor4all_core::IdxTensor;
use tensor4all_treetn::{
    apply_linear_operator, ApplyOptions, CanonicalForm, IndexMapping, LinearOperator, TreeTN,
};

type DynIndex = tensor4all_core::DynIndex;

fn values(n: usize, offset: usize) -> Vec<f64> {
    (0..n)
        .map(|k| {
            let x = ((k as u64 * 37 + offset as u64 * 11 + 3) % 100) as f64 / 100.0;
            x - 0.5
        })
        .collect()
}

#[test]
fn src_apply_norm_matches_the_dense_norm() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let s2 = DynIndex::new_dyn(2);
    let b01 = DynIndex::new_dyn(2);
    let b12 = DynIndex::new_dyn(2);

    let state = TreeTN::<IdxTensor, String>::from_tensors(
        vec![
            IdxTensor::from_dense(vec![s0.clone(), b01.clone()], values(4, 0)).unwrap(),
            IdxTensor::from_dense(vec![b01.clone(), s1.clone(), b12.clone()], values(8, 1))
                .unwrap(),
            IdxTensor::from_dense(vec![b12.clone(), s2.clone()], values(4, 2)).unwrap(),
        ],
        vec!["n0".to_string(), "n1".to_string(), "n2".to_string()],
    )
    .unwrap();

    let in0 = DynIndex::new_dyn(2);
    let in1 = DynIndex::new_dyn(2);
    let in2 = DynIndex::new_dyn(2);
    let out0 = DynIndex::new_dyn(2);
    let out1 = DynIndex::new_dyn(2);
    let out2 = DynIndex::new_dyn(2);
    let c01 = DynIndex::new_dyn(2);
    let c12 = DynIndex::new_dyn(2);

    let mpo = TreeTN::<IdxTensor, String>::from_tensors(
        vec![
            IdxTensor::from_dense(vec![out0.clone(), in0.clone(), c01.clone()], values(8, 3))
                .unwrap(),
            IdxTensor::from_dense(
                vec![c01.clone(), out1.clone(), in1.clone(), c12.clone()],
                values(16, 4),
            )
            .unwrap(),
            IdxTensor::from_dense(vec![c12.clone(), out2.clone(), in2.clone()], values(8, 5))
                .unwrap(),
        ],
        vec!["n0".to_string(), "n1".to_string(), "n2".to_string()],
    )
    .unwrap();

    let mut input_mapping = HashMap::new();
    input_mapping.insert(
        "n0".to_string(),
        IndexMapping {
            true_index: s0.clone(),
            internal_index: in0.clone(),
        },
    );
    input_mapping.insert(
        "n1".to_string(),
        IndexMapping {
            true_index: s1.clone(),
            internal_index: in1.clone(),
        },
    );
    input_mapping.insert(
        "n2".to_string(),
        IndexMapping {
            true_index: s2.clone(),
            internal_index: in2.clone(),
        },
    );
    let mut output_mapping = HashMap::new();
    output_mapping.insert(
        "n0".to_string(),
        IndexMapping {
            true_index: s0.clone(),
            internal_index: out0.clone(),
        },
    );
    output_mapping.insert(
        "n1".to_string(),
        IndexMapping {
            true_index: s1.clone(),
            internal_index: out1.clone(),
        },
    );
    output_mapping.insert(
        "n2".to_string(),
        IndexMapping {
            true_index: s2.clone(),
            internal_index: out2.clone(),
        },
    );
    let operator = LinearOperator::new(mpo, input_mapping, output_mapping).unwrap();

    let mut result =
        apply_linear_operator(&operator, &state, ApplyOptions::src().with_max_bond_dim(8)).unwrap();
    let naive = apply_linear_operator(&operator, &state, ApplyOptions::naive()).unwrap();

    let result_dense = result.to_dense().unwrap();
    let naive_dense = naive.to_dense().unwrap();
    let dense_error = result_dense.distance(&naive_dense).unwrap();
    assert!(
        dense_error < 1.0e-10,
        "SRC apply changed the represented tensor: residual {dense_error:e}"
    );

    assert_eq!(result.canonical_form(), Some(CanonicalForm::Unitary));
    assert!(result.canonical_region().contains(&"n0".to_string()));

    let dense_norm = result_dense.norm().unwrap();
    let norm = result.norm().unwrap();
    let relative_error = (norm - dense_norm).abs() / dense_norm;
    assert!(
        relative_error < 1.0e-10,
        "norm() {norm:e} differs from dense norm {dense_norm:e}"
    );
}
