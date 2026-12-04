//! Tests for randomized residual probes.

use std::collections::HashMap;

use tensor4all_core::{AnyScalar, DynIndex, IdxTensor};

use super::*;
use crate::operator::IndexMapping;
use crate::treetn::TreeTN;

fn state(s0: &DynIndex, s1: &DynIndex, bond: &DynIndex, scale: f64) -> TreeTN<IdxTensor, String> {
    let size0 = s0.dim() * bond.dim();
    let size1 = bond.dim() * s1.dim();
    let t0 = IdxTensor::from_dense(vec![s0.clone(), bond.clone()], vec![scale; size0]).unwrap();
    let t1 = IdxTensor::from_dense(vec![bond.clone(), s1.clone()], vec![scale; size1]).unwrap();
    let mut tn = TreeTN::<IdxTensor, String>::new();
    let n0 = tn.add_tensor("site0".to_string(), t0).unwrap();
    let n1 = tn.add_tensor("site1".to_string(), t1).unwrap();
    tn.connect(n0, bond, n1, bond).unwrap();
    tn
}

fn complex_state(
    s0: &DynIndex,
    s1: &DynIndex,
    bond: &DynIndex,
    scale: f64,
) -> TreeTN<IdxTensor, String> {
    let entry = |_| AnyScalar::new_complex(scale, 0.5 * scale);
    let size0 = s0.dim() * bond.dim();
    let size1 = bond.dim() * s1.dim();
    let t0 = IdxTensor::from_dense_any(
        vec![s0.clone(), bond.clone()],
        (0..size0).map(entry).collect(),
    )
    .unwrap();
    let t1 = IdxTensor::from_dense_any(
        vec![bond.clone(), s1.clone()],
        (0..size1).map(entry).collect(),
    )
    .unwrap();
    let mut tn = TreeTN::<IdxTensor, String>::new();
    let n0 = tn.add_tensor("site0".to_string(), t0).unwrap();
    let n1 = tn.add_tensor("site1".to_string(), t1).unwrap();
    tn.connect(n0, bond, n1, bond).unwrap();
    tn
}

/// Two-site operator with internal input/output indices and operator bond 3.
fn operator(s0: &DynIndex, s1: &DynIndex) -> LinearOperator<IdxTensor, String> {
    let s0_in = DynIndex::new_dyn(s0.dim());
    let s0_out = DynIndex::new_dyn(s0.dim());
    let s1_in = DynIndex::new_dyn(s1.dim());
    let s1_out = DynIndex::new_dyn(s1.dim());
    let bond = DynIndex::new_dyn(3);

    let t0 = IdxTensor::from_dense(
        vec![s0_out.clone(), s0_in.clone(), bond.clone()],
        vec![1.0; s0.dim() * s0.dim() * bond.dim()],
    )
    .unwrap();
    let t1 = IdxTensor::from_dense(
        vec![bond.clone(), s1_out.clone(), s1_in.clone()],
        vec![1.0; bond.dim() * s1.dim() * s1.dim()],
    )
    .unwrap();
    let mut mpo = TreeTN::<IdxTensor, String>::new();
    let n0 = mpo.add_tensor("site0".to_string(), t0).unwrap();
    let n1 = mpo.add_tensor("site1".to_string(), t1).unwrap();
    mpo.connect(n0, &bond, n1, &bond).unwrap();

    let mut input = HashMap::new();
    input.insert(
        "site0".to_string(),
        IndexMapping {
            true_index: s0.clone(),
            internal_index: s0_in,
        },
    );
    input.insert(
        "site1".to_string(),
        IndexMapping {
            true_index: s1.clone(),
            internal_index: s1_in,
        },
    );
    let mut output = HashMap::new();
    output.insert(
        "site0".to_string(),
        IndexMapping {
            true_index: s0.clone(),
            internal_index: s0_out,
        },
    );
    output.insert(
        "site1".to_string(),
        IndexMapping {
            true_index: s1.clone(),
            internal_index: s1_out,
        },
    );
    LinearOperator::new(mpo, input, output)
}

/// Identity MPO with bond dimension 1 on the given site indices.
fn identity_operator(s0: &DynIndex, s1: &DynIndex) -> LinearOperator<IdxTensor, String> {
    let s0_in = DynIndex::new_dyn(s0.dim());
    let s0_out = DynIndex::new_dyn(s0.dim());
    let s1_in = DynIndex::new_dyn(s1.dim());
    let s1_out = DynIndex::new_dyn(s1.dim());
    let m_bond = DynIndex::new_dyn(1);
    let identity = vec![1.0_f64, 0.0, 0.0, 1.0];
    let t0 = IdxTensor::from_dense(
        vec![s0_out.clone(), s0_in.clone(), m_bond.clone()],
        identity.clone(),
    )
    .unwrap();
    let t1 = IdxTensor::from_dense(
        vec![m_bond.clone(), s1_out.clone(), s1_in.clone()],
        identity,
    )
    .unwrap();
    let mut mpo = TreeTN::<IdxTensor, String>::new();
    let n0 = mpo.add_tensor("site0".to_string(), t0).unwrap();
    let n1 = mpo.add_tensor("site1".to_string(), t1).unwrap();
    mpo.connect(n0, &m_bond, n1, &m_bond).unwrap();

    let mut input = HashMap::new();
    input.insert(
        "site0".to_string(),
        IndexMapping {
            true_index: s0.clone(),
            internal_index: s0_in,
        },
    );
    input.insert(
        "site1".to_string(),
        IndexMapping {
            true_index: s1.clone(),
            internal_index: s1_in,
        },
    );
    let mut output = HashMap::new();
    output.insert(
        "site0".to_string(),
        IndexMapping {
            true_index: s0.clone(),
            internal_index: s0_out,
        },
    );
    output.insert(
        "site1".to_string(),
        IndexMapping {
            true_index: s1.clone(),
            internal_index: s1_out,
        },
    );
    LinearOperator::new(mpo, input, output)
}

#[test]
fn probe_never_forms_operator_times_solution_bond() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let x_bond = DynIndex::new_dyn(5);
    let b_bond = DynIndex::new_dyn(2);
    let x = state(&s0, &s1, &x_bond, 1.0);
    let b = state(&s0, &s1, &b_bond, 1.0);
    let operator = operator(&s0, &s1);

    let samples = random_probe(
        &operator,
        &x,
        &b,
        AnyScalar::new_real(1.0),
        AnyScalar::new_real(1.0),
        ProbeSpec {
            rank: 2,
            samples: 1,
            seed: 7,
        },
    )
    .unwrap();

    // z has bond rank 2, the operator has bond 3.
    assert_eq!(samples[0].peak_bond, 6);
    assert!(samples[0].peak_bond < 3 * x_bond.dim());
}

#[test]
fn probe_reports_zero_for_an_exact_identity_solution() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let x_bond = DynIndex::new_dyn(4);
    let x = state(&s0, &s1, &x_bond, 1.5);
    let operator = identity_operator(&s0, &s1);

    let samples = random_probe(
        &operator,
        &x,
        &x,
        AnyScalar::new_real(0.0),
        AnyScalar::new_real(1.0),
        ProbeSpec {
            rank: 2,
            samples: 3,
            seed: 11,
        },
    )
    .unwrap();

    for sample in samples {
        assert!(
            sample.value < 1.0e-12,
            "exact identity solution should have zero probe, got {}",
            sample.value
        );
    }
}

#[test]
fn probe_handles_complex_states() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let x_bond = DynIndex::new_dyn(3);
    let x = complex_state(&s0, &s1, &x_bond, 1.0);
    let operator = identity_operator(&s0, &s1);

    let samples = random_probe(
        &operator,
        &x,
        &x,
        AnyScalar::new_real(0.0),
        AnyScalar::new_real(1.0),
        ProbeSpec {
            rank: 2,
            samples: 2,
            seed: 13,
        },
    )
    .unwrap();

    for sample in samples {
        assert!(
            sample.value < 1.0e-12,
            "exact complex identity solution should have zero probe, got {}",
            sample.value
        );
    }
}

#[test]
fn probe_handles_a_zero_overlap_denominator() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let bond = DynIndex::new_dyn(2);
    let operator = identity_operator(&s0, &s1);
    let spec = ProbeSpec {
        rank: 2,
        samples: 3,
        seed: 17,
    };

    let zero = state(&s0, &s1, &bond, 0.0);
    let samples = random_probe(
        &operator,
        &zero,
        &zero,
        AnyScalar::new_real(0.0),
        AnyScalar::new_real(1.0),
        spec,
    )
    .unwrap();
    assert_eq!(max_probe_ratio(&samples), 0.0);

    let nonzero = state(&s0, &s1, &bond, 1.0);
    let samples = random_probe(
        &operator,
        &nonzero,
        &zero,
        AnyScalar::new_real(0.0),
        AnyScalar::new_real(1.0),
        spec,
    )
    .unwrap();
    assert!(
        samples.iter().all(|sample| sample.value.is_infinite()),
        "a nonzero overlap with a zero RHS overlap must report an infinite ratio"
    );
}

#[test]
fn probe_rejects_an_operator_that_does_not_match_the_state() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let other0 = DynIndex::new_dyn(2);
    let other1 = DynIndex::new_dyn(2);
    let bond = DynIndex::new_dyn(2);
    let operator = identity_operator(&s0, &s1);
    let x = state(&other0, &other1, &bond, 1.0);

    let error = random_probe(
        &operator,
        &x,
        &x,
        AnyScalar::new_real(0.0),
        AnyScalar::new_real(1.0),
        ProbeSpec {
            rank: 2,
            samples: 1,
            seed: 19,
        },
    )
    .expect_err("mismatched site indices must be rejected");
    assert!(
        error.to_string().contains("solution site space"),
        "unexpected error: {error}"
    );
}

#[test]
fn probe_conjugates_complex_system_coefficients() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let x_bond = DynIndex::new_dyn(3);
    let x = complex_state(&s0, &s1, &x_bond, 1.0);
    let operator = identity_operator(&s0, &s1);
    let a0 = AnyScalar::new_complex(1.0, 2.0);
    let rhs = x.scale(a0.clone()).unwrap();

    let samples = random_probe(
        &operator,
        &x,
        &rhs,
        a0,
        AnyScalar::new_real(0.0),
        ProbeSpec {
            rank: 2,
            samples: 2,
            seed: 23,
        },
    )
    .unwrap();

    for sample in samples {
        assert!(
            sample.value < 1.0e-12,
            "a₀ x = b must project to zero for complex a₀, got {}",
            sample.value
        );
    }
}

#[test]
fn probe_is_reproducible_for_a_seed() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let x_bond = DynIndex::new_dyn(3);
    let b_bond = DynIndex::new_dyn(2);
    let x = state(&s0, &s1, &x_bond, 1.0);
    let b = state(&s0, &s1, &b_bond, 0.5);
    let operator = operator(&s0, &s1);

    let spec = ProbeSpec {
        rank: 2,
        samples: 4,
        seed: 123,
    };
    let first = random_probe(
        &operator,
        &x,
        &b,
        AnyScalar::new_real(1.0),
        AnyScalar::new_real(1.0),
        spec,
    )
    .unwrap();
    let second = random_probe(
        &operator,
        &x,
        &b,
        AnyScalar::new_real(1.0),
        AnyScalar::new_real(1.0),
        spec,
    )
    .unwrap();

    assert_eq!(first.len(), second.len());
    for (left, right) in first.iter().zip(second.iter()) {
        assert_eq!(left.value.to_bits(), right.value.to_bits());
        assert_eq!(left.peak_bond, right.peak_bond);
    }
}

#[test]
fn probe_spec_extracts_parameters() {
    let (spec, tol) =
        probe_spec(&crate::ResidualCheck::random_probe(3, 5, 11, 2.5e-7)).expect("probe spec");
    assert_eq!(spec.rank, 3);
    assert_eq!(spec.samples, 5);
    assert_eq!(spec.seed, 11);
    assert_eq!(tol, 2.5e-7);
    assert!(probe_spec(&crate::ResidualCheck::Off).is_none());
}
