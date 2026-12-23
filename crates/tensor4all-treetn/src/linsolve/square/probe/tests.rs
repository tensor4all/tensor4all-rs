//! Tests for randomized residual probes.

use std::collections::HashMap;

use tensor4all_core::{AnyScalar, DynIndex, IdxTensor};

use super::*;
use crate::operator::{apply_linear_operator, ApplyOptions, IndexMapping};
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
    LinearOperator::new(mpo, input, output).unwrap()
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
    LinearOperator::new(mpo, input, output).unwrap()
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

/// Two-site operator with generic (neither symmetric nor Hermitian) dense
/// tensors and operator bond 2. `complex` selects complex-valued entries.
fn nonhermitian_operator(
    s0: &DynIndex,
    s1: &DynIndex,
    complex: bool,
) -> LinearOperator<IdxTensor, String> {
    let s0_in = DynIndex::new_dyn(s0.dim());
    let s0_out = DynIndex::new_dyn(s0.dim());
    let s1_in = DynIndex::new_dyn(s1.dim());
    let s1_out = DynIndex::new_dyn(s1.dim());
    let bond = DynIndex::new_dyn(2);
    let size0 = s0.dim() * s0.dim() * bond.dim();
    let size1 = bond.dim() * s1.dim() * s1.dim();
    let entry = |i: usize| {
        let real = 0.3 + ((i * 7 + 1) % 5) as f64 * 0.17 - ((i * 3) % 4) as f64 * 0.21;
        if complex {
            AnyScalar::new_complex(real, -0.2 + ((i * 5 + 3) % 7) as f64 * 0.11)
        } else {
            AnyScalar::new_real(real)
        }
    };

    let t0 = IdxTensor::from_dense_any(
        vec![s0_out.clone(), s0_in.clone(), bond.clone()],
        (0..size0).map(entry).collect(),
    )
    .unwrap();
    let t1 = IdxTensor::from_dense_any(
        vec![bond.clone(), s1_out.clone(), s1_in.clone()],
        (0..size1).map(entry).collect(),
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
    LinearOperator::new(mpo, input, output).unwrap()
}

/// Single-site operator whose dense matrix is triangular, hence not symmetric.
fn single_node_operator(site: &DynIndex) -> LinearOperator<IdxTensor, String> {
    let s_in = DynIndex::new_dyn(site.dim());
    let s_out = DynIndex::new_dyn(site.dim());
    let t = IdxTensor::from_dense(
        vec![s_out.clone(), s_in.clone()],
        vec![1.0_f64, 2.0, 0.0, 3.0],
    )
    .unwrap();
    let mpo = TreeTN::from_tensors(vec![t], vec!["site".to_string()]).unwrap();
    let mut input = HashMap::new();
    input.insert(
        "site".to_string(),
        IndexMapping {
            true_index: site.clone(),
            internal_index: s_in,
        },
    );
    let mut output = HashMap::new();
    output.insert(
        "site".to_string(),
        IndexMapping {
            true_index: site.clone(),
            internal_index: s_out,
        },
    );
    LinearOperator::new(mpo, input, output).unwrap()
}

fn single_node_state(site: &DynIndex, data: Vec<f64>) -> TreeTN<IdxTensor, String> {
    let t = IdxTensor::from_dense(vec![site.clone()], data).unwrap();
    TreeTN::from_tensors(vec![t], vec!["site".to_string()]).unwrap()
}

/// Exact `(a0 + a1 A) x` used to build right-hand sides with a known residual.
fn linear_system_rhs(
    operator: &LinearOperator<IdxTensor, String>,
    x: &TreeTN<IdxTensor, String>,
    a0: &AnyScalar,
    a1: &AnyScalar,
) -> TreeTN<IdxTensor, String> {
    let ax = apply_linear_operator(operator, x, ApplyOptions::naive()).unwrap();
    x.axpby(a0.clone(), &ax, a1.clone()).unwrap()
}

#[test]
fn probe_adjoint_handles_a_non_symmetric_real_operator() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let x_bond = DynIndex::new_dyn(2);
    let x = state(&s0, &s1, &x_bond, 1.0);
    let operator = nonhermitian_operator(&s0, &s1, false);
    let a0 = AnyScalar::new_real(0.75);
    let a1 = AnyScalar::new_real(-1.25);
    let rhs = linear_system_rhs(&operator, &x, &a0, &a1);

    // b = (a0 + a1 A)x, so the probe numerator is exactly zero only when the
    // adjoint really is A^T (with the input/output mappings swapped).
    let samples = random_probe(
        &operator,
        &x,
        &rhs,
        a0,
        a1,
        ProbeSpec {
            rank: 2,
            samples: 4,
            seed: 31,
        },
    )
    .unwrap();

    for sample in &samples {
        assert!(
            sample.value < 1.0e-12,
            "exact solution of a non-symmetric real operator should probe to zero, got {}",
            sample.value
        );
    }
}

#[test]
fn probe_adjoint_handles_a_non_hermitian_complex_operator() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let x_bond = DynIndex::new_dyn(2);
    let x = complex_state(&s0, &s1, &x_bond, 0.7);
    let operator = nonhermitian_operator(&s0, &s1, true);
    let a0 = AnyScalar::new_complex(0.6, -0.4);
    let a1 = AnyScalar::new_complex(1.3, 0.8);
    let spec = ProbeSpec {
        rank: 2,
        samples: 4,
        seed: 37,
    };

    // An exact solution probes to zero only if the adjoint conjugates the MPO
    // tensors *and* swaps the mappings.
    let exact = linear_system_rhs(&operator, &x, &a0, &a1);
    let samples = random_probe(&operator, &x, &exact, a0.clone(), a1.clone(), spec).unwrap();
    for sample in &samples {
        assert!(
            sample.value < 1.0e-10,
            "exact solution of a non-Hermitian complex operator should probe to \
             zero, got {}",
            sample.value
        );
    }

    // Scale the exact right-hand side by 1/(1+c): the residual is then r = c b,
    // whose probe ratio is exactly |c| for every sample. This pins the
    // numerator, not just its vanishing.
    let c = AnyScalar::new_complex(0.5, -0.25);
    let factor = AnyScalar::new_real(1.0) / (AnyScalar::new_real(1.0) + c.clone());
    let scaled_rhs = exact.scale(factor).unwrap();
    let samples = random_probe(&operator, &x, &scaled_rhs, a0, a1, spec).unwrap();
    let expected = 0.5_f64.hypot(0.25);
    for sample in &samples {
        assert!(
            (sample.value - expected).abs() < 1.0e-10,
            "probe ratio for r = c b should be |c| = {expected}, got {}",
            sample.value
        );
    }
}

#[test]
fn probe_supports_a_single_node_network_without_bonds() {
    let site = DynIndex::new_dyn(2);
    let x = single_node_state(&site, vec![0.5, -1.25]);
    let operator = single_node_operator(&site);
    let a0 = AnyScalar::new_real(0.5);
    let a1 = AnyScalar::new_real(1.5);
    let rhs = linear_system_rhs(&operator, &x, &a0, &a1);

    // A single-node network has no bond, so `rank >= 2` must not trip the bond
    // invariant and `peak_bond` is 1.
    let samples = random_probe(
        &operator,
        &x,
        &rhs,
        a0,
        a1,
        ProbeSpec {
            rank: 3,
            samples: 2,
            seed: 29,
        },
    )
    .unwrap();

    for sample in &samples {
        assert_eq!(sample.peak_bond, 1);
        assert!(
            sample.value < 1.0e-12,
            "exact single-node solution should probe to zero, got {}",
            sample.value
        );
    }
}

#[test]
fn probe_reports_infinity_instead_of_nan_for_non_finite_samples() {
    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let bond = DynIndex::new_dyn(2);
    let operator = identity_operator(&s0, &s1);
    let x = state(&s0, &s1, &bond, f64::NAN);
    let rhs = state(&s0, &s1, &bond, 1.0);

    let samples = random_probe(
        &operator,
        &x,
        &rhs,
        AnyScalar::new_real(0.0),
        AnyScalar::new_real(1.0),
        ProbeSpec {
            rank: 2,
            samples: 2,
            seed: 41,
        },
    )
    .unwrap();

    assert!(
        samples.iter().all(|sample| !sample.value.is_nan()),
        "probe samples must not be NaN"
    );
    let residual = max_probe_ratio(&samples);
    assert!(
        residual.is_infinite() && residual > 0.0,
        "a non-finite sample must fail closed as +inf, got {residual}"
    );
}

#[test]
fn max_probe_ratio_fails_closed_on_nan() {
    let samples = [
        ProbeSample {
            value: 0.25,
            peak_bond: 2,
        },
        ProbeSample {
            value: f64::NAN,
            peak_bond: 2,
        },
    ];
    assert_eq!(max_probe_ratio(&samples), f64::INFINITY);
}

/// One node holding two site legs of equal dimension, on fresh indices: the
/// state `x`, the right-hand side `b` and an identity operator over both legs.
/// The data are laid out in the same leg order on every call, so every call
/// builds the same linear system and only the index ids differ.
fn two_leg_node_system() -> (
    LinearOperator<IdxTensor, String>,
    TreeTN<IdxTensor, String>,
    TreeTN<IdxTensor, String>,
) {
    let row = DynIndex::new_dyn(2);
    let col = DynIndex::new_dyn(2);
    let node = || vec!["node".to_string()];
    let tensor = |data: Vec<f64>| IdxTensor::from_dense(vec![row.clone(), col.clone()], data);
    let x = TreeTN::from_tensors(vec![tensor(vec![1.0, 2.0, 3.0, 4.0]).unwrap()], node()).unwrap();
    let b =
        TreeTN::from_tensors(vec![tensor(vec![0.5, -1.0, 2.0, 0.25]).unwrap()], node()).unwrap();

    let (row_in, row_out) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
    let (col_in, col_out) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
    let identity = IdxTensor::delta(
        &[row_in.clone(), col_in.clone()],
        &[row_out.clone(), col_out.clone()],
    )
    .unwrap();
    let mpo = TreeTN::from_tensors(vec![identity], node()).unwrap();
    let mapping = |true_index: &DynIndex, internal_index: DynIndex| IndexMapping {
        true_index: true_index.clone(),
        internal_index,
    };
    let input = HashMap::from([(
        "node".to_string(),
        vec![mapping(&row, row_in), mapping(&col, col_in)],
    )]);
    let output = HashMap::from([(
        "node".to_string(),
        vec![mapping(&row, row_out), mapping(&col, col_out)],
    )]);
    let operator = LinearOperator::new_multi(mpo, input, output).unwrap();
    (operator, x, b)
}

#[test]
fn probe_estimate_does_not_depend_on_index_ids() {
    // The same system rebuilt on fresh index ids must draw the same probe
    // state for one seed, so every estimate agrees bit for bit. Ordering the
    // two site legs by an id-dependent key passes 16 rebuilds with
    // probability 2^-15.
    let spec = ProbeSpec {
        rank: 2,
        samples: 3,
        seed: 7,
    };
    let estimates: Vec<Vec<u64>> = (0..16)
        .map(|_| {
            let (operator, x, b) = two_leg_node_system();
            random_probe(
                &operator,
                &x,
                &b,
                AnyScalar::new_real(0.0),
                AnyScalar::new_real(1.0),
                spec,
            )
            .unwrap()
            .iter()
            .map(|sample| sample.value.to_bits())
            .collect()
        })
        .collect();

    // x is not the solution, so every sample sees a nonzero residual.
    assert!(estimates[0].iter().all(|&bits| f64::from_bits(bits) > 0.0));
    for (rebuild, values) in estimates.iter().enumerate() {
        assert_eq!(
            values, &estimates[0],
            "rebuild {rebuild} drew another probe state for the same seed"
        );
    }
}
