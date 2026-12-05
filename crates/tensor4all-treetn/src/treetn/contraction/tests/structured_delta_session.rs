use tensor4all_core::{
    axpby_on_session, contract_with_options_on_session, AnyScalar, ContractionOptions, DynIndex,
    IdxTensor, IndexLike,
};
use tensor4all_tensorbackend::{explicit::Session, CpuEngine};

use super::super::structured_delta_session::contract_with_structured_deltas_on_session;

/// A compact `scale * delta(left, right)`.
fn compact_delta(left: &DynIndex, right: &DynIndex, scale: f64) -> IdxTensor {
    IdxTensor::from_structured(
        vec![left.clone(), right.clone()],
        vec![scale; left.dim()],
        vec![left.dim()],
        vec![1],
        vec![0, 0],
    )
    .unwrap()
}

/// The same delta with a dense payload, which the session contracts directly.
fn dense_delta(left: &DynIndex, right: &DynIndex, scale: f64) -> IdxTensor {
    let n = left.dim();
    let mut data = vec![0.0; n * n];
    for i in 0..n {
        data[i + n * i] = scale;
    }
    IdxTensor::from_dense(vec![left.clone(), right.clone()], data).unwrap()
}

fn dense(indices: &[&DynIndex], seed: f64) -> IdxTensor {
    let len: usize = indices.iter().map(|index| index.dim()).product();
    let data = (0..len).map(|i| seed + 0.37 * i as f64 - 0.05 * (i * i) as f64);
    IdxTensor::from_dense(
        indices.iter().map(|&index| index.clone()).collect(),
        data.collect(),
    )
    .unwrap()
}

fn contract_dense(
    session: &mut Session<'_>,
    tensors: &[&IdxTensor],
    retained: &[DynIndex],
) -> IdxTensor {
    contract_with_options_on_session(
        session,
        tensors,
        ContractionOptions::new().with_retain_indices(retained),
    )
    .unwrap()
}

fn max_difference(session: &mut Session<'_>, left: &IdxTensor, right: &IdxTensor) -> f64 {
    axpby_on_session(
        session,
        left,
        AnyScalar::new_real(1.0),
        right,
        AnyScalar::new_real(-1.0),
    )
    .unwrap()
    .maxabs()
    .unwrap()
}

#[test]
fn compact_identities_are_absorbed_into_a_neighbour_exactly() {
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let [s, b, c, d] = [3, 3, 2, 2].map(DynIndex::new_dyn);
    let neighbour = dense(&[&b, &c], 0.4);
    let tail = dense(&[&c, &d], -1.1);
    for scale in [1.0, -2.5] {
        // The delta is first in the list, so it is absorbed into the neighbour
        // that holds its other leg, not into an unrelated factor.
        let result = contract_with_structured_deltas_on_session(
            &mut session,
            &[&compact_delta(&s, &b, scale), &tail, &neighbour],
            &[],
        )
        .unwrap();
        let expected = contract_dense(
            &mut session,
            &[&dense_delta(&s, &b, scale), &tail, &neighbour],
            &[],
        );
        assert!(max_difference(&mut session, &result, &expected) < 1e-12);
    }
}

#[test]
fn dense_factors_take_the_session_contraction_unchanged() {
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let [a, b, c] = [2, 3, 2].map(DynIndex::new_dyn);
    let left = dense(&[&a, &b], 0.2);
    let right = dense(&[&b, &c], 0.9);
    let retained = [a.clone()];
    let result =
        contract_with_structured_deltas_on_session(&mut session, &[&left, &right], &retained)
            .unwrap();
    let expected = contract_dense(&mut session, &[&left, &right], &retained);
    assert!(max_difference(&mut session, &result, &expected) < 1e-12);
}

#[test]
fn deltas_that_are_not_private_identities_reach_the_session_and_are_refused() {
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let [s, b, c] = [2, 2, 2].map(DynIndex::new_dyn);
    let neighbour = dense(&[&b, &c], 0.4);

    // A retained leg is a batch axis: renaming it away would change the result.
    let retained = contract_with_structured_deltas_on_session(
        &mut session,
        &[&compact_delta(&s, &b, 1.0), &neighbour],
        std::slice::from_ref(&b),
    );
    // A leg shared by two other factors is a hyperedge, not a private bond.
    let shared = contract_with_structured_deltas_on_session(
        &mut session,
        &[&compact_delta(&s, &b, 1.0), &neighbour, &dense(&[&b], 0.3)],
        &[],
    );
    // A gradient-tracked identity must be contracted for its gradient.
    let tracked = contract_with_structured_deltas_on_session(
        &mut session,
        &[
            &compact_delta(&s, &b, 1.0).enable_grad().unwrap(),
            &neighbour,
        ],
        &[],
    );
    // A non-uniform payload is not an identity.
    let non_uniform = IdxTensor::from_structured(
        vec![s.clone(), b.clone()],
        vec![1.0, -3.0],
        vec![2],
        vec![1],
        vec![0, 0],
    )
    .unwrap();
    let scaled =
        contract_with_structured_deltas_on_session(&mut session, &[&non_uniform, &neighbour], &[]);
    for (case, outcome) in [
        ("retained leg", retained),
        ("shared leg", shared),
        ("tracked", tracked),
        ("non-uniform", scaled),
    ] {
        assert!(outcome.is_err(), "{case}: the compact factor was absorbed");
    }
}
