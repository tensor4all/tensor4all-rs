use num_complex::Complex64;
use tensor4all_core::{
    axpby_on_session, contract_with_options_on_session, AnyScalar, ContractionOptions, DynIndex,
    IdxTensor, IndexLike,
};
use tensor4all_tensorbackend::{explicit::Session, CpuEngine, TensorElement};

use super::super::structured_delta_session::{
    contract_pair_on_session_with_structured_delta, contract_with_structured_deltas_on_session,
};

/// A compact `scale * delta(left, right)`.
fn compact_delta<T: TensorElement + tensor4all_tensorbackend::StorageScalar + Copy>(
    left: &DynIndex,
    right: &DynIndex,
    scale: T,
) -> IdxTensor {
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
fn dense_delta<T: TensorElement + Copy + Default>(
    left: &DynIndex,
    right: &DynIndex,
    scale: T,
) -> IdxTensor {
    let n = left.dim();
    let mut data = vec![T::default(); n * n];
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

#[test]
fn legs_are_matched_by_full_index_equality() {
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let [s, c] = [3, 2].map(DynIndex::new_dyn);
    let primed = s.prime();
    let neighbour = dense(&[&s, &c], 0.4);

    // A same-ID prime pair is an ordinary identity between two distinct legs.
    let delta = compact_delta(&s, &primed, -2.5);
    let expected = contract_dense(
        &mut session,
        &[&dense_delta(&s, &primed, -2.5), &neighbour],
        &[],
    );
    let pairwise =
        contract_pair_on_session_with_structured_delta(&mut session, &delta, &neighbour).unwrap();
    let multi =
        contract_with_structured_deltas_on_session(&mut session, &[&delta, &neighbour], &[])
            .unwrap();
    for result in [pairwise, multi] {
        assert!(result.indices().contains(&primed));
        assert!(max_difference(&mut session, &result, &expected) < 1e-12);
    }

    // A neighbour holding `s'` shares no leg with `delta(s, v)`: the delta
    // must not be absorbed (and silently dropped) by an ID-only match.
    let v = DynIndex::new_dyn(3);
    let delta = compact_delta(&s, &v, 1.0);
    let primed_neighbour = dense(&[&primed, &c], 0.4);
    assert!(contract_pair_on_session_with_structured_delta(
        &mut session,
        &delta,
        &primed_neighbour
    )
    .is_err());
    assert!(contract_with_structured_deltas_on_session(
        &mut session,
        &[&delta, &primed_neighbour],
        &[]
    )
    .is_err());
}

#[test]
fn absorbed_identities_promote_the_neighbour_like_a_dense_contraction() {
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let [s, b, c] = [2, 2, 2].map(DynIndex::new_dyn);
    let real = dense(&[&b, &c], 0.4);
    let narrow =
        IdxTensor::from_dense(vec![b.clone(), c.clone()], vec![0.5_f32, -1.0, 2.0, 0.25]).unwrap();
    let unit = Complex64::new(1.0, 0.0);
    let cases = [
        (
            "unit complex delta, real neighbour",
            compact_delta(&s, &b, unit),
            dense_delta(&s, &b, unit),
            &real,
        ),
        (
            "unit f64 delta, f32 neighbour",
            compact_delta(&s, &b, 1.0_f64),
            dense_delta(&s, &b, 1.0_f64),
            &narrow,
        ),
        (
            "unit f32 delta, f64 neighbour",
            compact_delta(&s, &b, 1.0_f32),
            dense_delta(&s, &b, 1.0_f32),
            &real,
        ),
    ];
    for (case, compact, dense_equivalent, neighbour) in cases {
        let expected = contract_dense(&mut session, &[&dense_equivalent, neighbour], &[]);
        let result =
            contract_pair_on_session_with_structured_delta(&mut session, &compact, neighbour)
                .unwrap();
        assert_eq!(
            (
                result.is_f32(),
                result.is_f64(),
                result.is_c32(),
                result.is_c64()
            ),
            (
                expected.is_f32(),
                expected.is_f64(),
                expected.is_c32(),
                expected.is_c64()
            ),
            "{case}: dtype"
        );
        assert!(
            max_difference(&mut session, &result, &expected) < 1e-6,
            "{case}: values"
        );
    }
}

#[test]
fn absorption_checks_the_neighbour_for_session_admission() {
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let [s, b, c] = [2, 2, 2].map(DynIndex::new_dyn);
    let unit = compact_delta(&s, &b, 1.0);
    let tracked = dense(&[&b, &c], 0.4).enable_grad().unwrap();
    let non_uniform = IdxTensor::from_structured(
        vec![b.clone(), c.clone()],
        vec![1.0_f64, -3.0],
        vec![2],
        vec![1],
        vec![0, 0],
    )
    .unwrap();
    for (case, neighbour) in [("tracked", &tracked), ("non-uniform", &non_uniform)] {
        for (lhs, rhs) in [(&unit, neighbour), (neighbour, &unit)] {
            assert!(
                contract_pair_on_session_with_structured_delta(&mut session, lhs, rhs).is_err(),
                "{case}: pairwise contraction admitted the neighbour"
            );
            assert!(
                contract_with_structured_deltas_on_session(&mut session, &[lhs, rhs], &[]).is_err(),
                "{case}: multi-factor contraction admitted the neighbour"
            );
        }
    }
}

#[test]
fn chained_identities_do_not_depend_on_factor_order() {
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let [a, b, c, d] = [2, 2, 2, 3].map(DynIndex::new_dyn);
    let scaled = compact_delta(&a, &b, -2.5);
    let unit = compact_delta(&b, &c, 1.0);
    let tail = dense(&[&c, &d], 0.7);

    // Two compact factors alone are never merged into each other: the session
    // refuses the pair whichever comes first.
    for (lhs, rhs) in [(&scaled, &unit), (&unit, &scaled)] {
        assert!(contract_pair_on_session_with_structured_delta(&mut session, lhs, rhs).is_err());
    }

    // With a dense neighbour both are absorbed, one after the other.
    let expected = contract_dense(
        &mut session,
        &[&dense_delta(&a, &b, -2.5), &dense_delta(&b, &c, 1.0), &tail],
        &[],
    );
    for factors in [
        [&scaled, &unit, &tail],
        [&unit, &scaled, &tail],
        [&tail, &scaled, &unit],
    ] {
        let result =
            contract_with_structured_deltas_on_session(&mut session, &factors, &[]).unwrap();
        assert!(max_difference(&mut session, &result, &expected) < 1e-12);
    }
}
