//! Tests for positional pairwise folding of generic-path N-ary contractions in
//! [`TreeTNCachedEvaluator`] (M3 open question 8, step (a)).

use super::*;
use tensor4all_core::TensorConstructionLike;
use tensor4all_tensorbackend::explicit::Session;
use tensor4all_tensorbackend::CpuBackend;

fn scalar_bits(value: &AnyScalar) -> (u64, u64) {
    (value.real().to_bits(), value.imag().to_bits())
}

/// Deterministic pseudo-random-like value generator for test tensors.
fn det_scalar<T: CachedEvaluatorTestScalar>(seed: usize) -> T {
    let x = ((seed.wrapping_mul(37).wrapping_add(13)) % 29) as f64 - 14.0;
    let y = ((seed.wrapping_mul(53).wrapping_add(7)) % 23) as f64 - 11.0;
    T::from_parts(x * 0.125 + 0.05, y * 0.1 - 0.03)
}

struct BranchedGenericFixture {
    tree: TreeTN<IdxTensor, usize>,
    sites: Vec<DynIndex>,
    flat: Vec<usize>,
    shape: [usize; 2],
    b01: DynIndex,
    b02: DynIndex,
    b03: DynIndex,
    b14: DynIndex,
    b15: DynIndex,
}

/// Builds a 6-node branched tree where:
/// - node 0 (center) has 3 neighbors: 1, 2, 3 (so center contraction has 4 operands);
/// - node 1 has 2 children: 4, 5 (so directed message 1 -> 0 has 3 operands);
/// - if `multi_site` is true, nodes 0 and 1 each carry 2 site indices (forcing the generic path even for `f64`).
fn branched_generic_fixture<T: CachedEvaluatorTestScalar>(
    multi_site: bool,
) -> BranchedGenericFixture {
    let s0a = DynIndex::new_dyn(2);
    let s0b = DynIndex::new_dyn(2);
    let s1a = DynIndex::new_dyn(2);
    let s1b = DynIndex::new_dyn(2);
    let s2 = DynIndex::new_dyn(2);
    let s3 = DynIndex::new_dyn(2);
    let s4 = DynIndex::new_dyn(2);
    let s5 = DynIndex::new_dyn(2);

    let b01 = DynIndex::new_dyn(2);
    let b02 = DynIndex::new_dyn(3);
    let b03 = DynIndex::new_dyn(2);
    let b14 = DynIndex::new_dyn(2);
    let b15 = DynIndex::new_dyn(3);

    let make_tensor = |indices: Vec<DynIndex>, offset: usize| -> IdxTensor {
        let len: usize = indices.iter().map(IndexLike::dim).product();
        let data: Vec<T> = (0..len).map(|i| det_scalar::<T>(offset + i)).collect();
        IdxTensor::from_dense(indices, data).unwrap()
    };

    let t0_indices = if multi_site {
        vec![
            s0a.clone(),
            s0b.clone(),
            b01.clone(),
            b02.clone(),
            b03.clone(),
        ]
    } else {
        vec![s0a.clone(), b01.clone(), b02.clone(), b03.clone()]
    };
    let t1_indices = if multi_site {
        vec![
            s1a.clone(),
            s1b.clone(),
            b01.clone(),
            b14.clone(),
            b15.clone(),
        ]
    } else {
        vec![s1a.clone(), b01.clone(), b14.clone(), b15.clone()]
    };
    let t0 = make_tensor(t0_indices, 1);
    let t1 = make_tensor(t1_indices, 101);
    let t2 = make_tensor(vec![s2.clone(), b02.clone()], 201);
    let t3 = make_tensor(vec![s3.clone(), b03.clone()], 301);
    let t4 = make_tensor(vec![s4.clone(), b14.clone()], 401);
    let t5 = make_tensor(vec![s5.clone(), b15.clone()], 501);

    let tree = TreeTN::<IdxTensor, usize>::from_tensors(
        vec![t0, t1, t2, t3, t4, t5],
        vec![0, 1, 2, 3, 4, 5],
    )
    .unwrap();

    let sites = if multi_site {
        vec![s0a, s0b, s1a, s1b, s2, s3, s4, s5]
    } else {
        vec![s0a, s1a, s2, s3, s4, s5]
    };

    let n_sites = sites.len();
    let n_points = 12usize;
    let mut flat = Vec::with_capacity(n_sites * n_points);
    for p in 0..n_points {
        for s in 0..n_sites {
            flat.push((p.wrapping_mul(3).wrapping_add(s)) % 2);
        }
    }
    BranchedGenericFixture {
        tree,
        sites,
        flat,
        shape: [n_sites, n_points],
        b01,
        b02,
        b03,
        b14,
        b15,
    }
}

/// Asserts that the recorded pairwise contraction steps follow exact
/// left-to-right positional order:
/// - directed message `1 -> 0`: `(node 1 slice, child 4 msg)` eliminates `b14`,
///   then `(acc, child 5 msg)` eliminates `b15`;
/// - center `0`: `(center 0 slice, msg 1)` eliminates `b01`,
///   then `(acc, msg 2)` eliminates `b02`,
///   then `(acc, msg 3)` eliminates `b03`.
fn assert_positional_fold_order(
    steps: &[(Vec<DynIndex>, Vec<DynIndex>)],
    fixture: &BranchedGenericFixture,
    label: &str,
) {
    assert_eq!(
        steps.len(),
        5,
        "{label}: expected 5 pairwise steps (2 for 1->0, 3 for center 0), got {}",
        steps.len()
    );

    // Step 0: directed message 1 -> 0, first fold (node 1 slice with child 4 message).
    let (lhs0, rhs0) = &steps[0];
    assert!(
        lhs0.contains(&fixture.b01) && lhs0.contains(&fixture.b14) && lhs0.contains(&fixture.b15),
        "{label}: step 0 lhs must be node 1 slice carrying b01, b14, b15; got {lhs0:?}"
    );
    assert!(
        rhs0.contains(&fixture.b14) && !rhs0.contains(&fixture.b15),
        "{label}: step 0 rhs must be child 4 message carrying b14; got {rhs0:?}"
    );

    // Step 1: directed message 1 -> 0, second fold (acc with child 5 message).
    let (lhs1, rhs1) = &steps[1];
    assert!(
        lhs1.contains(&fixture.b01) && !lhs1.contains(&fixture.b14) && lhs1.contains(&fixture.b15),
        "{label}: step 1 lhs must have eliminated b14 and kept b01, b15; got {lhs1:?}"
    );
    assert!(
        rhs1.contains(&fixture.b15) && !rhs1.contains(&fixture.b14),
        "{label}: step 1 rhs must be child 5 message carrying b15; got {rhs1:?}"
    );

    // Step 2: center 0, first fold (center 0 slice with neighbor 1 message).
    let (lhs2, rhs2) = &steps[2];
    assert!(
        lhs2.contains(&fixture.b01) && lhs2.contains(&fixture.b02) && lhs2.contains(&fixture.b03),
        "{label}: step 2 lhs must be center 0 slice carrying b01, b02, b03; got {lhs2:?}"
    );
    assert!(
        rhs2.contains(&fixture.b01) && !rhs2.contains(&fixture.b02) && !rhs2.contains(&fixture.b03),
        "{label}: step 2 rhs must be neighbor 1 message carrying b01; got {rhs2:?}"
    );

    // Step 3: center 0, second fold (acc with neighbor 2 message).
    let (lhs3, rhs3) = &steps[3];
    assert!(
        !lhs3.contains(&fixture.b01) && lhs3.contains(&fixture.b02) && lhs3.contains(&fixture.b03),
        "{label}: step 3 lhs must have eliminated b01 and kept b02, b03; got {lhs3:?}"
    );
    assert!(
        rhs3.contains(&fixture.b02) && !rhs3.contains(&fixture.b01) && !rhs3.contains(&fixture.b03),
        "{label}: step 3 rhs must be neighbor 2 message carrying b02; got {rhs3:?}"
    );

    // Step 4: center 0, third fold (acc with neighbor 3 message).
    let (lhs4, rhs4) = &steps[4];
    assert!(
        !lhs4.contains(&fixture.b01) && !lhs4.contains(&fixture.b02) && lhs4.contains(&fixture.b03),
        "{label}: step 4 lhs must have eliminated b01, b02 and kept b03; got {lhs4:?}"
    );
    assert!(
        rhs4.contains(&fixture.b03) && !rhs4.contains(&fixture.b01) && !rhs4.contains(&fixture.b02),
        "{label}: step 4 rhs must be neighbor 3 message carrying b03; got {rhs4:?}"
    );
}

fn reference_values<T: CachedEvaluatorTestScalar>(
    tree: &TreeTN<IdxTensor, usize>,
    sites: &[DynIndex],
    flat: &[usize],
    shape: [usize; 2],
) -> Vec<T> {
    let dense = tree.contract_to_tensor().unwrap();
    let dense = dense.permute_indices(sites).unwrap();
    let n_sites = shape[0];
    let n_points = shape[1];
    let mut out = Vec::with_capacity(n_points);
    for p in 0..n_points {
        let mut sliced = dense.clone();
        for (s, idx) in sites.iter().enumerate() {
            let v = flat[p * n_sites + s];
            sliced = sliced
                .select_indices(std::slice::from_ref(idx), &[v])
                .unwrap();
        }
        let scalar = sliced.to_scalar().unwrap();
        out.push(T::from_parts(
            scalar.real(),
            if T::IS_COMPLEX { scalar.imag() } else { 0.0 },
        ));
    }
    out
}

fn assert_values_close<T: CachedEvaluatorTestScalar>(actual: &[T], expected: &[T], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        let a_any = (*a).into_any_scalar();
        let e_any = (*e).into_any_scalar();
        let dr = (a_any.real() - e_any.real()).abs();
        let di = (a_any.imag() - e_any.imag()).abs();
        let err = dr.hypot(di);
        assert!(
            err <= T::TOLERANCE,
            "{label}: point {i} mismatch: actual={a:?}, expected={e:?}, err={err} > tol={}",
            T::TOLERANCE
        );
    }
}

fn assert_generic_pairwise_fold_and_session<T: CachedEvaluatorTestScalar>(
    multi_site: bool,
    label: &str,
) {
    let fixture = branched_generic_fixture::<T>(multi_site);
    let expected =
        reference_values::<T>(&fixture.tree, &fixture.sites, &fixture.flat, fixture.shape);
    let points = ColMajorArrayRef::new(&fixture.flat, &fixture.shape).unwrap();

    // 1. Global route: must take generic path, fold pairwise in positional order, never call contract_nary with >2 operands.
    reset_generic_contraction_test_counts();
    let mut evaluator = TreeTNCachedEvaluator::new(
        &fixture.tree,
        &fixture.sites,
        CachedEvaluatorOptions {
            center: Some(0),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        !evaluator.raw_messages,
        "{label}: fixture must take the generic path, not raw_messages"
    );
    let global_out = evaluator
        .evaluate_batched_typed_with_parallelism::<T>(
            points,
            EvaluationHint::default(),
            Parallelism::Serial,
        )
        .unwrap();
    let global_counts = generic_contraction_test_counts();
    let global_steps = generic_contraction_test_steps();
    assert!(
        global_counts.pairwise_fold_calls >= 2,
        "{label}: expected >= 2 pairwise fold calls (directed message + center), got {global_counts:?}"
    );
    assert!(
        global_counts.pairwise_steps >= 5,
        "{label}: expected >= 5 pairwise steps (2 for node 1->0 + 3 for center 0), got {global_counts:?}"
    );
    assert_eq!(
        global_counts.max_contract_nary_arity, 2,
        "{label}: generic path must never pass >2 operands to contract_nary, got {global_counts:?}"
    );
    assert_eq!(
        global_counts.pairwise_session_steps, 0,
        "{label}: global route must not record session steps, got {global_counts:?}"
    );
    assert_positional_fold_order(&global_steps, &fixture, &format!("{label} (global)"));
    assert_values_close(&global_out, &expected, &format!("{label} (global)"));

    // 2. Explicit session route: every pairwise step must stay on-session in the same positional order.
    reset_generic_contraction_test_counts();
    let mut backend = CpuBackend::with_threads(1).unwrap();
    let mut session = Session::new(backend.engine_mut());
    let mut session_evaluator = TreeTNCachedEvaluator::new(
        &fixture.tree,
        &fixture.sites,
        CachedEvaluatorOptions {
            center: Some(0),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        !session_evaluator.raw_messages,
        "{label}: session fixture must take the generic path"
    );
    let session_out = session_evaluator
        .evaluate_batched_typed_on_session_with_parallelism::<T>(
            &mut session,
            points,
            EvaluationHint::default(),
            Parallelism::Serial,
        )
        .unwrap();
    let session_counts = generic_contraction_test_counts();
    let session_steps = generic_contraction_test_steps();
    assert_eq!(
        session_counts.pairwise_fold_calls, global_counts.pairwise_fold_calls,
        "{label}: session route fold count must match global route"
    );
    assert_eq!(
        session_counts.pairwise_steps, global_counts.pairwise_steps,
        "{label}: session route step count must match global route"
    );
    assert_eq!(
        session_counts.pairwise_session_steps, session_counts.pairwise_steps,
        "{label}: every pairwise step must stay on-session, got {session_counts:?}"
    );
    assert_eq!(
        session_counts.max_contract_nary_arity, 2,
        "{label}: session generic path must never pass >2 operands to contract_nary"
    );
    assert_positional_fold_order(&session_steps, &fixture, &format!("{label} (session)"));
    assert_values_close(&session_out, &expected, &format!("{label} (session)"));
}

fn assert_generic_fresh_thread_determinism<T: CachedEvaluatorTestScalar>(
    multi_site: bool,
    label: &'static str,
) {
    // Rebuild the fixture from raw deterministic data on every repetition and
    // inside every spawned thread so fresh DynIndex IDs and empty thread-local
    // plan caches are exercised (M3 open question 8 / 9).
    let eval_once = move || -> Vec<(u64, u64)> {
        let fixture = branched_generic_fixture::<T>(multi_site);
        reset_generic_contraction_test_counts();
        let points = ColMajorArrayRef::new(&fixture.flat, &fixture.shape).unwrap();
        let mut evaluator = TreeTNCachedEvaluator::new(
            &fixture.tree,
            &fixture.sites,
            CachedEvaluatorOptions {
                center: Some(0),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            !evaluator.raw_messages,
            "{label}: determinism fixture must take the generic path"
        );
        let out = evaluator
            .evaluate_batched_typed_with_parallelism::<T>(
                points,
                EvaluationHint::default(),
                Parallelism::Serial,
            )
            .unwrap();
        let counts = generic_contraction_test_counts();
        assert!(
            counts.pairwise_fold_calls >= 2 && counts.max_contract_nary_arity == 2,
            "{label}: determinism fixture must execute pairwise fold, got {counts:?}"
        );
        out.into_iter()
            .map(|v| scalar_bits(&v.into_any_scalar()))
            .collect()
    };

    let baseline = eval_once();
    let repeated = eval_once();
    assert_eq!(
        baseline, repeated,
        "{label}: repeated run must be bit-identical"
    );

    let handles: Vec<_> = (0..4).map(|_| std::thread::spawn(eval_once)).collect();
    for (idx, handle) in handles.into_iter().enumerate() {
        let bits = handle.join().unwrap();
        assert_eq!(
            baseline, bits,
            "{label}: fresh thread {idx} must be bit-identical to baseline"
        );
    }
}

#[test]
fn generic_pairwise_fold_multi_site_f64_values_and_session() {
    assert_generic_pairwise_fold_and_session::<f64>(true, "multi-site f64");
}

#[test]
fn generic_pairwise_fold_f32_values_and_session() {
    assert_generic_pairwise_fold_and_session::<f32>(false, "f32");
}

#[test]
fn generic_pairwise_fold_c32_values_and_session() {
    assert_generic_pairwise_fold_and_session::<Complex32>(false, "c32");
}

#[test]
fn generic_pairwise_fold_fresh_thread_determinism_multi_site_f64() {
    assert_generic_fresh_thread_determinism::<f64>(true, "multi-site f64");
}

#[test]
fn generic_pairwise_fold_fresh_thread_determinism_f32() {
    assert_generic_fresh_thread_determinism::<f32>(false, "f32");
}

#[test]
fn generic_pairwise_fold_fresh_thread_determinism_c32() {
    assert_generic_fresh_thread_determinism::<Complex32>(false, "c32");
}
