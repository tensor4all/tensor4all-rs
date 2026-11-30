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

/// Builds a 6-node branched tree where:
/// - node 0 (center) has 3 neighbors: 1, 2, 3 (so center contraction has 4 operands);
/// - node 1 has 2 children: 4, 5 (so directed message 1 -> 0 has 3 operands);
/// - if `multi_site` is true, node 0 carries 2 site indices (forcing the generic path even for `f64`).
fn branched_generic_fixture<T: CachedEvaluatorTestScalar>(
    multi_site: bool,
) -> (
    TreeTN<IdxTensor, usize>,
    Vec<DynIndex>,
    Vec<usize>,
    [usize; 2],
) {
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
    (tree, sites, flat, [n_sites, n_points])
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
        let a_any = a.clone().into_any_scalar();
        let e_any = e.clone().into_any_scalar();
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
    let (tree, sites, flat, shape) = branched_generic_fixture::<T>(multi_site);
    let expected = reference_values::<T>(&tree, &sites, &flat, shape);
    let points = ColMajorArrayRef::new(&flat, &shape).unwrap();

    // 1. Global route: must take generic path, fold pairwise, never call contract_nary with >2 operands.
    reset_generic_contraction_test_counts();
    let mut evaluator = TreeTNCachedEvaluator::new(
        &tree,
        &sites,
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
    assert_values_close(&global_out, &expected, &format!("{label} (global)"));

    // 2. Explicit session route: every pairwise step must stay on-session.
    reset_generic_contraction_test_counts();
    let mut backend = CpuBackend::with_threads(1).unwrap();
    let mut session = Session::new(backend.engine_mut());
    let mut session_evaluator = TreeTNCachedEvaluator::new(
        &tree,
        &sites,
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
    assert_values_close(&session_out, &expected, &format!("{label} (session)"));
}

fn assert_generic_fresh_thread_determinism<T: CachedEvaluatorTestScalar>(
    multi_site: bool,
    label: &'static str,
) {
    let (tree, sites, flat, shape) = branched_generic_fixture::<T>(multi_site);

    let eval_once = move |tree: &TreeTN<IdxTensor, usize>,
                          sites: &[DynIndex],
                          flat: &[usize]|
          -> Vec<(u64, u64)> {
        reset_generic_contraction_test_counts();
        let points = ColMajorArrayRef::new(flat, &shape).unwrap();
        let mut evaluator = TreeTNCachedEvaluator::new(
            tree,
            sites,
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

    let baseline = eval_once(&tree, &sites, &flat);
    let repeated = eval_once(&tree, &sites, &flat);
    assert_eq!(
        baseline, repeated,
        "{label}: repeated run must be bit-identical"
    );

    let handles: Vec<_> = (0..4)
        .map(|_| {
            let tree = tree.clone();
            let sites = sites.clone();
            let flat = flat.clone();
            std::thread::spawn(move || eval_once(&tree, &sites, &flat))
        })
        .collect();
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
