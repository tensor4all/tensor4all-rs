use super::*;
use crate::index::DefaultIndex as Index;
use crate::{
    Canonical, FactorizeOptions, SingularValueMeasure, SvdTruncationPolicy, ThresholdScale,
    TruncationRule,
};
use num_complex::Complex64;
use tenferro::Tensor as NativeTensor;

#[test]
fn compute_retained_rank_handles_edge_cases() {
    let per_value = SvdTruncationPolicy::new(1.0e-6);
    assert_eq!(compute_retained_rank(&[], &per_value), 1);
    assert_eq!(compute_retained_rank(&[0.0, 0.0], &per_value), 1);
    assert_eq!(compute_retained_rank(&[5.0, 1.0e-9], &per_value), 1);
    assert_eq!(
        compute_retained_rank(&[5.0, 1.0], &SvdTruncationPolicy::new(1.0e-12)),
        2
    );
}

#[test]
fn compute_retained_rank_supports_all_policy_axes() {
    let absolute_per_value = SvdTruncationPolicy::new(1.5).with_absolute();
    assert_eq!(compute_retained_rank(&[5.0, 1.0], &absolute_per_value), 1);

    let relative_squared_tail = SvdTruncationPolicy::new(0.05)
        .with_squared_values()
        .with_discarded_tail_sum();
    assert_eq!(
        compute_retained_rank(&[10.0, 1.0, 0.1], &relative_squared_tail),
        1
    );

    let absolute_squared_tail = SvdTruncationPolicy::new(0.02)
        .with_absolute()
        .with_squared_values()
        .with_discarded_tail_sum();
    assert_eq!(
        compute_retained_rank(&[1.0, 0.1, 0.1], &absolute_squared_tail),
        2
    );
}

#[test]
fn singular_values_from_native_accepts_real_and_complex_dense() {
    let dense = NativeTensor::from_vec_col_major(vec![2], vec![3.0_f64, 1.5]).unwrap();
    assert_eq!(singular_values_from_native(&dense).unwrap(), vec![3.0, 1.5]);

    let complex = NativeTensor::from_vec_col_major(
        vec![2],
        vec![Complex64::new(1.0, 2.0), Complex64::new(0.5, -4.0)],
    )
    .unwrap();
    assert_eq!(
        singular_values_from_native(&complex).unwrap(),
        vec![1.0, 0.5]
    );
}

#[test]
fn set_default_svd_truncation_policy_rejects_invalid_values() {
    let original = default_svd_truncation_policy();
    assert!(set_default_svd_truncation_policy(SvdTruncationPolicy::new(f64::NAN)).is_err());
    assert!(set_default_svd_truncation_policy(SvdTruncationPolicy::new(-1.0)).is_err());
    assert!(set_default_svd_truncation_policy(SvdTruncationPolicy::new(f64::INFINITY)).is_err());
    set_default_svd_truncation_policy(original).unwrap();
}

#[test]
fn svd_options_accessors_roundtrip() {
    let by_policy = SvdOptions::new().with_policy(
        SvdTruncationPolicy::new(1.0e-5)
            .with_absolute()
            .with_squared_values()
            .with_discarded_tail_sum(),
    );
    assert_eq!(
        by_policy.policy,
        Some(SvdTruncationPolicy {
            threshold: 1.0e-5,
            scale: ThresholdScale::Absolute,
            measure: SingularValueMeasure::SquaredValue,
            rule: TruncationRule::DiscardedTailSum,
        })
    );
    assert_eq!(by_policy.max_bond_dim, None);

    let by_rank = SvdOptions::new().with_max_bond_dim(7);
    assert_eq!(by_rank.policy, None);
    assert_eq!(by_rank.max_bond_dim, Some(7));
}

#[test]
fn singular_values_from_native_reads_narrow_real_parts_and_rejects_integers() {
    // A narrow real payload widens per value for the rank decision only.
    let tensor = NativeTensor::from_vec_col_major(vec![2], vec![1.0_f32, 2.0]).unwrap();
    assert_eq!(
        singular_values_from_native(&tensor).unwrap(),
        vec![1.0, 2.0]
    );

    let narrow_complex = NativeTensor::from_vec_col_major(
        vec![2],
        vec![
            num_complex::Complex32::new(1.0, 5.0),
            num_complex::Complex32::new(2.0, -5.0),
        ],
    )
    .unwrap();
    assert_eq!(
        singular_values_from_native(&narrow_complex).unwrap(),
        vec![1.0, 2.0]
    );

    let integer = NativeTensor::from_vec_col_major(vec![2], vec![1_i32, 2]).unwrap();
    let err = singular_values_from_native(&integer).unwrap_err();
    assert!(err
        .to_string()
        .contains("unsupported singular-value scalar type"));
}

#[test]
fn svd_with_max_bond_dim_truncates_native_outputs() {
    let i = Index::new_dyn(2);
    let j = Index::new_dyn(2);
    let tensor =
        IdxTensor::from_dense(vec![i.clone(), j.clone()], vec![3.0, 0.0, 0.0, 1.0]).unwrap();

    let (u, s, v) = svd_with::<f64>(
        &tensor,
        std::slice::from_ref(&i),
        &SvdOptions::new().with_max_bond_dim(1),
    )
    .unwrap();

    assert_eq!(u.indices.last().unwrap().dim, 1);
    assert_eq!(s.indices[0].dim, 1);
    assert_eq!(s.indices[1].dim, 1);
    assert_eq!(v.indices.last().unwrap().dim, 1);
}

#[test]
fn svd_with_invalid_rtol_is_rejected_before_linalg() {
    let i = Index::new_dyn(2);
    let j = Index::new_dyn(2);
    let tensor = IdxTensor::from_dense(vec![i.clone(), j.clone()], vec![0.0; 4]).unwrap();

    let nan = svd_with::<f64>(
        &tensor,
        std::slice::from_ref(&i),
        &SvdOptions::new().with_policy(SvdTruncationPolicy::new(f64::NAN)),
    );
    assert!(matches!(nan, Err(SvdError::InvalidThreshold(v)) if v.is_nan()));

    let negative = svd_with::<f64>(
        &tensor,
        std::slice::from_ref(&i),
        &SvdOptions::new().with_policy(SvdTruncationPolicy::new(-1.0)),
    );
    assert!(matches!(negative, Err(SvdError::InvalidThreshold(v)) if v == -1.0));
}

#[test]
fn svd_with_rejects_zero_max_bond_dim_and_infinite_thresholds() {
    let i = Index::new_dyn(3);
    let j = Index::new_dyn(3);
    let tensor = IdxTensor::from_dense(
        vec![i.clone(), j.clone()],
        (0..9).map(|x| x as f64).collect(),
    )
    .unwrap();

    // `max_bond_dim == 0` is a typed validation error, never a silent clamp to
    // rank one.
    assert!(matches!(
        svd_with::<f64>(
            &tensor,
            std::slice::from_ref(&i),
            &SvdOptions::new().with_max_bond_dim(0),
        ),
        Err(SvdError::InvalidMaxBondDim)
    ));

    // Positive/negative infinity and NaN thresholds are rejected before any
    // truncation decision.
    for threshold in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
        assert!(
            matches!(
                svd_with::<f64>(
                    &tensor,
                    std::slice::from_ref(&i),
                    &SvdOptions::new().with_policy(SvdTruncationPolicy::new(threshold)),
                ),
                Err(SvdError::InvalidThreshold(_))
            ),
            "svd_with must reject threshold {threshold}"
        );
    }
}

#[test]
fn svd_with_in_matches_host_path_on_explicit_cpu_context() {
    use std::sync::Arc;

    use tensor4all_tensorbackend::CpuBackend;
    use tensor4all_tensorbackend::CpuExecutionContext;

    use crate::ExecutionContext;

    let context = ExecutionContext::Cpu(Arc::new(CpuExecutionContext::from_backend(
        CpuBackend::new(),
    )));
    let i = DynIndex::new_dyn(4);
    let j = DynIndex::new_dyn(4);
    let mut data = vec![0.0_f64; 16];
    data[0] = 1.0;
    data[5] = 0.5;
    let tensor = IdxTensor::from_dense_in(&context, vec![i.clone(), j.clone()], data).unwrap();

    let options = SvdOptions::new().with_policy(SvdTruncationPolicy::new(1e-10));
    let (u_in, s_in, _v_in) =
        svd_with_in::<f64>(&tensor, std::slice::from_ref(&i), &options, &context).unwrap();
    let (u, s, _v) = svd_with::<f64>(&tensor, std::slice::from_ref(&i), &options).unwrap();

    assert_eq!(s_in.dims(), s.dims());
    assert_eq!(u_in.dims(), u.dims());
    u_in.validate_context(&context).unwrap();
    s_in.validate_context(&context).unwrap();
}

fn complex_matrix(rows: &DynIndex, cols: &DynIndex) -> IdxTensor {
    let len = rows.dim() * cols.dim();
    IdxTensor::from_dense(
        vec![rows.clone(), cols.clone()],
        (0..len)
            .map(|i| Complex64::new(i as f64 - 2.5, 0.5 * i as f64 - 1.0))
            .collect::<Vec<_>>(),
    )
    .unwrap()
}

/// `svd_for_factorize` gives `S` the factors' dtype, so `factorize` never
/// contracts a real `S` with a complex factor: that mixed-dtype pair takes the
/// einsum path that compiles a program per call (#890).
#[test]
fn svd_for_factorize_gives_s_the_factors_dtype() {
    let (rows, cols) = (Index::new_dyn(3), Index::new_dyn(4));
    let complex = complex_matrix(&rows, &cols);
    let result =
        svd_for_factorize(&complex, std::slice::from_ref(&rows), &SvdOptions::new()).unwrap();
    assert!(result.vh.is_complex());
    assert!(result.s.is_complex());

    let real = IdxTensor::from_dense(
        vec![rows.clone(), cols],
        (0..12).map(|i| i as f64 - 5.0).collect::<Vec<_>>(),
    )
    .unwrap();
    let result = svd_for_factorize(&real, &[rows], &SvdOptions::new()).unwrap();
    assert!(!result.s.is_complex());
}

/// With the complex `S`, both canonical forms still reconstruct the input.
#[test]
fn factorize_svd_reconstructs_complex_input_in_both_canonical_forms() {
    let (rows, cols) = (Index::new_dyn(3), Index::new_dyn(4));
    let complex = complex_matrix(&rows, &cols);
    for canonical in [Canonical::Left, Canonical::Right] {
        let options = FactorizeOptions {
            canonical,
            ..FactorizeOptions::svd()
        };
        let result = crate::factorize(&complex, std::slice::from_ref(&rows), &options).unwrap();
        let reconstructed = crate::contract_pair(&result.left, &result.right).unwrap();
        let error = reconstructed.sub(&complex).unwrap().norm().unwrap();
        assert!(
            error <= 1e-12 * complex.norm().unwrap(),
            "{canonical:?}: reconstruction error {error:e}"
        );
    }
}

/// The session SVD body is also a direct entry inside the crate; it must refuse a tracked operand
/// before reading its host payload, exactly as the public factorize session entry does.
#[test]
fn svd_for_factorize_on_session_refuses_a_tracked_operand() {
    use tensor4all_tensorbackend::CpuExecutionContext;

    let context = CpuExecutionContext::from_backend(
        tensor4all_tensorbackend::CpuBackend::with_threads(1).expect("1T CPU backend"),
    );
    let (rows, cols) = (Index::new_dyn(2), Index::new_dyn(2));
    let tracked = IdxTensor::from_dense(vec![rows.clone(), cols], vec![1.0_f64, 2.0, 3.0, 4.0])
        .unwrap()
        .enable_grad()
        .expect("tracked operand");
    let error = match context.with_concrete_session(|session| {
        svd_for_factorize_on_session::<f64>(
            session,
            &tracked,
            std::slice::from_ref(&rows),
            &SvdOptions::new(),
        )
    }) {
        Ok(Err(error)) => error,
        Ok(Ok(_)) => panic!("a tracked operand must be refused"),
        Err(error) => panic!("the session entry failed: {error:?}"),
    };
    match error {
        SvdError::UnsupportedStorage(message) => {
            assert!(message.contains("tracked"), "{message}");
        }
        other => panic!("expected an unsupported-storage refusal, got {other:?}"),
    }
    assert!(
        tracked.tracks_grad(),
        "the refusal must not detach the graph"
    );
}

#[test]
fn descending_order_is_none_for_ordered_values_and_sorts_the_rest() {
    assert_eq!(descending_order(&[]), None);
    assert_eq!(descending_order(&[3.0, 3.0, 1.0, 0.0]), None);
    assert_eq!(descending_order(&[0.5, 0.0, 1.0e-3]), Some(vec![0, 2, 1]));
    // Ties keep their backend order.
    assert_eq!(
        descending_order(&[0.0, 2.0, 1.0, 2.0]),
        Some(vec![1, 3, 2, 0])
    );
}

/// The #1028 input: a 128 x 128 complex matrix with three nonzero entries, whose only nonzero
/// singular values are 0.5968 and 6.3e-4. t4a-faer 0.25.0/0.25.1 return 6.3e-4 after a run of
/// zeros (tensor4all/faer#82).
fn unsorted_spectrum_matrix() -> (DynIndex, DynIndex, IdxTensor) {
    let n = 128;
    let entries = [
        (41, 80, -1.3368711811580607e-64, 3.48452997681476e-64),
        (67, 80, -5.871970588424443e-1, -1.065196368760547e-1),
        (5, 112, -2.8153454475366503e-4, 5.652970997533713e-4),
    ];
    let mut data = vec![Complex64::new(0.0, 0.0); n * n];
    for (row, col, re, im) in entries {
        data[row + n * col] = Complex64::new(re, im);
    }
    let (rows, cols) = (Index::new_dyn(n), Index::new_dyn(n));
    let tensor = IdxTensor::from_dense(vec![rows.clone(), cols.clone()], data).unwrap();
    (rows, cols, tensor)
}

fn unsorted_spectrum_policies() -> [SvdOptions; 2] {
    [
        SvdOptions::new(),
        SvdOptions::new().with_policy(
            SvdTruncationPolicy::new(1.0e-12)
                .with_squared_values()
                .with_discarded_tail_sum(),
        ),
    ]
}

/// Regression for #1028: the truncation keeps the two largest singular values and their vectors,
/// whatever order the backend returns them in.
#[test]
fn svd_with_keeps_a_larger_value_that_follows_a_smaller_one() {
    let (rows, _, tensor) = unsorted_spectrum_matrix();
    for options in unsorted_spectrum_policies() {
        let (u, s, v) =
            svd_with::<Complex64>(&tensor, std::slice::from_ref(&rows), &options).unwrap();
        assert_eq!(s.dims()[0], 2, "{options:?}");
        let vh = v.conj().permute(&[1, 0]).unwrap();
        let back = crate::contract(&[&u, &s, &vh]).unwrap();
        let error = back.sub(&tensor).unwrap().norm().unwrap();
        assert!(
            error <= 1e-12 * tensor.norm().unwrap(),
            "{options:?}: reconstruction error {error:e}"
        );
    }
}

/// The truncation cases of the #1028 input with their correct rank. The untruncated case keeps every
/// value, so it checks that the factors are reordered even when no value is dropped.
fn unsorted_spectrum_cases() -> Vec<(SvdOptions, usize)> {
    let [default, tail] = unsorted_spectrum_policies();
    vec![(default, 2), (tail, 2), (SvdOptions::full_rank(), 128)]
}

/// `result` holds the nonincreasing singular values in its `S` factor and reconstructs `tensor`.
fn assert_sorted_factorization(result: &SvdFactorizeResult, tensor: &IdxTensor, rank: usize) {
    assert_eq!(result.rank, rank);
    let s_dense: Vec<Complex64> = result.s.to_vec().unwrap();
    let diagonal: Vec<f64> = (0..rank).map(|p| s_dense[p * (rank + 1)].re).collect();
    assert_eq!(diagonal, result.singular_values, "rank {rank}");
    assert!(
        diagonal.windows(2).all(|pair| pair[0] >= pair[1]),
        "rank {rank}: S is not nonincreasing"
    );
    // `V^H` shares the bond leg with `U`; move it onto the `sim` leg of `S` to contract.
    let vh = result
        .vh
        .replaceind(&result.bond_index, &result.s.indices[1])
        .unwrap();
    let back = crate::contract(&[&result.u, &result.s, &vh]).unwrap();
    let error = back.sub(tensor).unwrap().norm().unwrap();
    assert!(
        error <= 1e-12 * tensor.norm().unwrap(),
        "rank {rank}: reconstruction error {error:e}"
    );
}

/// Regression for #1028 on the eager factorization route.
#[test]
fn svd_for_factorize_orders_an_unsorted_spectrum() {
    let (rows, _, tensor) = unsorted_spectrum_matrix();
    for (options, rank) in unsorted_spectrum_cases() {
        let result = svd_for_factorize(&tensor, std::slice::from_ref(&rows), &options).unwrap();
        assert_sorted_factorization(&result, &tensor, rank);
    }
}

/// Regression for #1028 on the explicit-session factorization route.
#[test]
fn svd_for_factorize_on_session_orders_an_unsorted_spectrum() {
    use tensor4all_tensorbackend::CpuExecutionContext;

    let context = CpuExecutionContext::from_backend(
        tensor4all_tensorbackend::CpuBackend::with_threads(1).expect("1T CPU backend"),
    );
    let (rows, _, tensor) = unsorted_spectrum_matrix();
    for (options, rank) in unsorted_spectrum_cases() {
        let result = context
            .with_concrete_session(|session| {
                svd_for_factorize_on_session::<Complex64>(
                    session,
                    &tensor,
                    std::slice::from_ref(&rows),
                    &options,
                )
            })
            .unwrap()
            .unwrap();
        assert_sorted_factorization(&result, &tensor, rank);
    }
}

/// The caller-chosen rank keeps the leading directions and rejects an impossible rank.
#[test]
fn svd_for_factorize_with_rank_on_session_keeps_the_prefix_and_validates_the_rank() {
    use tensor4all_tensorbackend::CpuExecutionContext;

    let context = CpuExecutionContext::from_backend(
        tensor4all_tensorbackend::CpuBackend::with_threads(1).expect("1T CPU backend"),
    );
    let (rows, _, tensor) = unsorted_spectrum_matrix();
    let left = std::slice::from_ref(&rows);
    let full = context
        .with_concrete_session(|session| {
            svd_for_factorize_on_session::<Complex64>(
                session,
                &tensor,
                left,
                &SvdOptions::full_rank(),
            )
        })
        .unwrap()
        .unwrap();
    let kept = 1;
    let truncated = context
        .with_concrete_session(|session| {
            svd_for_factorize_with_rank_on_session::<Complex64>(session, &tensor, left, |s, k| {
                assert_eq!(s, full.singular_values.as_slice());
                assert_eq!(k, full.rank);
                Ok(kept)
            })
        })
        .unwrap()
        .unwrap();
    assert_eq!(truncated.rank, kept);
    assert_eq!(truncated.singular_values, full.singular_values[..kept]);

    for bad in [0, full.rank + 1] {
        let error = context
            .with_concrete_session(|session| {
                svd_for_factorize_with_rank_on_session::<Complex64>(
                    session,
                    &tensor,
                    left,
                    |_, _| Ok(bad),
                )
            })
            .unwrap()
            .err()
            .expect("an out-of-range rank is refused");
        assert!(matches!(error, SvdError::ComputationError(_)));
    }
}

/// Calls of the Householder truncated-SVD route that `body` makes on this thread.
fn householder_route_calls(body: impl FnOnce()) -> usize {
    use super::householder_truncated_svd::HOUSEHOLDER_ROUTE_CALLS;

    let before = HOUSEHOLDER_ROUTE_CALLS.with(std::cell::Cell::get);
    body();
    HOUSEHOLDER_ROUTE_CALLS.with(std::cell::Cell::get) - before
}

/// A `rows x cols` operand with distinct singular values, of the scalar type `make` builds.
fn rectangular_operand<T: TensorElement>(
    rows: &DynIndex,
    cols: &DynIndex,
    make: impl Fn(f64, f64) -> T,
) -> IdxTensor {
    let len = rows.dim() * cols.dim();
    let data: Vec<T> = (0..len)
        .map(|i| {
            let x = i as f64;
            make(
                (0.37 * x + 0.07 * x * x).sin() + 0.01 * x,
                (0.53 * x + 0.05 * x * x).cos(),
            )
        })
        .collect();
    IdxTensor::from_dense(vec![rows.clone(), cols.clone()], data).unwrap()
}

/// The nonincreasing singular values of the matrix `tensor`, from a thin SVD on the explicit session:
/// the reference the Householder route must reproduce. A matrix and its transpose share them, so
/// the unfolding side does not matter.
fn thin_svd_singular_values(tensor: &IdxTensor) -> Vec<f64> {
    use tensor4all_tensorbackend::CpuExecutionContext;

    let context = CpuExecutionContext::from_backend(
        tensor4all_tensorbackend::CpuBackend::with_threads(1).expect("1T CPU backend"),
    );
    let shape = tensor.dims();
    let matrix = if tensor.is_complex() {
        NativeTensor::from_vec_col_major(shape, tensor.to_vec::<Complex64>().unwrap())
    } else {
        NativeTensor::from_vec_col_major(shape, tensor.to_vec::<f64>().unwrap())
    }
    .unwrap();
    let (_, s, _) = context
        .with_concrete_session(|session| session.svd(&matrix))
        .unwrap()
        .unwrap();
    let mut values = s.as_slice::<f64>().unwrap().to_vec();
    values.sort_by(|a, b| b.total_cmp(a));
    values
}

/// The `rank`-truncated factorization keeps the leading thin-SVD singular values of `tensor`, and
/// at full rank reconstructs it.
fn assert_truncated_factorization(result: &SvdFactorizeResult, tensor: &IdxTensor, rank: usize) {
    let reference = thin_svd_singular_values(tensor);
    assert_eq!(result.rank, rank);
    assert_eq!(result.singular_values.len(), rank);
    for (value, expected) in result.singular_values.iter().zip(&reference) {
        assert!(
            (value - expected).abs() <= 1e-12 * reference[0],
            "singular value {value} vs {expected}"
        );
    }
    if rank == reference.len() {
        // `V^H` shares the bond leg with `U`; move it onto the `sim` leg of `S` to contract.
        let vh = result
            .vh
            .replaceind(&result.bond_index, &result.s.indices[1])
            .unwrap();
        let back = crate::contract(&[&result.u, &result.s, &vh]).unwrap();
        let error = back.sub(tensor).unwrap().norm().unwrap();
        assert!(
            error <= 1e-12 * tensor.norm().unwrap(),
            "reconstruction error {error:e}"
        );
    }
}

/// #1830: the explicit-session factorization of a tall or wide `f64`/`Complex64` operand past the
/// aspect ratio takes the Householder route, truncated or not.
#[test]
fn svd_for_factorize_on_session_takes_the_householder_route_past_the_aspect_ratio() {
    use tensor4all_tensorbackend::CpuExecutionContext;

    let context = CpuExecutionContext::from_backend(
        tensor4all_tensorbackend::CpuBackend::with_threads(1).expect("1T CPU backend"),
    );
    let (short, long) = (Index::new_dyn(64), Index::new_dyn(128));
    let operands = [
        rectangular_operand(&long, &short, |re, _| re),
        rectangular_operand(&long, &short, Complex64::new),
    ];
    for tensor in &operands {
        for rows in [&long, &short] {
            for (options, rank) in [
                (SvdOptions::new().with_max_bond_dim(16), 16),
                (SvdOptions::full_rank(), 64),
            ] {
                let mut result = None;
                let calls = householder_route_calls(|| {
                    result = Some(
                        context
                            .with_concrete_session(|session| {
                                if tensor.is_complex() {
                                    svd_for_factorize_on_session::<Complex64>(
                                        session,
                                        tensor,
                                        std::slice::from_ref(rows),
                                        &options,
                                    )
                                } else {
                                    svd_for_factorize_on_session::<f64>(
                                        session,
                                        tensor,
                                        std::slice::from_ref(rows),
                                        &options,
                                    )
                                }
                            })
                            .unwrap()
                            .unwrap(),
                    );
                });
                assert_eq!(calls, 1, "rows {}", rows.dim());
                assert_truncated_factorization(&result.unwrap(), tensor, rank);
            }
        }
    }
}

/// The eager routes of one operand type: each call on a tall or wide operand past the aspect ratio
/// takes the Householder route once, with or without a caller context.
fn assert_eager_householder_route<T: TensorElement>(make: impl Fn(f64, f64) -> T + Copy) {
    use std::sync::Arc;

    use tensor4all_tensorbackend::{CpuBackend, CpuExecutionContext};

    use crate::ExecutionContext;

    let context = ExecutionContext::Cpu(Arc::new(CpuExecutionContext::from_backend(
        CpuBackend::new(),
    )));
    let (short, long) = (Index::new_dyn(64), Index::new_dyn(128));
    let tensor = rectangular_operand(&long, &short, make);
    let scoped = IdxTensor::from_dense_in(
        &context,
        tensor.indices.clone(),
        tensor.to_vec::<T>().unwrap(),
    )
    .unwrap();
    let options = SvdOptions::new().with_max_bond_dim(16);
    for rows in [&long, &short] {
        let left = std::slice::from_ref(rows);
        let case = format!("rows {}", rows.dim());

        let mut result = None;
        let calls = householder_route_calls(|| {
            result = Some(svd_for_factorize(&tensor, left, &options).unwrap());
        });
        assert_eq!(calls, 1, "svd_for_factorize, {case}");
        assert_truncated_factorization(&result.unwrap(), &tensor, 16);

        let mut result = None;
        let calls = householder_route_calls(|| {
            result = Some(svd_for_factorize_in(&scoped, left, &options, &context).unwrap());
        });
        assert_eq!(calls, 1, "svd_for_factorize_in, {case}");
        let result = result.unwrap();
        result.u.validate_context(&context).unwrap();
        result.vh.validate_context(&context).unwrap();
        assert_eq!(result.rank, 16, "{case}");

        let calls = householder_route_calls(|| {
            let (u, s, v) = svd_with::<T>(&tensor, left, &SvdOptions::full_rank()).unwrap();
            let vh = v.conj().permute(&[1, 0]).unwrap();
            let back = crate::contract(&[&u, &s, &vh]).unwrap();
            let error = back.sub(&tensor).unwrap().norm().unwrap();
            assert!(error <= 1e-12 * tensor.norm().unwrap(), "{case}: {error:e}");
        });
        assert_eq!(calls, 1, "svd_with, {case}");

        let calls = householder_route_calls(|| {
            let (u, s, v) =
                svd_with_in::<T>(&scoped, left, &SvdOptions::full_rank(), &context).unwrap();
            u.validate_context(&context).unwrap();
            v.validate_context(&context).unwrap();
            let vh = v.conj().permute(&[1, 0]).unwrap();
            let back = crate::contract(&[&u, &s, &vh]).unwrap();
            let error = back.sub(&scoped).unwrap().norm().unwrap();
            assert!(error <= 1e-12 * scoped.norm().unwrap(), "{case}: {error:e}");
        });
        assert_eq!(calls, 1, "svd_with_in, {case}");
    }
}

/// #1830 on the eager routes, `f64`.
#[test]
fn eager_svd_takes_the_householder_route_past_the_aspect_ratio_f64() {
    assert_eager_householder_route(|re, _| re);
}

/// #1830 on the eager routes, `Complex64`.
#[test]
fn eager_svd_takes_the_householder_route_past_the_aspect_ratio_c64() {
    assert_eager_householder_route(Complex64::new);
}

/// Every other operand keeps the thin SVD: a short side below 64 (`63 x 126`), a square-enough
/// shape at `short >= 64` (`121 x 66`, `121 / 66 == 11 / 6`), a narrow dtype, and a
/// gradient-tracking operand, whose graph the Householder route would drop.
#[test]
fn svd_keeps_the_thin_route_off_the_householder_domain() {
    use tensor4all_tensorbackend::CpuExecutionContext;

    let context = CpuExecutionContext::from_backend(
        tensor4all_tensorbackend::CpuBackend::with_threads(1).expect("1T CPU backend"),
    );
    let options = SvdOptions::new().with_max_bond_dim(16);
    let (sixty_six, at_ratio, past_ratio) =
        (Index::new_dyn(66), Index::new_dyn(121), Index::new_dyn(122));

    let boundary = rectangular_operand(&at_ratio, &sixty_six, |re, _| re);
    let calls = householder_route_calls(|| {
        svd_for_factorize(&boundary, std::slice::from_ref(&at_ratio), &options).unwrap();
        context
            .with_concrete_session(|session| {
                svd_for_factorize_on_session::<f64>(
                    session,
                    &boundary,
                    std::slice::from_ref(&at_ratio),
                    &options,
                )
            })
            .unwrap()
            .unwrap();
    });
    assert_eq!(calls, 0, "121 x 66 is inside the 11/6 aspect ratio");
    let past = rectangular_operand(&past_ratio, &sixty_six, |re, _| re);
    let calls = householder_route_calls(|| {
        svd_for_factorize(&past, std::slice::from_ref(&past_ratio), &options).unwrap();
    });
    assert_eq!(calls, 1, "122 x 66 is past the 11/6 aspect ratio");

    let narrow = rectangular_operand(&past_ratio, &sixty_six, |re, _| re as f32);
    let mut result = None;
    let calls = householder_route_calls(|| {
        svd_for_factorize(&narrow, std::slice::from_ref(&past_ratio), &options).unwrap();
        result = Some(
            context
                .with_concrete_session(|session| {
                    svd_for_factorize_on_session::<f32>(
                        session,
                        &narrow,
                        std::slice::from_ref(&past_ratio),
                        &options,
                    )
                })
                .unwrap()
                .unwrap(),
        );
    });
    assert_eq!(calls, 0, "f32 keeps the thin SVD");
    assert_eq!(result.unwrap().rank, 16);

    let narrow_complex = rectangular_operand(&past_ratio, &sixty_six, |re, im| {
        Complex32::new(re as f32, im as f32)
    });
    let mut result = None;
    let calls = householder_route_calls(|| {
        svd_for_factorize(&narrow_complex, std::slice::from_ref(&past_ratio), &options).unwrap();
        result = Some(
            context
                .with_concrete_session(|session| {
                    svd_for_factorize_on_session::<Complex32>(
                        session,
                        &narrow_complex,
                        std::slice::from_ref(&past_ratio),
                        &options,
                    )
                })
                .unwrap()
                .unwrap(),
        );
    });
    assert_eq!(calls, 0, "Complex32 keeps the thin SVD");
    assert_eq!(result.unwrap().rank, 16);

    // Invalid truncation options surface their typed errors through the eager Householder route.
    let zero_cap = SvdOptions::new().with_max_bond_dim(0);
    let calls = householder_route_calls(|| {
        let err = svd_for_factorize(&past, std::slice::from_ref(&past_ratio), &zero_cap)
            .err()
            .expect("max_bond_dim(0) must fail");
        assert!(matches!(err, SvdError::InvalidMaxBondDim), "{err:?}");
        let err = svd_with::<f64>(&past, std::slice::from_ref(&past_ratio), &zero_cap)
            .expect_err("max_bond_dim(0) must fail");
        assert!(matches!(err, SvdError::InvalidMaxBondDim), "{err:?}");
    });
    assert_eq!(
        calls, 2,
        "invalid options enter and propagate out of the Householder route"
    );

    let bad_threshold = SvdOptions::new().with_policy(SvdTruncationPolicy::new(-1.0));
    let calls = householder_route_calls(|| {
        let err = svd_for_factorize(&past, std::slice::from_ref(&past_ratio), &bad_threshold)
            .err()
            .expect("negative threshold must fail");
        assert!(matches!(err, SvdError::InvalidThreshold(_)), "{err:?}");
    });
    assert_eq!(
        calls, 1,
        "negative threshold propagates out of the Householder route"
    );

    let tracked = rectangular_operand(&past_ratio, &sixty_six, |re, _| re)
        .enable_grad()
        .expect("tracked operand");
    let calls = householder_route_calls(|| {
        let result =
            svd_for_factorize(&tracked, std::slice::from_ref(&past_ratio), &options).unwrap();
        assert!(result.u.tracks_grad(), "the thin route keeps the graph");
    });
    assert_eq!(calls, 0, "a tracked operand keeps the thin SVD");
}

#[test]
fn svd_selects_thin_below_64_and_householder_from_64_on_short_side() {
    use tensor4all_tensorbackend::CpuExecutionContext;

    let context = CpuExecutionContext::from_backend(
        tensor4all_tensorbackend::CpuBackend::with_threads(1).expect("1T CPU backend"),
    );
    let options = SvdOptions::new().with_max_bond_dim(16);

    for (short_dim, expected_calls) in [(32usize, 0usize), (63, 0), (64, 1)] {
        let short = Index::new_dyn(short_dim);
        let long = Index::new_dyn(2 * short_dim);
        let real = rectangular_operand(&long, &short, |re, _| re);
        let complex = rectangular_operand(&long, &short, Complex64::new);

        for rows in [&long, &short] {
            let left = std::slice::from_ref(rows);
            let orient = if rows.dim() > short_dim {
                "tall"
            } else {
                "wide"
            };

            let calls = householder_route_calls(|| {
                let res = svd_for_factorize(&real, left, &options).unwrap();
                assert_eq!(res.rank, 16);
            });
            assert_eq!(
                calls, expected_calls,
                "f64 eager {orient} short={short_dim}"
            );

            let calls = householder_route_calls(|| {
                let (_, s, _) = svd_with::<f64>(&real, left, &options).unwrap();
                assert_eq!(s.dims()[0], 16);
            });
            assert_eq!(
                calls, expected_calls,
                "f64 svd_with {orient} short={short_dim}"
            );

            let calls = householder_route_calls(|| {
                context
                    .with_concrete_session(|session| {
                        svd_for_factorize_on_session::<f64>(session, &real, left, &options)
                    })
                    .unwrap()
                    .unwrap();
            });
            assert_eq!(
                calls, expected_calls,
                "f64 session {orient} short={short_dim}"
            );

            let calls = householder_route_calls(|| {
                let res = svd_for_factorize(&complex, left, &options).unwrap();
                assert_eq!(res.rank, 16);
            });
            assert_eq!(
                calls, expected_calls,
                "c64 eager {orient} short={short_dim}"
            );

            let calls = householder_route_calls(|| {
                let (_, s, _) = svd_with::<Complex64>(&complex, left, &options).unwrap();
                assert_eq!(s.dims()[0], 16);
            });
            assert_eq!(
                calls, expected_calls,
                "c64 svd_with {orient} short={short_dim}"
            );

            let calls = householder_route_calls(|| {
                context
                    .with_concrete_session(|session| {
                        svd_for_factorize_on_session::<Complex64>(session, &complex, left, &options)
                    })
                    .unwrap()
                    .unwrap();
            });
            assert_eq!(
                calls, expected_calls,
                "c64 session {orient} short={short_dim}"
            );
        }
    }
}

/// #1028 on the Householder route: the tall operand stacks the unsorted-spectrum matrix on zero
/// rows, so its singular values are those of the #1028 input.
#[test]
fn householder_route_orders_an_unsorted_spectrum() {
    use tensor4all_tensorbackend::CpuExecutionContext;

    let (_, cols, square) = unsorted_spectrum_matrix();
    let rows = Index::new_dyn(2 * cols.dim());
    let mut data = vec![Complex64::new(0.0, 0.0); rows.dim() * cols.dim()];
    let values = square.to_vec::<Complex64>().unwrap();
    for col in 0..cols.dim() {
        for row in 0..cols.dim() {
            data[row + rows.dim() * col] = values[row + cols.dim() * col];
        }
    }
    let tensor = IdxTensor::from_dense(vec![rows.clone(), cols.clone()], data).unwrap();
    let context = CpuExecutionContext::from_backend(
        tensor4all_tensorbackend::CpuBackend::with_threads(1).expect("1T CPU backend"),
    );
    for (options, rank) in unsorted_spectrum_cases() {
        let calls = householder_route_calls(|| {
            let result = svd_for_factorize(&tensor, std::slice::from_ref(&rows), &options).unwrap();
            assert_sorted_factorization(&result, &tensor, rank);
            let result = context
                .with_concrete_session(|session| {
                    svd_for_factorize_on_session::<Complex64>(
                        session,
                        &tensor,
                        std::slice::from_ref(&rows),
                        &options,
                    )
                })
                .unwrap()
                .unwrap();
            assert_sorted_factorization(&result, &tensor, rank);
        });
        assert_eq!(calls, 2, "rank {rank}");
    }
}

fn assert_householder_discarded_norm_parity<T>(make: impl Fn(f64, f64) -> T + Copy)
where
    T: TensorElement + ComplexFloat + tensor4all_tensorbackend::StorageScalar + num_traits::NumCast,
    <T as ComplexFloat>::Real: Into<f64>,
    <T as tenferro::TensorScalar>::Real: Into<f64>,
{
    use crate::ExecutionContext;
    use std::sync::Arc;
    use tensor4all_tensorbackend::{CpuBackend, CpuExecutionContext};

    let cpu = Arc::new(CpuExecutionContext::from_backend(
        CpuBackend::with_threads(1).expect("1T CPU backend"),
    ));
    let exec_ctx = ExecutionContext::Cpu(cpu.clone());
    let (short, long) = (Index::new_dyn(64), Index::new_dyn(128));
    let tensor = rectangular_operand(&long, &short, make);
    let scoped = IdxTensor::from_dense_in(
        &exec_ctx,
        tensor.indices.clone(),
        tensor.to_vec::<T>().unwrap(),
    )
    .unwrap();
    let tracked = tensor.clone().enable_grad().expect("tracked operand");
    let ref_svs = thin_svd_singular_values(&tensor);
    let tol = 1e-12 * ref_svs[0];
    let mid_rel = 0.5 * (ref_svs[15] + ref_svs[16]) / ref_svs[0];
    let zero_pol = SvdTruncationPolicy::new(0.0);
    let mid_pol = SvdTruncationPolicy::new(mid_rel);

    let cases = [
        (
            "cap_only",
            SvdOptions::new()
                .with_policy(zero_pol)
                .with_max_bond_dim(16),
            true,
            true,
        ),
        (
            "policy_only",
            SvdOptions::new().with_policy(mid_pol),
            true,
            true,
        ),
        (
            "policy_and_cap",
            SvdOptions::new().with_policy(mid_pol).with_max_bond_dim(8),
            true,
            true,
        ),
        (
            "discards_nothing",
            SvdOptions::new()
                .with_policy(zero_pol)
                .with_max_bond_dim(64),
            true,
            false,
        ),
        ("full_rank_no_policy", SvdOptions::full_rank(), false, false),
    ];

    let run_checked =
        |expected_calls: usize, label: &str, f: &mut dyn FnMut() -> SvdFactorizeResult| {
            let mut out = None;
            let calls = householder_route_calls(|| out = Some(f()));
            assert_eq!(calls, expected_calls, "{label}");
            out.unwrap()
        };

    for rows in [&long, &short] {
        let left = std::slice::from_ref(rows);
        let orient = if rows.dim() > short.dim() {
            "tall"
        } else {
            "wide"
        };

        for (label, options, expect_present, expect_positive) in cases {
            let tag = format!("{orient} {label}");
            let thin = run_checked(0, &tag, &mut || {
                svd_for_factorize(&tracked, left, &options).unwrap()
            });
            assert_eq!(
                thin.discarded_norm.is_some(),
                expect_present,
                "{tag}: thin presence"
            );
            if let Some(exp) = thin.discarded_norm {
                if expect_positive {
                    assert!(exp.total > 0.0, "{tag}: expected positive loss");
                } else {
                    assert_eq!((exp.total, exp.by_max_bond_dim), (0.0, 0.0), "{tag}");
                }
            }

            let eager = run_checked(1, &tag, &mut || {
                svd_for_factorize(&tensor, left, &options).unwrap()
            });
            let in_ctx = run_checked(1, &tag, &mut || {
                svd_for_factorize_in(&scoped, left, &options, &exec_ctx).unwrap()
            });
            let on_sess = run_checked(1, &tag, &mut || {
                cpu.with_concrete_session(|s| {
                    svd_for_factorize_on_session::<T>(s, &tensor, left, &options)
                })
                .unwrap()
                .unwrap()
            });

            for (route, actual) in [("eager", eager), ("in_ctx", in_ctx), ("session", on_sess)] {
                assert_eq!(actual.rank, thin.rank, "{tag} {route}");
                match (actual.discarded_norm, thin.discarded_norm) {
                    (None, None) => {}
                    (Some(act), Some(exp)) => {
                        assert!(
                            (act.total - exp.total).abs() <= tol,
                            "{tag} {route}: total {} vs {}",
                            act.total,
                            exp.total
                        );
                        assert!(
                            (act.by_max_bond_dim - exp.by_max_bond_dim).abs() <= tol,
                            "{tag} {route}: cap {} vs {}",
                            act.by_max_bond_dim,
                            exp.by_max_bond_dim
                        );
                    }
                    (act, exp) => panic!("{tag} {route}: discarded_norm {act:?} vs {exp:?}"),
                }
            }
        }

        let custom = run_checked(1, orient, &mut || {
            cpu.with_concrete_session(|s| {
                svd_for_factorize_with_rank_on_session::<T>(s, &tensor, left, |_, _| Ok(3))
            })
            .unwrap()
            .unwrap()
        });
        assert_eq!(custom.discarded_norm, None, "{orient}");
    }
}

#[test]
fn householder_route_reports_same_discarded_norm_as_thin_svd() {
    assert_householder_discarded_norm_parity(|re, _| re);
    assert_householder_discarded_norm_parity(Complex64::new);
}

fn assert_thin_session_svd_retains_pool_leases<T>(make: fn(f64, f64) -> T)
where
    T: TensorElement
        + ComplexFloat
        + tenferro::TensorScalar
        + tensor4all_tensorbackend::StorageScalar
        + num_traits::NumCast,
    <T as ComplexFloat>::Real: Into<f64>,
    <T as tenferro::TensorScalar>::Real: Into<f64>,
{
    use tensor4all_tensorbackend::{CpuBackend, CpuExecutionContext};

    let cpu =
        CpuExecutionContext::from_backend(CpuBackend::with_threads(1).expect("1T CPU backend"));
    for (rows, cols) in [(32, 256), (256, 32), (64, 64)] {
        let k = rows.min(cols);
        let row_idx = DynIndex::new_dyn(rows);
        let col_idx = DynIndex::new_dyn(cols);
        let tensor = rectangular_operand(&row_idx, &col_idx, make);
        let left = std::slice::from_ref(&row_idx);
        let min_factor_bytes = (rows * k + k * cols) * std::mem::size_of::<T>();

        for options in [
            SvdOptions::new().with_max_bond_dim(16),
            SvdOptions::full_rank(),
        ] {
            cpu.reset_graph_buffer_pool().unwrap();
            let mut first = None;
            let calls = householder_route_calls(|| {
                first = Some(
                    cpu.with_concrete_session(|s| {
                        svd_for_factorize_on_session::<T>(s, &tensor, left, &options)
                    })
                    .unwrap()
                    .unwrap(),
                );
            });
            assert_eq!(calls, 0, "{rows}x{cols}");
            let after_first = cpu.graph_buffer_pool_stats().unwrap();
            assert!(
                after_first.buffers >= 3 && after_first.capacity_bytes >= min_factor_bytes,
                "{rows}x{cols} {options:?}: thin session SVD drained backend pool ({after_first:?}, expected >= {min_factor_bytes} B across >= 3 buffers)"
            );

            let second = cpu
                .with_concrete_session(|s| {
                    svd_for_factorize_on_session::<T>(s, &tensor, left, &options)
                })
                .unwrap()
                .unwrap();
            let after_second = cpu.graph_buffer_pool_stats().unwrap();
            assert_eq!(after_second, after_first, "{rows}x{cols} {options:?}");
            drop((first, second));
        }
    }
}

#[test]
fn thin_session_svd_returns_factor_leases_to_backend_pool() {
    assert_thin_session_svd_retains_pool_leases(|re, _| re);
    assert_thin_session_svd_retains_pool_leases(Complex64::new);
}
