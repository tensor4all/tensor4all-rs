use std::sync::Arc;

use super::*;
use crate::CpuBackend;
use tenferro::Tensor;

fn context(threads: usize) -> CpuExecutionContext {
    CpuExecutionContext::from_backend(CpuBackend::with_threads(threads).expect("CPU backend"))
}

fn matrix() -> Tensor {
    Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0]).expect("matrix")
}

/// Every explicit route returns the known result on a small input; QR and
/// einsum also agree with the compatibility frontend that remains for them.
#[cfg(feature = "global-defaults")]
#[test]
fn explicit_routes_return_known_results() {
    let context = context(1);
    // a = [[1, 3], [2, 4]] (column-major [1, 2, 3, 4]); b = [5, 6] as a 2x1 column.
    let a = matrix();
    let b = Tensor::from_vec_col_major(vec![2, 1], vec![5.0_f64, 6.0]).expect("rhs");

    let (
        explicit_qr,
        explicit_svd,
        explicit_contraction,
        explicit_reshape,
        explicit_permute,
        explicit_einsum,
    ) = context
        .with_concrete_session(|session| {
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>((
                session.qr(&a)?.0,
                session.svd(&a)?.1,
                session.contraction(&a, &[1], &b, &[0])?,
                session.reshape(&a, &[4])?,
                session.permute(&a, &[1, 0])?,
                session.einsum(&[&a, &b], &[&[0, 1], &[1, 2]], &[0, 2])?,
            ))
        })
        .expect("session entry")
        .expect("explicit routes");

    let compatibility_qr = crate::qr_native_tensor(&a).expect("compatibility QR").0;
    let compatibility_einsum =
        crate::einsum_native_tensors(&[(&a, &[0usize, 1]), (&b, &[1usize, 2])], &[0, 2])
            .expect("compatibility einsum");

    // Singular values of a: the square roots of the eigenvalues 15 +- sqrt(221) of a^T a.
    let root = 221.0_f64.sqrt();
    let singular_values = [(15.0 + root).sqrt(), (15.0 - root).sqrt()];

    let compatibility_qr_values = compatibility_qr
        .as_slice::<f64>()
        .expect("f64 payload")
        .to_vec();
    let compatibility_einsum_values = compatibility_einsum
        .as_slice::<f64>()
        .expect("f64 payload")
        .to_vec();
    for (explicit, shape, expected, route) in [
        (explicit_qr, vec![2, 2], compatibility_qr_values, "qr"),
        (explicit_svd, vec![2], singular_values.to_vec(), "svd"),
        (
            explicit_contraction,
            vec![2, 1],
            vec![23.0, 34.0],
            "contraction",
        ),
        (
            explicit_reshape,
            vec![4],
            vec![1.0, 2.0, 3.0, 4.0],
            "reshape",
        ),
        (
            explicit_permute,
            vec![2, 2],
            vec![1.0, 3.0, 2.0, 4.0],
            "permute",
        ),
        (
            explicit_einsum,
            vec![2, 1],
            compatibility_einsum_values,
            "einsum",
        ),
    ] {
        assert_eq!(explicit.shape(), shape.as_slice(), "{route} shape");
        let explicit_values = explicit.as_slice::<f64>().expect("f64 payload");
        assert_eq!(explicit_values.len(), expected.len(), "{route} length");
        for (left, right) in explicit_values.iter().zip(&expected) {
            assert!(
                (left - right).abs() < 1e-12,
                "{route} disagrees: {left} vs {right}"
            );
        }
    }
}

/// The linalg solve route agrees with the linear system it solves. There is no
/// native-tensor counterpart in the compatibility frontend to compare against.
#[test]
fn explicit_solve_satisfies_the_linear_system() {
    let context = context(1);
    let a = matrix();
    let b = Tensor::from_vec_col_major(vec![2, 1], vec![5.0_f64, 6.0]).expect("rhs");

    let solved = context
        .with_concrete_session(|session| session.solve(&a, &b))
        .expect("session entry")
        .expect("explicit solve");
    let solved = solved.as_slice::<f64>().expect("f64 payload");
    // `a` is `[[1, 3], [2, 4]]` column-major.
    assert!((solved[0] + 3.0 * solved[1] - 5.0).abs() < 1e-12);
    assert!((2.0 * solved[0] + 4.0 * solved[1] - 6.0).abs() < 1e-12);
}

/// One session serves a whole batch.
///
/// Independence from the compatibility frontend is structural: this module never
/// names `with_default_session`, the default context or the eager runtime, and the
/// crate's session-entry audit covers the boundary. A process-wide initialization
/// counter cannot prove it here, because the rest of this parallel test binary
/// initializes the process-global context on its own.
#[test]
fn one_session_serves_a_batch() {
    let context = context(2);
    let a = matrix();

    let products = context
        .with_concrete_session(|session| {
            let mut products = Vec::new();
            for _ in 0..16 {
                products.push(session.contraction(&a, &[1], &a, &[0])?);
            }
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>(products)
        })
        .expect("session entry")
        .expect("explicit contractions");

    assert_eq!(products.len(), 16);
    for product in products {
        assert_eq!(
            product.as_slice::<f64>().expect("f64 payload"),
            &[7.0, 10.0, 15.0, 22.0]
        );
    }
}

/// An invalid input is reported by the backend instead of being retried on another
/// route.
#[test]
fn invalid_input_reports_a_typed_error_instead_of_falling_back() {
    let context = context(1);
    let non_square = Tensor::from_vec_col_major(vec![2, 3], vec![1.0_f64; 6]).expect("matrix");
    let rhs = Tensor::from_vec_col_major(vec![2, 1], vec![1.0_f64, 2.0]).expect("rhs");

    let error = context
        .with_concrete_session(|session| session.solve(&non_square, &rhs))
        .expect("session entry")
        .expect_err("a non-square solve must fail");
    assert!(
        matches!(error, tenferro_tensor::Error::Validation { .. }),
        "expected a typed validation error, got {error}"
    );
}

/// A value produced by one context is usable in another context's session without a
/// conversion copy or a re-registration, because the route validates storage rather
/// than execution-context identity.
#[test]
fn values_cross_cpu_budget_contexts_without_a_conversion_copy() {
    let producer = context(1);
    let consumer = context(4);
    // The value is produced by the producer context's own session...
    let produced = producer
        .with_concrete_session(|session| {
            let a = matrix();
            session.contraction(&a, &[1], &a, &[0])
        })
        .expect("producer session entry")
        .expect("producer contraction");
    let pointer = produced.as_slice::<f64>().expect("f64 payload").as_ptr();

    // ...and consumed by a context with a different thread budget.
    let product = consumer
        .with_concrete_session(|session| session.contraction(&produced, &[1], &produced, &[0]))
        .expect("consumer session entry")
        .expect("cross-context contraction");

    // `A^2` for `A = [[1, 3], [2, 4]]` is `[[7, 15], [10, 22]]`, and squaring that
    // gives `[[199, 435], [290, 634]]`, i.e. `[199, 290, 435, 634]` column-major.
    assert_eq!(
        product.as_slice::<f64>().expect("f64 payload"),
        &[199.0, 290.0, 435.0, 634.0]
    );
    assert_eq!(
        produced.as_slice::<f64>().expect("f64 payload").as_ptr(),
        pointer,
        "the input storage must be borrowed, not moved or re-registered"
    );
    assert_eq!(producer.with_backend(|backend| backend.num_threads()), 1);
    assert_eq!(consumer.with_backend(|backend| backend.num_threads()), 4);
}

/// A nested canonical session entry is rejected typed, before any lock, and the
/// context stays usable afterwards.
#[test]
fn a_nested_explicit_session_entry_is_rejected_typed() {
    let context = context(1);
    let error = context
        .with_concrete_session(|_session| context.with_concrete_session(|_inner| ()))
        .expect("the outer session entry")
        .expect_err("a nested canonical session entry must be rejected");
    assert!(
        matches!(&error, crate::context::CpuExecutionContextError::Reentered),
        "the rejection must be the typed re-entry error: {error}"
    );

    // The guard was restored: an independent session still works.
    let reused = context
        .with_concrete_session(|session| session.reshape(&matrix(), &[4]))
        .expect("session entry")
        .expect("explicit reshape");
    assert_eq!(reused.as_slice::<f64>().expect("f64 payload").len(), 4);
}

/// A label-list count that does not match the operand count is rejected typed, and
/// the session stays usable: the rejection replaces the former assertion.
#[test]
fn einsum_rejects_a_mismatched_label_count_typed() {
    let context = context(1);
    let a = matrix();
    let error = context
        .with_concrete_session(|session| session.einsum(&[&a], &[], &[]))
        .expect("session entry")
        .expect_err("a mismatched label count must be rejected");
    assert!(
        matches!(error, tenferro_einsum::Error::InvalidSubscripts { .. }),
        "expected a typed invalid-subscripts error, got {error}"
    );

    let recovered = context
        .with_concrete_session(|session| session.reshape(&a, &[4]))
        .expect("session entry")
        .expect("the session stays usable");
    assert_eq!(recovered.as_slice::<f64>().expect("f64 payload").len(), 4);
}

/// Mixed-precision operands are promoted to the wider common dtype, and the
/// result carries the promoted dtype.
#[test]
fn mixed_precision_operands_promote_to_the_common_dtype() {
    let context = context(1);
    let lhs = matrix();
    let rhs = Tensor::from_vec_col_major(vec![2, 1], vec![5.0_f32, 6.0]).expect("f32 rhs");

    let explicit = context
        .with_concrete_session(|session| session.contraction(&lhs, &[1], &rhs, &[0]))
        .expect("session entry")
        .expect("promoted contraction");

    assert_eq!(explicit.dtype(), tenferro::DType::F64);
    assert_eq!(
        explicit.as_slice::<f64>().expect("f64 payload"),
        &[23.0, 34.0]
    );
}

/// The session's `Debug` output is a summary, not a dump of the execution state.
#[test]
fn session_debug_is_a_summary() {
    let context = context(1);
    context
        .with_concrete_session(|session| {
            let rendered = format!("{session:?}");
            assert!(rendered.contains("explicit::Session"), "{rendered}");
        })
        .expect("session entry");
}

/// Axis lists of different lengths are rejected typed instead of contracting
/// something unexpected.
#[test]
fn contraction_rejects_mismatched_axes_typed() {
    let context = context(1);
    let a = matrix();
    let error = context
        .with_concrete_session(|session| session.contraction(&a, &[1], &a, &[]))
        .expect("session entry")
        .expect_err("mismatched axis lists must be rejected");
    assert!(
        matches!(error, tenferro_einsum::Error::InvalidSubscripts { .. }),
        "expected a typed invalid-subscripts error, got {error}"
    );
}

/// A label list whose length does not match the operand rank is rejected typed.
#[test]
fn einsum_rejects_a_mismatched_label_rank_typed() {
    let context = context(1);
    let a = matrix();
    let error = context
        .with_concrete_session(|session| session.einsum(&[&a], &[&[0, 1, 2]], &[0]))
        .expect("session entry")
        .expect_err("a mismatched label rank must be rejected");
    // The rank mismatch is reported by einsum planning, which is the typed rejection
    // for this route; the message names the offending operand.
    assert!(
        error.to_string().contains("subscript labels") || error.to_string().contains("rank"),
        "expected a diagnostic naming the label mismatch, got {error}"
    );
}

/// N-ary einsum promotes heterogeneous operands through the same path contraction
/// uses.
#[test]
fn einsum_promotes_heterogeneous_operands() {
    let context = context(1);
    let a = matrix();
    let b =
        Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f32, 0.0, 0.0, 1.0]).expect("f32 identity");

    let product = context
        .with_concrete_session(|session| session.einsum(&[&a, &b], &[&[0, 1], &[1, 2]], &[0, 2]))
        .expect("session entry")
        .expect("promoted einsum");
    assert_eq!(product.dtype(), tenferro::DType::F64);
    assert_eq!(
        product.as_slice::<f64>().expect("f64 payload"),
        &[1.0, 2.0, 3.0, 4.0]
    );
}

/// `triangular_solve` solves a triangular system on the session, and reports a
/// shape mismatch typed.
#[test]
fn triangular_solve_solves_and_reports_a_shape_mismatch() {
    let context = context(1);
    let a = Tensor::from_vec_col_major(vec![2, 2], vec![2.0_f64, 1.0, 0.0, 4.0]).expect("lower");
    let b = Tensor::from_vec_col_major(vec![2, 1], vec![4.0_f64, 4.0]).expect("rhs");
    let x = context
        .with_concrete_session(|session| session.triangular_solve(&a, &b, true, true, false, false))
        .expect("session entry")
        .expect("triangular solve");
    assert_eq!(x.as_slice::<f64>().expect("f64 payload"), &[2.0, 0.5]);

    let wide = Tensor::from_vec_col_major(vec![3, 2], vec![1.0_f64; 6]).expect("wide rhs");
    let error = context
        .with_concrete_session(|session| {
            session.triangular_solve(&a, &wide, true, true, false, false)
        })
        .expect("session entry")
        .expect_err("a shape mismatch must be rejected");
    assert!(
        matches!(error, tenferro_tensor::Error::Validation { .. }),
        "expected a typed validation error, got {error}"
    );
}

/// `full_piv_lu` factors square and tall matrices on the session, and reports a
/// non-matrix input.
#[test]
fn full_piv_lu_factors_square_and_tall_inputs_and_reports_a_vector() {
    let context = context(1);
    let a = matrix();
    let (p, l, u, q, _parity) = context
        .with_concrete_session(|session| session.full_piv_lu(&a))
        .expect("session entry")
        .expect("full-pivoting LU");
    for factor in [&p, &l, &u, &q] {
        assert_eq!(factor.shape(), &[2, 2]);
    }
    let l = l.as_slice::<f64>().expect("f64 payload");
    let u = u.as_slice::<f64>().expect("f64 payload");
    assert_eq!(l[2], 0.0, "L is lower triangular");
    assert_eq!(u[1], 0.0, "U is upper triangular");

    // A tall `3 x 2` input (tenferro-rs#2725): `P` is `3 x 3`, `L` is `3 x 2`,
    // `U` and `Q` are `2 x 2`.
    let tall = Tensor::from_vec_col_major(vec![3, 2], vec![1.0_f64, 4.0, 2.0, 5.0, 3.0, 7.0])
        .expect("tall");
    let tall_matrix =
        crate::Matrix::from_col_major_vec(3, 2, vec![1.0_f64, 4.0, 2.0, 5.0, 3.0, 7.0]);
    let ((p, l, u, q, _parity), matrix_factors) = context
        .with_concrete_session(|session| {
            let tensor_factors = session
                .full_piv_lu(&tall)
                .expect("full-pivoting LU of a tall matrix");
            let matrix_factors = session
                .full_piv_lu_matrix(&tall_matrix)
                .expect("full-pivoting LU of the same tall Matrix");
            (tensor_factors, matrix_factors)
        })
        .expect("session entry");
    assert_eq!(p.shape(), &[3, 3]);
    assert_eq!(l.shape(), &[3, 2]);
    assert_eq!(u.shape(), &[2, 2]);
    assert_eq!(q.shape(), &[2, 2]);
    // The Matrix route, whose `P A Qᵀ = L U` reconstruction the backend tests
    // check, returns the same factors.
    for (name, factor, expected) in [
        ("P", &p, &matrix_factors.p),
        ("L", &l, &matrix_factors.l),
        ("U", &u, &matrix_factors.u),
        ("Q", &q, &matrix_factors.q),
    ] {
        assert_eq!(
            factor.as_slice::<f64>().expect("f64 payload"),
            expected.as_col_major_slice(),
            "{name}"
        );
    }
    // Column-major `3 x 2` L: index 3 is (0, 1); unit diagonal at 0 and 4.
    let l = l.as_slice::<f64>().expect("f64 payload");
    assert_eq!(
        [l[0], l[3], l[4]],
        [1.0, 0.0, 1.0],
        "L is unit lower triangular"
    );
    let u = u.as_slice::<f64>().expect("f64 payload");
    assert_eq!(u[1], 0.0, "U is upper triangular");

    let vector = Tensor::from_vec_col_major(vec![3], vec![1.0_f64; 3]).expect("vector");
    let error = context
        .with_concrete_session(|session| session.full_piv_lu(&vector))
        .expect("session entry")
        .expect_err("a rank-1 input must be rejected");
    assert!(
        error.to_string().contains("rank"),
        "the rejection must name the rank: {error}"
    );
}

/// A caller inside a Rayon worker runs inline on a serial engine instead of waiting
/// for a pool it belongs to (tensor4all-rs#830), and the context stays usable from
/// outside the pool.
#[test]
fn a_worker_caller_runs_inline() {
    let context = Arc::new(context(1));
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("one-worker enclosing pool"),
    );
    let worker_context = Arc::clone(&context);
    let a = matrix();
    let total = pool
        .install(move || worker_context.with_concrete_session(|session| session.sum(&a)))
        .expect("a worker entry completes inline")
        .expect("sum");
    assert_eq!(total.as_slice::<f64>().expect("f64 payload"), &[10.0]);
    // The context stays usable from outside the pool.
    assert!(context.with_concrete_session(|_| ()).is_ok());
}

/// `sum` reduces to a rank-0 concrete value, and a rank-0 input is returned as is.
#[test]
fn sum_reduces_every_element() {
    let context = context(1);
    let a = matrix();
    let total = context
        .with_concrete_session(|session| session.sum(&a))
        .expect("session entry")
        .expect("sum");
    assert!(total.shape().is_empty());
    assert_eq!(total.as_slice::<f64>().expect("f64 payload"), &[10.0]);

    let scalar = Tensor::from_vec_col_major(vec![], vec![7.0_f64]).expect("rank-0");
    let again = context
        .with_concrete_session(|session| session.sum(&scalar))
        .expect("session entry")
        .expect("rank-0 sum");
    assert_eq!(again.as_slice::<f64>().expect("f64 payload"), &[7.0]);
}

/// A zero-length axis is an empty reduction domain, and `sum` answers the fold's unit, `0`, for
/// real and complex dtypes alike, leaving the session usable.
///
/// This is the layer the empty-reduction contract lives at: before the tenferro v0.10 pin
/// (tenferro #2453) the reduction refused a zero-length axis, and `tensor4all-core`'s
/// `sum_on_session` passed that refusal on. The value is asserted, not just success, so a
/// product-like unit (`1`) fails.
#[test]
fn sum_of_an_empty_axis_is_the_additive_unit() {
    use num_complex::Complex64;

    let context = context(1);
    let empty = Tensor::from_vec_col_major(vec![0, 3], Vec::<f64>::new()).expect("empty f64");
    let empty_complex =
        Tensor::from_vec_col_major(vec![3, 0], Vec::<Complex64>::new()).expect("empty c64");
    let (real, complex, after) = context
        .with_concrete_session(|session| {
            Ok::<_, tenferro_tensor::Error>((
                session.sum(&empty)?,
                session.sum(&empty_complex)?,
                session.sum(&matrix())?,
            ))
        })
        .expect("session entry")
        .expect("an empty axis is not refused");
    assert!(real.shape().is_empty());
    assert_eq!(real.as_slice::<f64>().expect("f64 payload"), &[0.0]);
    assert_eq!(
        complex.as_slice::<Complex64>().expect("c64 payload"),
        &[Complex64::new(0.0, 0.0)]
    );
    assert_eq!(after.as_slice::<f64>().expect("f64 payload"), &[10.0]);
}

/// `conj` conjugates a complex value and leaves a real one unchanged.
#[test]
fn conj_conjugates_complex_values() {
    use num_complex::Complex64;

    let context = context(1);
    let complex = Tensor::from_vec_col_major(
        vec![2],
        vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -4.0)],
    )
    .expect("complex vector");
    let conjugated = context
        .with_concrete_session(|session| session.conj(&complex))
        .expect("session entry")
        .expect("conj");
    assert_eq!(
        conjugated.as_slice::<Complex64>().expect("c64 payload"),
        &[Complex64::new(1.0, -2.0), Complex64::new(3.0, 4.0)]
    );

    let real = context
        .with_concrete_session(|session| session.conj(&matrix()))
        .expect("session entry")
        .expect("real conj");
    assert_eq!(
        real.as_slice::<f64>().expect("f64 payload"),
        &[1.0, 2.0, 3.0, 4.0]
    );
}

/// The read route contracts borrowed inputs without materializing them, and reports a
/// mismatched label count typed.
#[test]
fn einsum_reads_contracts_borrowed_inputs() {
    use tenferro_tensor::TensorRead;

    let context = context(1);
    let a = matrix();
    let b = Tensor::from_vec_col_major(vec![2, 1], vec![5.0_f64, 6.0]).expect("rhs");
    let reads = [TensorRead::from_tensor(&a), TensorRead::from_tensor(&b)];
    let product = context
        .with_concrete_session(|session| session.einsum_reads(&reads, &[&[0, 1], &[1, 2]], &[0, 2]))
        .expect("session entry")
        .expect("read einsum");
    assert_eq!(
        product.as_slice::<f64>().expect("f64 payload"),
        &[23.0, 34.0]
    );

    let error = context
        .with_concrete_session(|session| session.einsum_reads(&reads, &[&[0, 1]], &[0]))
        .expect("session entry")
        .expect_err("a mismatched label count must be rejected");
    assert!(matches!(
        error,
        tenferro_einsum::Error::InvalidSubscripts { .. }
    ));
}

#[test]
fn einsum_reads_reuses_plans_by_labels_shapes_and_dtype() {
    use crate::tenferro_bridge::{
        concrete_einsum_preparation_count, reset_concrete_einsum_plan_cache,
    };
    use num_complex::Complex64;

    reset_concrete_einsum_plan_cache();
    let mut backend = CpuBackend::with_threads(1).unwrap();
    let mut session = Session::new(backend.engine_mut());
    let before = concrete_einsum_preparation_count();

    check_einsum_reads_cache(&mut session, |x| x, |x: &f64| [x.to_bits(), 0]);
    assert_eq!(concrete_einsum_preparation_count(), before + 1);
    check_einsum_reads_cache(
        &mut session,
        |x| Complex64::new(x, 0.25 - x),
        |x: &Complex64| [x.re.to_bits(), x.im.to_bits()],
    );
    assert_eq!(concrete_einsum_preparation_count(), before + 2);

    let a = matrix();
    let b = Tensor::from_vec_col_major(vec![2, 1], vec![0.25_f64, 0.875]).unwrap();
    let reads = [&a, &a, &b].map(TensorRead::from_tensor);
    session
        .einsum_reads(&reads, &[&[0, 1], &[1, 2], &[2, 3]], &[0, 3])
        .unwrap();
    assert_eq!(concrete_einsum_preparation_count(), before + 3);

    let reads = [&a, &a, &a].map(TensorRead::from_tensor);
    session
        .einsum_reads(&reads, &[&[0, 1], &[1, 2], &[2, 3]], &[3, 0])
        .unwrap();
    assert_eq!(concrete_einsum_preparation_count(), before + 4);
}

fn check_einsum_reads_cache<T: tenferro_tensor::TensorScalar>(
    session: &mut Session<'_>,
    scalar: impl Fn(f64) -> T,
    bits: impl Fn(&T) -> [u64; 2],
) {
    use crate::tenferro_bridge::concrete_einsum_preparation_count;
    use tenferro_tensor::TypedTensorView;

    let values = [1.25, -2.0, 3.125, -0.5].map(scalar);
    let a = Tensor::from_vec_col_major(vec![2, 2], values.to_vec()).unwrap();
    let permuted = TypedTensorView::from_slice(vec![2, 2], vec![2, 1], 0, &values).unwrap();
    let permuted = T::tensor_view(permuted);
    assert!(!permuted.is_col_major_contiguous().unwrap());
    let a_read = TensorRead::from_tensor(&a);
    let subscripts: &[&[usize]] = &[&[0, 1], &[1, 2], &[2, 3]];
    let before = concrete_einsum_preparation_count();
    for first in [a_read.clone(), TensorRead::from_view(permuted)] {
        let reads = [first, a_read.clone(), a_read.clone()];
        let fresh = PreparedEinsum::prepare(&reads, subscripts, &[0, 3]).unwrap();
        let expected = fresh.execute(session).unwrap();
        for _ in 0..2 {
            let actual = session.einsum_reads(&reads, subscripts, &[0, 3]).unwrap();
            assert_eq!(actual.shape(), expected.shape());
            assert!(actual
                .as_slice::<T>()
                .unwrap()
                .iter()
                .map(&bits)
                .eq(expected.as_slice::<T>().unwrap().iter().map(&bits)));
            assert_eq!(concrete_einsum_preparation_count(), before + 1);
        }
    }
}

#[test]
fn einsum_reads_preserves_typed_planner_and_dtype_errors() {
    let mut backend = CpuBackend::with_threads(1).unwrap();
    let mut session = Session::new(backend.engine_mut());
    let a = matrix();
    let b = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f32; 4]).unwrap();
    let labels: &[&[usize]] = &[&[0, 1], &[1, 2]];
    let reads = [&a, &a].map(TensorRead::from_tensor);
    session.einsum_reads(&reads, labels, &[0, 2]).unwrap();

    let expected = PreparedEinsum::prepare(&reads, labels, &[3]).unwrap_err();
    let actual = session.einsum_reads(&reads, labels, &[3]).unwrap_err();
    assert_eq!(
        std::mem::discriminant(&actual),
        std::mem::discriminant(&expected)
    );
    assert_eq!(actual.to_string(), expected.to_string());

    let mixed = [&a, &b].map(TensorRead::from_tensor);
    let expected = PreparedEinsum::prepare(&mixed, labels, &[0, 2])
        .unwrap()
        .execute(&mut session)
        .unwrap_err();
    let actual = session.einsum_reads(&mixed, labels, &[0, 2]).unwrap_err();
    assert_eq!(
        std::mem::discriminant(&actual),
        std::mem::discriminant(&expected)
    );
    assert_eq!(actual.to_string(), expected.to_string());
}

#[test]
fn contraction_into_reuses_a_plan_across_destinations() {
    use crate::tenferro_bridge::{
        concrete_einsum_preparation_count, reset_concrete_einsum_plan_cache,
    };
    use tenferro_tensor::TensorWrite;

    reset_concrete_einsum_plan_cache();
    let mut backend = CpuBackend::with_threads(1).unwrap();
    let mut session = Session::new(backend.engine_mut());
    let a = matrix();
    let b = Tensor::from_vec_col_major(vec![2, 1], vec![0.125_f64, -0.75]).unwrap();
    let reads = [&a, &b].map(TensorRead::from_tensor);
    let fresh = PreparedEinsum::prepare(&reads, &[&[0, 1], &[1, 2]], &[0, 2]).unwrap();
    let mut expected = Tensor::from_vec_col_major(vec![2, 1], vec![0.0_f64; 2]).unwrap();
    fresh
        .execute_into(&mut session, TensorWrite::Tensor(&mut expected))
        .unwrap();

    let before = concrete_einsum_preparation_count();
    for fill in [f64::NAN, -7.0] {
        let mut out = Tensor::from_vec_col_major(vec![2, 1], vec![fill; 2]).unwrap();
        session
            .contraction_into(&a, &[1], &b, &[0], TensorWrite::Tensor(&mut out))
            .unwrap();
        assert!(out
            .as_slice::<f64>()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .eq(expected
                .as_slice::<f64>()
                .unwrap()
                .iter()
                .map(|x| x.to_bits())));
        assert_eq!(concrete_einsum_preparation_count(), before + 1);
    }

    let mut bad = Tensor::from_vec_col_major(vec![2, 1], vec![9.0_f32; 2]).unwrap();
    let error = session
        .contraction_into(&a, &[1], &b, &[0], TensorWrite::Tensor(&mut bad))
        .unwrap_err();
    assert!(matches!(error, tenferro_einsum::Error::Tensor(_)));
    assert_eq!(bad.as_slice::<f32>().unwrap(), &[9.0; 2]);
    assert_eq!(concrete_einsum_preparation_count(), before + 1);
}

/// The output route writes a caller-provided destination, and reports mismatched axes
/// typed.
#[test]
fn contraction_into_writes_the_destination() {
    use tenferro_tensor::TensorWrite;

    let context = context(1);
    let a = matrix();
    let b = Tensor::from_vec_col_major(vec![2, 1], vec![5.0_f64, 6.0]).expect("rhs");
    let mut out = Tensor::from_vec_col_major(vec![2, 1], vec![0.0_f64, 0.0]).expect("output");
    context
        .with_concrete_session(|session| {
            session.contraction_into(&a, &[1], &b, &[0], TensorWrite::Tensor(&mut out))
        })
        .expect("session entry")
        .expect("output contraction");
    assert_eq!(out.as_slice::<f64>().expect("f64 payload"), &[23.0, 34.0]);

    let mut rejected = Tensor::from_vec_col_major(vec![2, 1], vec![0.0_f64, 0.0]).expect("output");
    let error = context
        .with_concrete_session(|session| {
            session.contraction_into(&a, &[1], &b, &[], TensorWrite::Tensor(&mut rejected))
        })
        .expect("session entry")
        .expect_err("mismatched axis lists must be rejected");
    assert!(matches!(
        error,
        tenferro_einsum::Error::InvalidSubscripts { .. }
    ));
}

/// The session matrix route multiplies through the shared `Matrix` container, and
/// reports a shape mismatch typed. `Matrix` belongs to the compatibility frontend, so
/// this route exists only where that frontend does.
#[cfg(feature = "global-defaults")]
#[test]
fn session_mat_mul_uses_the_shared_matrix_container() {
    use crate::Matrix;

    let context = context(1);
    let a = Matrix::from_col_major_vec(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]);
    let identity = Matrix::from_col_major_vec(2, 2, vec![1.0_f64, 0.0, 0.0, 1.0]);
    let product = context
        .with_concrete_session(|session| session.mat_mul(&a, &identity))
        .expect("session entry")
        .expect("session mat_mul");
    assert_eq!(product.as_col_major_slice(), &[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(product.nrows(), 2);
    assert_eq!(product.ncols(), 2);

    let wide = Matrix::from_col_major_vec(3, 2, vec![1.0_f64; 6]);
    let error = context
        .with_concrete_session(|session| session.mat_mul(&a, &wide))
        .expect("session entry")
        .expect_err("disagreeing shapes must be rejected");
    assert!(!error.to_string().is_empty(), "{error}");
}

/// A prepared plan is built once and evaluated repeatedly on one session, both into a
/// fresh value and into a caller-provided destination.
#[test]
fn prepared_einsum_reuses_one_plan_across_a_session() {
    use tenferro_tensor::{TensorRead, TensorWrite};

    let context = context(1);
    let a = matrix();
    let b = Tensor::from_vec_col_major(vec![2, 1], vec![5.0_f64, 6.0]).expect("rhs");
    let reads = [TensorRead::from_tensor(&a), TensorRead::from_tensor(&b)];
    let plan = PreparedEinsum::prepare(&reads, &[&[0, 1], &[1, 2]], &[0, 2]).expect("plan");
    assert!(format!("{plan:?}").contains("explicit::PreparedEinsum"));

    let mut out = Tensor::from_vec_col_major(vec![2, 1], vec![0.0_f64, 0.0]).expect("output");
    context
        .with_concrete_session(
            |session| -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
                for _ in 0..4 {
                    let product = plan.execute(session)?;
                    assert_eq!(product.as_slice::<f64>()?, &[23.0, 34.0]);
                }
                plan.execute_into(session, TensorWrite::Tensor(&mut out))?;
                Ok(())
            },
        )
        .expect("session entry")
        .expect("prepared plan");
    assert_eq!(out.as_slice::<f64>().expect("f64 payload"), &[23.0, 34.0]);
}

/// Preparing with a mismatched label count is rejected typed, and the plan cannot be
/// built from it.
#[test]
fn prepared_einsum_rejects_a_mismatched_label_count() {
    use tenferro_tensor::TensorRead;

    let a = matrix();
    let reads = [TensorRead::from_tensor(&a)];
    let error = PreparedEinsum::prepare(&reads, &[], &[]).expect_err("must be rejected");
    assert!(
        matches!(error, tenferro_einsum::Error::InvalidSubscripts { .. }),
        "expected a typed invalid-subscripts error, got {error}"
    );

    // A label outside the supported `u32` range is rejected before planning.
    let error = PreparedEinsum::prepare(&reads, &[&[0usize, usize::MAX]], &[0])
        .expect_err("an out-of-range label must be rejected");
    assert!(
        matches!(error, tenferro_einsum::Error::InvalidSubscripts { .. }),
        "expected a typed invalid-subscripts error, got {error}"
    );
}

/// A prepared plan borrows its operands and evaluates itself on whichever session the
/// caller hands it, including one belonging to another context.
#[test]
fn prepared_einsum_runs_on_another_contexts_session() {
    use tenferro_tensor::TensorRead;

    let producer = context(1);
    let consumer = context(4);
    let a = matrix();
    let reads = [TensorRead::from_tensor(&a)];
    let plan = PreparedEinsum::prepare(&reads, &[&[0, 1]], &[1, 0]).expect("plan");

    let transposed = consumer
        .with_concrete_session(|session| plan.execute(session))
        .expect("session entry")
        .expect("prepared plan on another context");
    assert_eq!(
        transposed.as_slice::<f64>().expect("f64 payload"),
        &[1.0, 3.0, 2.0, 4.0]
    );
    assert_eq!(producer.with_backend(|backend| backend.num_threads()), 1);
}

/// The matrix-level linalg routes run on the session and agree with the compatibility
/// frontend.
#[cfg(feature = "global-defaults")]
#[test]
fn session_matrix_linalg_routes_match_the_compatibility_frontend() {
    use crate::{full_piv_lu_matrix, solve_matrix, triangular_solve_matrix, Matrix};

    let context = context(1);
    let a = Matrix::from_col_major_vec(2, 2, vec![2.0_f64, 0.0, 0.0, 4.0]);
    let b = Matrix::from_col_major_vec(2, 1, vec![6.0_f64, 8.0]);
    let lower = Matrix::from_col_major_vec(2, 2, vec![2.0_f64, 1.0, 0.0, 4.0]);
    let pivots = Matrix::from_col_major_vec(2, 2, vec![0.0_f64, 1.0, 2.0, 3.0]);

    let (solved, triangular, factors) = context
        .with_concrete_session(|session| {
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>((
                session.solve_matrix(&a, &b)?,
                session.triangular_solve_matrix(&lower, &b, true, true, false, false)?,
                session.full_piv_lu_matrix(&pivots)?,
            ))
        })
        .expect("session entry")
        .expect("matrix linalg routes");

    let expected_solve = solve_matrix(&a, &b).expect("compatibility solve");
    let expected_triangular =
        triangular_solve_matrix(&lower, &b, true, true, false, false).expect("compatibility solve");
    assert_eq!(
        solved.as_col_major_slice(),
        expected_solve.as_col_major_slice()
    );
    assert_eq!(
        triangular.as_col_major_slice(),
        expected_triangular.as_col_major_slice()
    );
    let expected_lu = full_piv_lu_matrix(&pivots).expect("compatibility LU");
    for (actual, expected) in [
        (&factors.p, &expected_lu.p),
        (&factors.l, &expected_lu.l),
        (&factors.u, &expected_lu.u),
        (&factors.q, &expected_lu.q),
    ] {
        assert_eq!(actual.as_col_major_slice(), expected.as_col_major_slice());
    }
}

/// The typed-tensor linalg routes run on the session, and an unsupported shape is
/// reported typed.
#[cfg(feature = "global-defaults")]
#[test]
fn session_typed_tensor_linalg_routes_run_on_the_session() {
    use tenferro::TypedTensor;

    let context = context(1);
    let qr_input = TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0])
        .expect("matrix");
    let (q, r) = context
        .with_concrete_session(|session| session.qr_backend(qr_input))
        .expect("session entry")
        .expect("session QR");
    assert_eq!(q.shape(), &[2, 2]);
    assert_eq!(r.shape(), &[2, 2]);

    let svd_input = TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0])
        .expect("matrix");
    let factors = context
        .with_concrete_session(|session| session.svd_backend(&svd_input))
        .expect("session entry")
        .expect("session SVD");
    let expected = crate::svd_backend(&svd_input).expect("compatibility SVD");
    assert_eq!(
        factors.s().as_slice().expect("s payload"),
        expected.s().as_slice().expect("s payload")
    );

    let vector =
        TypedTensor::<f64>::from_vec_col_major(vec![3], vec![1.0, 2.0, 3.0]).expect("vector");
    let error = context
        .with_concrete_session(|session| session.qr_backend(vector))
        .expect("session entry")
        .expect_err("a rank-1 QR input must be rejected typed");
    assert!(!error.to_string().is_empty(), "{error}");
}

/// A caller-held engine session runs every route the callback-scoped entry runs, and
/// both entries produce the same values.
#[test]
fn a_caller_held_engine_session_matches_the_scoped_entry() {
    let context = context(1);
    let mut backend = CpuBackend::with_threads(1).expect("caller-owned backend");
    let a = matrix();

    let (transposed, total, q) = {
        let mut session = Session::new(backend.engine_mut());
        assert!(format!("{session:?}").contains("explicit::Session"));
        let transposed = session.permute(&a, &[1, 0]).expect("session permute");
        let total = session.sum(&transposed).expect("session sum");
        let (q, _r) = session.qr(&a).expect("session QR");
        (transposed, total, q)
    };

    let scoped = context
        .with_concrete_session(|view| view.permute(&a, &[1, 0]))
        .expect("session entry")
        .expect("scoped permute");
    assert_eq!(
        transposed.as_slice::<f64>().expect("f64 payload"),
        scoped.as_slice::<f64>().expect("f64 payload")
    );
    assert_eq!(total.as_slice::<f64>().expect("f64 payload"), &[10.0]);
    assert_eq!(q.shape(), &[2, 2]);
    // The caller's engine is borrowed for the session and released after it.
    assert_eq!(backend.num_threads(), 1);
    assert!(context.with_concrete_session(|_| ()).is_ok());
}

/// The compatibility bridges are the explicit tracking boundary: a concrete value is moved
/// into the context's own eager runtime, tracked there, and materialized back only by naming
/// `detach`.
#[test]
fn explicit_bridges_are_the_tracking_boundary() {
    let context = context(1);
    let plain = matrix();
    let tracked = lift(&context, plain).expect("lift");
    assert!(format!("{tracked:?}").contains("EagerTensor"));

    // Tracked arithmetic runs in the context's own runtime, not on the concrete route.
    let runtime = context.eager_runtime().expect("eager runtime");
    let (doubled, back) = context
        .with_session(|engine| {
            let doubled = runtime
                .with_eager_session(engine, |session| session.add(&tracked, &tracked))
                .expect("eager add");
            let back = detach(&doubled, engine).expect("detach");
            (doubled, back)
        })
        .expect("session entry");
    assert!(format!("{doubled:?}").contains("EagerTensor"));
    assert_eq!(
        back.as_slice::<f64>().expect("f64 payload"),
        &[2.0, 4.0, 6.0, 8.0]
    );

    // The materialized value is an ordinary concrete value: the explicit routes accept it.
    let total = context
        .with_concrete_session(|view| view.sum(&back))
        .expect("session entry")
        .expect("sum");
    assert_eq!(total.as_slice::<f64>().expect("f64 payload"), &[20.0]);
}
