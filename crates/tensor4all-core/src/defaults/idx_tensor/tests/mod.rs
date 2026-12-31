use super::*;
use num_complex::{Complex32, Complex64};
use std::cell::Cell;
use tensor4all_tensorbackend::StorageError;

#[cfg(target_pointer_width = "64")]
#[test]
fn einsum_subscripts_reject_label_overflow() {
    let overflow = u32::MAX as usize + 1;
    let input_error = IdxTensor::einsum_subscripts_from_usize_ids(&[vec![overflow]], &[])
        .expect_err("input label should overflow");
    let output_error = IdxTensor::einsum_subscripts_from_usize_ids(&[vec![0]], &[overflow])
        .expect_err("output label should overflow");
    let expected = "einsum label 4294967296 exceeds u32 range";
    assert_eq!(input_error.to_string(), expected);
    assert_eq!(output_error.to_string(), expected);
}

#[test]
fn einsum_subscripts_preserve_label_order_and_repeats() {
    let subscripts =
        IdxTensor::einsum_subscripts_from_usize_ids(&[vec![7, 2, 7], vec![], vec![5, 2]], &[5, 7])
            .unwrap();
    assert_eq!(subscripts.inputs, [vec![7, 2, 7], vec![], vec![5, 2]]);
    assert_eq!(subscripts.output, [5, 7]);
}

#[test]
fn contraction_operand_indices_borrow_unless_conjugated() {
    let i = DynIndex::new_dyn(2);
    let j = i.prime();
    let tensor = IdxTensor::from_dense(vec![i, j], vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    let borrowed = tensor.operand_indices_for_contraction(false);
    assert!(matches!(borrowed, std::borrow::Cow::Borrowed(_)));
    assert_eq!(borrowed.as_ptr(), tensor.indices().as_ptr());
    assert_eq!(borrowed.as_ref(), tensor.indices());
    let conjugated = tensor.operand_indices_for_contraction(true);
    assert!(matches!(conjugated, std::borrow::Cow::Owned(_)));
    let expected: Vec<_> = tensor.indices().iter().map(|index| index.conj()).collect();
    assert_eq!(conjugated.as_ref(), expected.as_slice());
}

// Reading f32 eigenvalues as f64 rejects otherwise successful native eigensolves.
#[test]
fn hermitian_eigendecomposition_preserves_narrow_scalars() {
    let row = DynIndex::new_dyn(2);
    let column = DynIndex::new_dyn(2);
    let real = IdxTensor::from_dense(
        vec![row.clone(), column.clone()],
        vec![9.0_f32, 0.0, 0.0, 1.0],
    )
    .unwrap();
    let complex = IdxTensor::from_dense(
        vec![row.clone(), column.clone()],
        vec![
            Complex32::new(5.0, 0.0),
            Complex32::new(0.0, -4.0),
            Complex32::new(0.0, 4.0),
            Complex32::new(5.0, 0.0),
        ],
    )
    .unwrap();
    for matrix in [real, complex] {
        let decomposition = matrix.hermitian_eigendecomposition(1e-6).unwrap();
        let mut sorted = decomposition.eigenvalues.clone();
        sorted.sort_by(f64::total_cmp);
        assert!((sorted[0] - 1.0).abs() < 1e-5);
        assert!((sorted[1] - 9.0).abs() < 1e-5);
        assert_eq!(decomposition.eigenvectors.is_f32(), matrix.is_f32());
        assert_eq!(decomposition.eigenvectors.is_c32(), matrix.is_c32());
        let other = DynIndex::new_dyn(2);
        let indices = vec![decomposition.eigenvector_index.clone(), other.clone()];
        let values = decomposition
            .eigenvalues
            .iter()
            .map(|&x| x as f32)
            .collect();
        let diagonal = IdxTensor::from_diag(indices, values).unwrap();
        let left = matrix
            .contract_pair(
                &decomposition
                    .eigenvectors
                    .replaceind(&row, &column)
                    .unwrap(),
            )
            .unwrap();
        let right = decomposition
            .eigenvectors
            .contract_pair(&diagonal)
            .unwrap()
            .replaceind(&other, &decomposition.eigenvector_index)
            .unwrap();
        assert!(left.sub(&right).unwrap().maxabs().unwrap() < 1e-5);
    }
    let values = IdxTensor::from_dense(
        vec![DynIndex::new_dyn(2)],
        vec![Complex32::new(1.0, 0.0), Complex32::new(9.0, 0.0)],
    )
    .unwrap();
    assert_eq!(
        IdxTensor::read_real_eigenvalues(&values, 1e-6).unwrap(),
        vec![1.0, 9.0]
    );
    let nonreal =
        IdxTensor::from_dense(vec![DynIndex::new_dyn(1)], vec![Complex32::new(1.0, 0.1)]).unwrap();
    assert!(IdxTensor::read_real_eigenvalues(&nonreal, 1e-6).is_err());
}

/// `norm_squared` of `x`, and the eager-payload reads it took.
fn norm_squared_and_reads(x: &IdxTensor) -> (f64, usize) {
    EAGER_PAYLOAD_READS.with(|reads| reads.set(0));
    let value = x.norm_squared().unwrap();
    (value, EAGER_PAYLOAD_READS.with(Cell::get))
}

#[test]
fn norm_squared_reads_a_dense_eager_payload_once() {
    let data = (0..12)
        .map(|i| Complex64::new(i as f64, 1.0))
        .collect::<Vec<_>>();
    let x = IdxTensor::from_dense(vec![DynIndex::new_dyn(3), DynIndex::new_dyn(4)], data).unwrap();
    let expected = (0..12).map(|i| (i * i) as f64 + 1.0).sum::<f64>();
    let (value, reads) = norm_squared_and_reads(&x);
    assert!((value - expected).abs() <= 1e-12 * expected);
    // Once per call, not once per element.
    assert_eq!(reads, 1);
}

#[test]
fn norm_squared_reads_a_diagonal_payload_once() {
    let x = IdxTensor::from_diag(
        vec![DynIndex::new_dyn(3), DynIndex::new_dyn(3)],
        vec![1.0_f64, 2.0, 3.0],
    )
    .unwrap();
    let (value, reads) = norm_squared_and_reads(&x);
    assert!((value - 14.0).abs() <= 1e-12);
    assert_eq!(reads, 1);
}

#[cfg(not(feature = "tenferro-cuda"))]
#[test]
fn unsupported_context_error_is_classifiable_and_actionable() {
    let error = unsupported_execution_context_error();
    match &error {
        IdxTensorError::UnsupportedExecutionContext { required_feature } => {
            assert_eq!(*required_feature, "tensor4all-core/tenferro-cuda");
        }
        other => panic!("unexpected error: {other}"),
    }
    let message = error.to_string();
    assert!(
        message.contains("tensor4all-core/tenferro-cuda"),
        "diagnostic must name the required feature: {message}"
    );
}

#[cfg(not(feature = "tenferro-cuda"))]
#[test]
fn unsupported_context_error_survives_factorize_wrapping() {
    let wrapped = unsupported_factorize_context_error();
    let FactorizeError::ComputationError(inner) = &wrapped else {
        panic!("unexpected error: {wrapped}");
    };
    assert!(inner.downcast_ref::<IdxTensorError>().is_some());
    assert!(
        std::error::Error::source(&wrapped)
            .and_then(|source| source.downcast_ref::<IdxTensorError>())
            .is_some(),
        "the typed error must stay reachable through the source chain"
    );
}

#[cfg(not(feature = "tenferro-cuda"))]
#[test]
fn supported_cpu_context_check_does_not_initialize_runtime() {
    let cpu = Arc::new(tensor4all_tensorbackend::CpuExecutionContext::from_backend(
        tensor4all_tensorbackend::CpuBackend::new(),
    ));
    let context = ExecutionContext::Cpu(Arc::clone(&cpu));

    assert!(format!("{cpu:?}").contains("eager_initialized: false"));
    ensure_supported_execution_context(&context).unwrap();
    assert!(
        format!("{cpu:?}").contains("eager_initialized: false"),
        "the support check must not initialise the eager runtime"
    );
}

#[test]
fn structured_contraction_does_not_install_logical_dense_cache() {
    let n = 8;
    let left = DynIndex::new_dyn(n);
    let site = DynIndex::new_dyn(3);
    let right = DynIndex::new_dyn(n);
    let far = DynIndex::new_dyn(n);
    let end = DynIndex::new_dyn(n);
    let a = IdxTensor::from_copy_selector(left, site.clone(), right.clone(), 1, 1.0_f64).unwrap();
    let b = IdxTensor::from_copy_selector(right, site.clone(), far.clone(), 1, 2.0_f64).unwrap();
    let c = IdxTensor::from_copy_selector(far, site.clone(), end, 1, 3.0_f64).unwrap();
    let result = crate::defaults::contract::contract_with_options(
        &[&a, &b, &c],
        crate::defaults::contract::ContractionOptions::new()
            .with_retain_indices(std::slice::from_ref(&site)),
    )
    .unwrap();

    assert_eq!(result.storage_kind(), StorageKind::Structured);
    assert!(result.eager_cache.get().is_none());
    assert_eq!(result.to_storage().unwrap().payload_len(), n * 3);
}

#[test]
fn binary_contraction_axis_classes_preserve_uncontracted_order() {
    let axis_classes =
        IdxTensor::binary_contraction_axis_classes(&[0, 1, 0], &[1], &[0, 1], &[0]).unwrap();

    assert_eq!(axis_classes, vec![0, 0, 1]);
}

#[test]
fn structured_metrics_use_authoritative_compact_payload_for_all_dtypes() {
    fn check(tensor: IdxTensor, expected_sum: f64, expected_norm_squared: f64) {
        assert!(matches!(tensor.storage, IdxTensorStorage::Compact(_)));
        assert!(tensor.eager_cache.get().is_none());
        assert!((tensor.sum().unwrap().real() - expected_sum).abs() < 1.0e-6);
        assert!((tensor.norm_squared().unwrap() - expected_norm_squared).abs() < 1.0e-6);
        assert!((tensor.maxabs().unwrap() - 2.0).abs() < 1.0e-6);
        assert!(tensor.isapprox(&tensor, 0.0, 0.0).unwrap());
        assert!(tensor.eager_cache.get().is_none());
    }

    let indices = || vec![DynIndex::new_dyn(2), DynIndex::new_dyn(2)];
    check(
        IdxTensor::from_diag(indices(), vec![1.0_f32, 2.0]).unwrap(),
        3.0,
        5.0,
    );
    check(
        IdxTensor::from_diag(indices(), vec![1.0_f64, 2.0]).unwrap(),
        3.0,
        5.0,
    );
    check(
        IdxTensor::from_diag(
            indices(),
            vec![Complex32::new(1.0, 0.0), Complex32::new(2.0, 0.0)],
        )
        .unwrap(),
        3.0,
        5.0,
    );
    check(
        IdxTensor::from_diag(
            indices(),
            vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)],
        )
        .unwrap(),
        3.0,
        5.0,
    );
}

#[test]
fn payload_storage_error_retains_typed_source() {
    let storage = Storage::from_dense_col_major(vec![1.0_f64, 2.0], &[2]).unwrap();
    let error = storage.scalar_at(&[2]).unwrap_err();
    assert!(matches!(error, StorageError::InvalidStructuredStorage(_)));
}

#[test]
fn materialization_error_retains_backend_source() {
    let native = NativeTensor::from_vec_col_major(vec![2, 3], vec![1.0_f64; 6]).unwrap();
    let inner = default_eager_ctx().unwrap().constant_from(native).unwrap();
    let storage = IdxTensorStorage::Eager {
        inner: Arc::new(inner),
        axis_classes: vec![0, 0],
    };

    let error = storage.materialize(2).unwrap_err();
    assert!(matches!(error, TensorStorageError::Materialization { .. }));
    assert!(std::error::Error::source(&error).is_some());
}

fn conjugate_with_injected_failure(
    tensor: &IdxTensor,
    target: *const EagerTensor,
    message: &'static str,
) -> IdxTensor {
    let calls = Cell::new(0usize);
    let conjugated = tensor.conj_with(&|inner| {
        calls.set(calls.get() + 1);
        if std::ptr::eq(inner, target) {
            Err(Arc::new(std::io::Error::other(message)) as _)
        } else {
            conjugate_eager(inner)
        }
    });
    assert!(calls.get() > 0, "injected closure was not reached");
    conjugated
}

fn assert_unwrapped_conjugation_error(
    tensor: IdxTensor,
    target: *const EagerTensor,
    message: &'static str,
) -> IdxTensor {
    let conjugated = conjugate_with_injected_failure(&tensor, target, message);
    let error = conjugated.to_storage().unwrap_err();
    assert!(matches!(error, TensorStorageError::Conjugation { .. }));
    let source = std::error::Error::source(&error).unwrap();
    assert_eq!(source.to_string(), message);
    assert!(
        source.source().is_none(),
        "source was wrapped more than once"
    );
    conjugated
}

#[test]
fn authoritative_storage_conjugation_failure_is_deferred_without_detaching() {
    let i = DynIndex::new_dyn(2);
    let native = NativeTensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap();
    let inner = default_eager_ctx().unwrap().variable_from(native).unwrap();
    let tensor = IdxTensor::from_inner(vec![i], inner).unwrap();
    let source = match &tensor.storage {
        IdxTensorStorage::Eager { inner, .. } => Arc::clone(inner),
        IdxTensorStorage::Compact(payload) => Arc::clone(&payload.payload),
        IdxTensorStorage::Materialized(_) | IdxTensorStorage::Deferred { .. } => {
            panic!("tracked eager source expected")
        }
    };

    let conjugated = conjugate_with_injected_failure(
        &tensor,
        Arc::as_ptr(&source),
        "forced authoritative eager conjugation failure",
    );
    assert!(conjugated.tracks_grad());
    assert!(conjugated.is_f64());
    assert!(!conjugated.is_complex());
    assert!(!conjugated.is_diag());
    assert_eq!(conjugated.dims(), vec![2]);

    let error = conjugated.to_storage().unwrap_err();
    let source = std::error::Error::source(&error).unwrap();
    assert_eq!(
        source.to_string(),
        "forced authoritative eager conjugation failure"
    );
    assert!(conjugated.detach().is_err());
}

#[test]
fn structured_payload_conjugation_failure_retains_graph_and_blocks_detached_primal() {
    let i = DynIndex::new_dyn(2);
    let j = DynIndex::new_dyn(2);
    let tensor = IdxTensor::from_diag(
        vec![i, j],
        vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -4.0)],
    )
    .unwrap()
    .enable_grad()
    .unwrap();

    let target = Arc::as_ptr(
        &tensor
            .storage
            .compact_payload()
            .expect("tracked compact payload")
            .payload,
    );
    let conjugated = assert_unwrapped_conjugation_error(
        tensor,
        target,
        "forced structured AD conjugation failure",
    );
    assert!(conjugated.tracks_grad());
    assert!(conjugated.detach().is_err());
    assert!(conjugated.clone().enable_grad().is_err());
    assert!(conjugated.sum().is_err());
    assert!(conjugated.grad().is_err());
    assert!(conjugated.clear_grad().is_err());
    assert!(conjugated.maxabs().is_err());
    assert!(conjugated.norm_squared().is_err());

    let twice_conjugated = conjugated.conj();
    let error = twice_conjugated.to_storage().unwrap_err();
    assert_eq!(
        std::error::Error::source(&error).unwrap().to_string(),
        "forced structured AD conjugation failure"
    );
}

#[test]
fn eager_cache_conjugation_failure_is_deferred_with_original_diagnostic() {
    let i = DynIndex::new_dyn(2);
    let j = DynIndex::new_dyn(2);
    let tensor = IdxTensor::from_diag(vec![i, j], vec![1.0_f64, 2.0]).unwrap();
    tensor.as_inner().unwrap();
    let target = Arc::as_ptr(tensor.eager_cache.get().unwrap());

    let conjugated = assert_unwrapped_conjugation_error(
        tensor,
        target,
        "forced eager cache conjugation failure",
    );
    assert!(!conjugated.tracks_grad());
    assert!(conjugated.detach().is_err());
}

/// A deferred payload reports no digest instead of falling back to the
/// pre-failure source: the stored failure means the source is not this value's
/// content, which is why `content_digest` exists next to `to_storage`.
#[test]
fn content_digest_is_none_for_a_deferred_payload() {
    let i = DynIndex::new_dyn(2);
    let j = DynIndex::new_dyn(2);
    let tensor = IdxTensor::from_diag(vec![i, j], vec![1.0_f64, 2.0]).unwrap();
    tensor.as_inner().unwrap();
    let target = Arc::as_ptr(tensor.eager_cache.get().unwrap());
    assert!(tensor.content_digest().is_some());

    let conjugated = assert_unwrapped_conjugation_error(
        tensor,
        target,
        "forced eager cache conjugation failure",
    );
    let source = match &conjugated.storage {
        IdxTensorStorage::Deferred { source, .. } => source.content_digest(),
        _ => panic!("deferred storage expected"),
    };
    assert!(
        source.is_some(),
        "the pre-failure source is still readable in place"
    );
    assert_eq!(conjugated.content_digest(), None);
}

#[test]
fn session_identity_alignment_shares_storage_and_cache_for_every_representation() {
    use tensor4all_tensorbackend::CpuExecutionContext;

    let backend = tensor4all_tensorbackend::CpuBackend::with_threads(1).expect("1T CPU backend");
    let context = CpuExecutionContext::from_backend(backend);
    let i = DynIndex::new_dyn(2);
    let k = DynIndex::new_dyn(2);

    let dense =
        IdxTensor::from_dense(vec![i.clone(), k.clone()], vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    let diagonal = IdxTensor::from_diag(vec![i.clone(), k.clone()], vec![1.0_f64, 2.0]).unwrap();
    // A compact payload materializes its logical-dense cache, so sharing a populated cache is
    // observable here rather than being an empty-Arc comparison.
    diagonal.as_inner().unwrap();
    assert!(
        diagonal.eager_cache.get().is_some(),
        "the compact payload populated its eager cache"
    );
    let tracked = dense.clone().enable_grad().expect("tracked operand");
    let deferred = {
        let tensor = IdxTensor::from_diag(vec![i.clone(), k.clone()], vec![1.0_f64, 2.0]).unwrap();
        tensor.as_inner().unwrap();
        let target = Arc::as_ptr(tensor.eager_cache.get().unwrap());
        conjugate_with_injected_failure(&tensor, target, "forced eager cache conjugation failure")
    };

    // The identity order: the same index list, which is the branch this test is about.
    let order = vec![i.clone(), k.clone()];
    for (label, tensor) in [
        ("dense", dense),
        ("diagonal", diagonal),
        ("tracked", tracked),
        ("deferred", deferred),
    ] {
        let before_kind = tensor.storage_kind();
        let before_classes = tensor.storage.axis_classes().to_vec();
        let before_cache = Arc::as_ptr(&tensor.eager_cache);
        let identity = context
            .with_concrete_session(|session| {
                crate::defaults::contract_session::permute_indices_on_session(
                    session, &tensor, &order,
                )
            })
            .expect("session entry")
            .expect("identity alignment is metadata only");

        assert_eq!(identity.indices(), order.as_slice(), "{label}");
        assert_eq!(identity.storage_kind(), before_kind, "{label}");
        assert_eq!(
            identity.storage.axis_classes(),
            before_classes.as_slice(),
            "{label}"
        );
        assert_eq!(
            Arc::as_ptr(&identity.eager_cache),
            before_cache,
            "{label}: the eager cache is shared, not rebuilt"
        );
        assert_eq!(identity.tracks_grad(), tensor.tracks_grad(), "{label}");
        match (&tensor.storage, &identity.storage) {
            (
                IdxTensorStorage::Deferred { error: before, .. },
                IdxTensorStorage::Deferred { error: after, .. },
            ) => assert_eq!(
                before.to_string(),
                after.to_string(),
                "{label}: the retained diagnostic is the same one"
            ),
            _ => assert_eq!(
                identity.to_vec::<f64>().unwrap(),
                tensor.to_vec::<f64>().unwrap(),
                "{label}"
            ),
        }
    }
}

#[test]
fn session_operand_reports_a_deferred_error_before_any_representation_refusal() {
    // The deferred representation is reached through the existing injected-failure fixture: a dense
    // tracked value whose conjugation failed retains its graph and its original diagnostic. The route
    // must return that storage error rather than its generic tracked-value refusal.
    let i = DynIndex::new_dyn(2);
    let j = DynIndex::new_dyn(2);
    let tensor = IdxTensor::from_diag(vec![i, j], vec![1.0_f64, 2.0]).unwrap();
    tensor.as_inner().unwrap();
    let target = Arc::as_ptr(tensor.eager_cache.get().unwrap());
    let deferred =
        conjugate_with_injected_failure(&tensor, target, "forced eager cache conjugation failure");

    let error = match deferred.session_dense_operand("contract_pair_on_session") {
        Ok(_) => panic!("a deferred operand must be refused"),
        Err(error) => error,
    };
    match error {
        IdxTensorError::Storage { source } => assert!(
            matches!(source, TensorStorageError::Conjugation { .. }),
            "the deferred diagnostic must survive: {source:?}"
        ),
        other => panic!("expected the deferred storage error, got {other:?}"),
    }
}

#[test]
fn compact_identity_axis_classes_use_structured_session_contraction() {
    let context = CpuExecutionContext::from_backend(
        tensor4all_tensorbackend::CpuBackend::with_threads(1).unwrap(),
    );
    let runtime = context.eager_runtime().unwrap();
    let index = DynIndex::new_dyn(2);
    let compact_payload = runtime
        .constant_from(NativeTensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap())
        .unwrap();
    let compact = IdxTensor::from_diag_inner(vec![index.clone()], compact_payload).unwrap();
    assert!(matches!(compact.storage, IdxTensorStorage::Compact(_)));
    assert_eq!(compact.axis_classes(), &[0]);

    let dense_payload = runtime
        .constant_from(NativeTensor::from_vec_col_major(vec![2], vec![3.0_f64, 4.0]).unwrap())
        .unwrap();
    let dense = IdxTensor::from_inner(vec![index], dense_payload).unwrap();

    let pair = context
        .with_concrete_session(|session| {
            crate::contract_pair_on_session(
                session,
                &compact,
                &dense,
                PairwiseContractionOptions::new(),
            )
        })
        .unwrap()
        .unwrap();
    assert_eq!(pair.to_vec::<f64>().unwrap(), vec![11.0]);

    let nary = context
        .with_concrete_session(|session| {
            crate::contract_with_options_on_session(
                session,
                &[&compact, &dense],
                ContractionOptions::new(),
            )
        })
        .unwrap()
        .unwrap();
    assert_eq!(nary.to_vec::<f64>().unwrap(), vec![11.0]);
}

#[test]
fn encode_col_major_linear_rejects_offset_overflow() {
    let error =
        encode_col_major_linear(&[usize::MAX - 1, usize::MAX - 1], &[usize::MAX, usize::MAX])
            .unwrap_err();
    assert!(error.to_string().contains("linear offset overflow"));
}

#[test]
fn factorize_probe_batch_incremental_matches_the_column_based_path() {
    let row = DynIndex::new_dyn(6);
    let batch = DynIndex::new_dyn(4);
    let data: Vec<f64> = (0..24).map(|i| i as f64 * 0.37 - 1.5).collect();
    let batch_tensor =
        IdxTensor::from_dense(vec![row.clone(), batch.clone()], data.clone()).unwrap();

    let columns: Vec<IdxTensor> = (0..4)
        .map(|position| {
            batch_tensor
                .select_indices(std::slice::from_ref(&batch), &[position])
                .unwrap()
        })
        .collect();
    let column_refs: Vec<&IdxTensor> = columns.iter().collect();

    let from_batch = IdxTensor::factorize_probe_batch_incremental(
        None,
        &batch_tensor,
        &batch,
        std::slice::from_ref(&row),
    )
    .unwrap();
    let from_columns =
        IdxTensor::factorize_probe_columns_incremental(None, &column_refs, &column_refs, &[row])
            .unwrap();

    assert_eq!(from_batch.rank, from_columns.rank);
    let batch_data = from_batch.left.to_vec::<f64>().unwrap();
    let columns_data = from_columns.left.to_vec::<f64>().unwrap();
    assert_eq!(batch_data.len(), columns_data.len());
    let max_diff = batch_data
        .iter()
        .zip(columns_data.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff < 1e-12,
        "batch-native and column-based factorizations disagree: max diff = {}",
        max_diff
    );
}

/// #988: promoting mixed-dtype operands must cast through the owner runtime
/// (not a context-free native tensor) and must keep the autodiff graph, so a
/// gradient reaches the real leaf through the promotion.
#[test]
fn promote_eager_operands_casts_in_the_owner_runtime_and_keeps_grad() {
    let runtime = default_eager_ctx().unwrap();
    let real_leaf = runtime
        .variable_from(NativeTensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap())
        .unwrap();
    let complex_leaf = runtime
        .variable_from(
            NativeTensor::from_vec_col_major(
                vec![2],
                vec![Complex64::new(3.0, 0.0), Complex64::new(4.0, 0.0)],
            )
            .unwrap(),
        )
        .unwrap();

    let (real_cast, complex_cast) =
        IdxTensor::promote_eager_operands(&real_leaf, &complex_leaf).unwrap();

    assert_eq!(real_cast.dtype(), tenferro::DType::C64);
    assert_eq!(complex_cast.dtype(), tenferro::DType::C64);
    assert_eq!(real_cast.ctx_id(), runtime.id());
    assert!(real_cast.tracks_grad());
    assert!(complex_cast.tracks_grad());

    // A reduction of the promoted value must back-propagate through the cast to
    // the original real leaf.
    let promoted = IdxTensor::from_inner(vec![DynIndex::new_dyn(2)], real_cast).unwrap();
    promoted.sum().unwrap().backward().unwrap();
    assert!(real_leaf.grad().unwrap().is_some());
}

// ============================================================================
// #988: numerical gradients through the public mixed-dtype eager operations
// ============================================================================

use crate::index_like::IndexLike;

/// Fresh, caller-scoped CPU eager runtime for the mixed-dtype gradient checks.
fn scoped_eager_runtime() -> Arc<EagerRuntime> {
    tensor4all_tensorbackend::CpuExecutionContext::from_backend(
        tensor4all_tensorbackend::CpuBackend::with_threads(1).expect("1T CPU backend"),
    )
    .eager_runtime()
    .expect("scoped eager runtime")
}

fn dims_of(indices: &[DynIndex]) -> Vec<usize> {
    indices.iter().map(|index| index.dim()).collect()
}

fn tracked_real_leaf(runtime: &Arc<EagerRuntime>, indices: &[DynIndex], data: &[f64]) -> IdxTensor {
    let inner = runtime
        .variable_from(NativeTensor::from_vec_col_major(dims_of(indices), data.to_vec()).unwrap())
        .unwrap();
    IdxTensor::from_inner(indices.to_vec(), inner).unwrap()
}

fn tracked_complex_leaf(
    runtime: &Arc<EagerRuntime>,
    indices: &[DynIndex],
    data: &[Complex64],
) -> IdxTensor {
    let inner = runtime
        .variable_from(NativeTensor::from_vec_col_major(dims_of(indices), data.to_vec()).unwrap())
        .unwrap();
    IdxTensor::from_inner(indices.to_vec(), inner).unwrap()
}

fn untracked_real_leaf(
    runtime: &Arc<EagerRuntime>,
    indices: &[DynIndex],
    data: &[f64],
) -> IdxTensor {
    let inner = runtime
        .constant_from(NativeTensor::from_vec_col_major(dims_of(indices), data.to_vec()).unwrap())
        .unwrap();
    IdxTensor::from_inner(indices.to_vec(), inner).unwrap()
}

fn untracked_complex_leaf(
    runtime: &Arc<EagerRuntime>,
    indices: &[DynIndex],
    data: &[Complex64],
) -> IdxTensor {
    let inner = runtime
        .constant_from(NativeTensor::from_vec_col_major(dims_of(indices), data.to_vec()).unwrap())
        .unwrap();
    IdxTensor::from_inner(indices.to_vec(), inner).unwrap()
}

/// Deterministic complex weight used to reduce an operation result to the real
/// scalar `L = Re(sum_k W_k result_k)`.
fn gradient_weight(len: usize) -> Vec<Complex64> {
    (0..len)
        .map(|k| Complex64::new(k as f64 - 2.5, 0.5 * k as f64 - 1.0))
        .collect()
}

fn weighted_real_loss(result: &IdxTensor, weight: &[Complex64]) -> f64 {
    result
        .to_vec::<Complex64>()
        .unwrap()
        .iter()
        .zip(weight)
        .map(|(value, weight)| (weight * value).re)
        .sum::<f64>()
}

/// Check reverse-mode gradients through one public mixed-dtype operation
/// against central finite differences of the real loss
/// `L = Re(sum_k W_k result_k)`.
///
/// `real_first` selects the operand order. The tracked leaves live in a fresh
/// scoped CPU runtime, and the result must stay in that runtime.
fn check_mixed_dtype_gradient(
    label: &str,
    real_indices: &[DynIndex],
    real_data: &[f64],
    complex_indices: &[DynIndex],
    complex_data: &[Complex64],
    real_first: bool,
    apply: &dyn Fn(&IdxTensor, &IdxTensor) -> IdxTensor,
) {
    let runtime = scoped_eager_runtime();
    let real = tracked_real_leaf(&runtime, real_indices, real_data);
    let complex = tracked_complex_leaf(&runtime, complex_indices, complex_data);

    let result = if real_first {
        apply(&real, &complex)
    } else {
        apply(&complex, &real)
    };
    assert_eq!(
        result.try_materialized_inner().unwrap().runtime().id(),
        runtime.id(),
        "{label}: the mixed-dtype result left the scoped runtime"
    );

    let weight_data = gradient_weight(result.to_vec::<Complex64>().unwrap().len());
    let weight = IdxTensor::from_inner(
        result.indices().to_vec(),
        runtime
            .constant_from(
                NativeTensor::from_vec_col_major(dims_of(result.indices()), weight_data.clone())
                    .unwrap(),
            )
            .unwrap(),
    )
    .unwrap();

    crate::contract_pair(&result, &weight)
        .unwrap()
        .sum()
        .unwrap()
        .real_part()
        .backward()
        .unwrap();

    let grad_real = real.grad().unwrap().unwrap().to_vec::<f64>().unwrap();
    let grad_complex = complex
        .grad()
        .unwrap()
        .unwrap()
        .to_vec::<Complex64>()
        .unwrap();

    let forward = |real_data: &[f64], complex_data: &[Complex64]| -> f64 {
        let real = untracked_real_leaf(&runtime, real_indices, real_data);
        let complex = untracked_complex_leaf(&runtime, complex_indices, complex_data);
        let result = if real_first {
            apply(&real, &complex)
        } else {
            apply(&complex, &real)
        };
        weighted_real_loss(&result, &weight_data)
    };

    let step = 1.0e-6;
    let tol = 1.0e-6;
    for index in 0..real_data.len() {
        let mut plus = real_data.to_vec();
        let mut minus = real_data.to_vec();
        plus[index] += step;
        minus[index] -= step;
        let expected =
            (forward(&plus, complex_data) - forward(&minus, complex_data)) / (2.0 * step);
        assert!(
            (grad_real[index] - expected).abs() <= tol,
            "{label}: d/d(real[{index}]) = {}, finite difference {expected}",
            grad_real[index]
        );
    }

    for index in 0..complex_data.len() {
        let mut real_plus = complex_data.to_vec();
        let mut real_minus = complex_data.to_vec();
        real_plus[index].re += step;
        real_minus[index].re -= step;
        let expected_real =
            (forward(real_data, &real_plus) - forward(real_data, &real_minus)) / (2.0 * step);

        let mut imag_plus = complex_data.to_vec();
        let mut imag_minus = complex_data.to_vec();
        imag_plus[index].im += step;
        imag_minus[index].im -= step;
        let expected_imag =
            (forward(real_data, &imag_plus) - forward(real_data, &imag_minus)) / (2.0 * step);

        let actual = grad_complex[index];
        assert!(
            (actual.re - expected_real).abs() <= tol && (actual.im - expected_imag).abs() <= tol,
            "{label}: d/d(complex[{index}]) = {actual}, finite difference \
             {expected_real} + i {expected_imag}"
        );
    }
}

/// Run the gradient check for `f64 x c64` and `c64 x f64`.
fn check_both_operand_orders(
    label: &str,
    real_indices: &[DynIndex],
    real_data: &[f64],
    complex_indices: &[DynIndex],
    complex_data: &[Complex64],
    apply: &dyn Fn(&IdxTensor, &IdxTensor) -> IdxTensor,
) {
    check_mixed_dtype_gradient(
        &format!("{label}, f64 x c64"),
        real_indices,
        real_data,
        complex_indices,
        complex_data,
        true,
        apply,
    );
    check_mixed_dtype_gradient(
        &format!("{label}, c64 x f64"),
        real_indices,
        real_data,
        complex_indices,
        complex_data,
        false,
        apply,
    );
}

#[test]
fn mixed_dtype_pairwise_contraction_gradients_match_finite_differences() {
    let i = DynIndex::new_dyn(2);
    let j = DynIndex::new_dyn(3);
    let real_data = vec![0.7_f64, -1.3, 0.9, 1.1, -0.4, 2.0];
    let complex_data = vec![
        Complex64::new(0.5, 1.5),
        Complex64::new(-2.0, 0.25),
        Complex64::new(1.0, -0.75),
    ];
    check_both_operand_orders(
        "pairwise contraction",
        &[i, j.clone()],
        &real_data,
        std::slice::from_ref(&j),
        &complex_data,
        &|lhs, rhs| crate::contract_pair(lhs, rhs).unwrap(),
    );
}

#[test]
fn mixed_dtype_tensordot_gradients_match_finite_differences() {
    let i = DynIndex::new_dyn(2);
    let j = DynIndex::new_dyn(3);
    let real_data = vec![0.7_f64, -1.3, 0.9, 1.1, -0.4, 2.0];
    let complex_data = vec![
        Complex64::new(0.5, 1.5),
        Complex64::new(-2.0, 0.25),
        Complex64::new(1.0, -0.75),
    ];
    let pairs = [(j.clone(), j.clone())];
    check_both_operand_orders(
        "tensordot",
        &[i, j.clone()],
        &real_data,
        std::slice::from_ref(&j),
        &complex_data,
        &|lhs, rhs| crate::tensordot(lhs, rhs, &pairs).unwrap(),
    );
}

#[test]
fn mixed_dtype_outer_product_gradients_match_finite_differences() {
    let i = DynIndex::new_dyn(2);
    let j = DynIndex::new_dyn(3);
    let real_data = vec![0.7_f64, -1.3];
    let complex_data = vec![
        Complex64::new(0.5, 1.5),
        Complex64::new(-2.0, 0.25),
        Complex64::new(1.0, -0.75),
    ];
    check_both_operand_orders(
        "outer product",
        std::slice::from_ref(&i),
        &real_data,
        std::slice::from_ref(&j),
        &complex_data,
        &|lhs, rhs| crate::outer_product(lhs, rhs).unwrap(),
    );
}

fn dense_materialized(data: Vec<f64>, dims: [usize; 2]) -> (IdxTensor, Arc<Storage>) {
    let storage = Arc::new(Storage::from_dense_col_major(data, &dims).unwrap());
    let indices = dims.iter().map(|&d| DynIndex::new_dyn(d)).collect();
    (
        IdxTensor::from_storage(indices, Arc::clone(&storage)).unwrap(),
        storage,
    )
}

/// Same as `dense_materialized` for any storage scalar, for the dtype-dispatch tests.
fn dense_materialized_typed<T: tensor4all_tensorbackend::StorageScalar>(
    data: Vec<T>,
    dims: [usize; 2],
) -> IdxTensor {
    let storage = Arc::new(Storage::from_dense_col_major(data, &dims).unwrap());
    let indices = dims.iter().map(|&d| DynIndex::new_dyn(d)).collect();
    IdxTensor::from_storage(indices, storage).unwrap()
}

/// A dense `Materialized` payload is borrowed in place and no eager tensor is
/// built, the property `dense_host_values` has and `with_dense_slice` lacks.
#[test]
fn with_dense_host_slice_borrows_a_materialized_payload_without_a_runtime() {
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let (tensor, storage) = dense_materialized(data.clone(), [2, 3]);
    assert!(matches!(tensor.storage, IdxTensorStorage::Materialized(_)));

    let (borrowed, ptr, len) = tensor
        .with_dense_host_slice::<f64, _>(|values| (values.to_vec(), values.as_ptr(), values.len()))
        .unwrap();
    assert_eq!(borrowed, data);
    assert_eq!(borrowed, tensor.dense_host_values::<f64>().unwrap());
    let payload = <f64 as tensor4all_tensorbackend::StorageScalar>::payload_view(&storage)
        .unwrap()
        .unwrap();
    assert_eq!((ptr, len), (payload.as_ptr(), payload.len()));
    assert!(tensor.eager_cache.get().is_none(), "no runtime entered");

    // The reason for the new method: `with_dense_slice` materializes.
    tensor.with_dense_slice::<f64, _>(|_| ()).unwrap();
    assert!(tensor.eager_cache.get().is_some());
}

#[test]
fn with_dense_host_slice_matches_dense_host_values_for_every_storage_kind() {
    // Eager storage.
    let data = (0..12)
        .map(|i| Complex64::new(i as f64, -1.0))
        .collect::<Vec<_>>();
    let eager = IdxTensor::from_dense(
        vec![DynIndex::new_dyn(3), DynIndex::new_dyn(4)],
        data.clone(),
    )
    .unwrap();
    let values = eager
        .with_dense_host_slice::<Complex64, _>(<[Complex64]>::to_vec)
        .unwrap();
    assert_eq!(values, data);
    assert_eq!(values, eager.dense_host_values::<Complex64>().unwrap());

    // Diagonal `Materialized` storage: logical dense values, not the payload.
    let diag = IdxTensor::from_storage(
        vec![DynIndex::new_dyn(2), DynIndex::new_dyn(2)],
        Arc::new(Storage::from_diag_col_major(vec![1.0_f64, 2.0], 2).unwrap()),
    )
    .unwrap();
    let values = diag
        .with_dense_host_slice::<f64, _>(<[f64]>::to_vec)
        .unwrap();
    assert_eq!(values, vec![1.0, 0.0, 0.0, 2.0]);
    assert_eq!(values, diag.dense_host_values::<f64>().unwrap());
}

#[test]
fn with_dense_host_slice_rejects_a_dtype_mismatch() {
    let (tensor, _) = dense_materialized(vec![1.0, 2.0], [2, 1]);
    assert!(tensor
        .with_dense_host_slice::<Complex64, _>(<[Complex64]>::to_vec)
        .is_err());
    let eager = IdxTensor::from_dense(vec![DynIndex::new_dyn(2)], vec![1.0_f64, 2.0]).unwrap();
    assert!(eager
        .with_dense_host_slice::<Complex64, _>(<[Complex64]>::to_vec)
        .is_err());
}

#[test]
fn indices_are_unique_agrees_with_a_hash_set_across_the_scan_threshold() {
    for len in [0usize, 1, 2, 16, 17, 40] {
        let indices: Vec<DynIndex> = (0..len).map(|_| DynIndex::new_dyn(2)).collect();
        assert!(
            IdxTensor::indices_are_unique(&indices),
            "len {len} distinct"
        );
        if len >= 2 {
            // Repeat the first index in the last slot, then in the middle.
            let mut last = indices.clone();
            last[len - 1] = indices[0].clone();
            assert!(!IdxTensor::indices_are_unique(&last), "len {len} last");
            let mut middle = indices.clone();
            middle[len / 2] = indices[len / 2 - 1].clone();
            assert!(!IdxTensor::indices_are_unique(&middle), "len {len} middle");
        }
    }
}

#[test]
fn owned_session_publication_matches_the_copying_publication() {
    use tenferro::Tensor as NativeTensor;
    let i = DynIndex::new_dyn(2);
    let j = DynIndex::new_dyn(3);
    let data = vec![1.5_f64, -2.0, 3.25, 4.0, 5.0, 6.0];
    let native = NativeTensor::from_vec_col_major(vec![2, 3], data.clone()).unwrap();
    let copied =
        IdxTensor::publish_dense_session_result(vec![i.clone(), j.clone()], &native).unwrap();
    let owned =
        IdxTensor::publish_dense_session_result_owned(vec![i.clone(), j.clone()], native).unwrap();
    assert_eq!(owned.indices(), copied.indices());
    assert_eq!(owned.to_vec::<f64>().unwrap(), data);
    assert_eq!(
        owned.to_vec::<f64>().unwrap(),
        copied.to_vec::<f64>().unwrap()
    );
}

#[test]
fn owned_session_publication_reports_the_validating_constructor_errors() {
    use tenferro::Tensor as NativeTensor;
    let i = DynIndex::new_dyn(2);
    let j = DynIndex::new_dyn(3);
    // Dimension mismatch.
    let native = NativeTensor::from_vec_col_major(vec![2, 3], vec![0.0_f64; 6]).unwrap();
    let owned_error =
        IdxTensor::publish_dense_session_result_owned(vec![i.clone(), i.clone()], native)
            .unwrap_err();
    let native = NativeTensor::from_vec_col_major(vec![2, 3], vec![0.0_f64; 6]).unwrap();
    let copied_error =
        IdxTensor::publish_dense_session_result(vec![i.clone(), i.clone()], &native).unwrap_err();
    assert_eq!(owned_error.to_string(), copied_error.to_string());
    // Repeated index with matching dims.
    let native = NativeTensor::from_vec_col_major(vec![2, 2], vec![0.0_f64; 4]).unwrap();
    let owned_error =
        IdxTensor::publish_dense_session_result_owned(vec![i.clone(), i.clone()], native)
            .unwrap_err();
    assert!(owned_error.to_string().contains("unique"), "{owned_error}");
    // Rank mismatch.
    let native = NativeTensor::from_vec_col_major(vec![2, 3], vec![0.0_f64; 6]).unwrap();
    assert!(IdxTensor::publish_dense_session_result_owned(vec![i, j.clone(), j], native).is_err());
}

/// Allocation-level guard for the two borrowed dense-host routes (#1214).
mod dense_host_borrow {
    use super::*;
    use std::alloc::{GlobalAlloc, Layout, System};

    /// Allocations at least this large can only be a source-sized payload copy or
    /// the required output buffer; per-element coordinate vectors are far smaller.
    const LARGE: usize = 1 << 18;

    struct CountingAllocator;
    thread_local! {
        /// (total bytes, largest single allocation, large-allocation count).
        static ALLOCATIONS: Cell<(usize, usize, usize)> = const { Cell::new((0, 0, 0)) };
    }

    // SAFETY: every method forwards the caller's allocation to `System` unchanged,
    // so ownership and layout stay with the system allocator; `record` only bumps
    // a thread-local counter and never touches the pointer.
    unsafe impl GlobalAlloc for CountingAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            record(layout.size());
            unsafe { System.alloc(layout) }
        }
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }
        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            record(new_size);
            unsafe { System.realloc(ptr, layout, new_size) }
        }
    }

    #[global_allocator]
    static ALLOCATOR: CountingAllocator = CountingAllocator;

    fn record(bytes: usize) {
        let _ = ALLOCATIONS.try_with(|cell| {
            let (total, largest, large) = cell.get();
            cell.set((
                total + bytes,
                largest.max(bytes),
                large + usize::from(bytes >= LARGE),
            ));
        });
    }

    fn allocations_during<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
        ALLOCATIONS.with(|cell| cell.set((0, 0, 0)));
        let out = f();
        let (total, largest, large) = ALLOCATIONS.with(Cell::get);
        (out, total, largest, large)
    }

    #[test]
    fn stack_host_borrows_each_dense_materialized_payload() {
        let data: Vec<f64> = (0..256 * 256).map(|i| i as f64).collect();
        let (tensor, _storage) = dense_materialized(data, [256, 256]);
        let batch = DynIndex::new_dyn(1);
        let mut result_indices = tensor.indices().to_vec();
        result_indices.insert(0, batch);
        let (out, _total, _largest, large) = allocations_during(|| {
            IdxTensor::stack_host::<f64>(&[&tensor], &[256, 256], 0, result_indices).unwrap()
        });
        assert_eq!(out.dims(), vec![1, 256, 256]);
        // One is the required output; a second may be the storage move. An input
        // copy would add one more per input tensor.
        assert!(
            large <= 1,
            "stack made {large} allocations of at least {LARGE} bytes for one 524288-byte output: an input was copied"
        );
    }
    macro_rules! check_gather {
        ($ty:ty, $value:expr) => {{
            let data: Vec<$ty> = (0..256 * 256).map($value).collect();
            let tensor = dense_materialized_typed(data, [256, 256]);
            let target = DynIndex::new_dyn(1);
            let source_bytes = 256 * 256 * size_of::<$ty>();
            let (out, _total, largest, _large) =
                allocations_during(|| tensor.gather_dense_host(0, &[7], target).unwrap());
            assert_eq!(out.dims(), vec![1, 256]);
            assert!(
                largest < source_bytes / 4,
                "{} gather allocated {largest} bytes at once (source {source_bytes}): the payload was copied",
                stringify!($ty)
            );
        }};
    }

    #[test]
    fn gather_dense_host_borrows_a_dense_materialized_payload() {
        check_gather!(f64, |i: usize| i as f64);
        check_gather!(f32, |i: usize| i as f32);
        check_gather!(Complex64, |i: usize| Complex64::new(i as f64, 1.0));
        check_gather!(Complex32, |i: usize| Complex32::new(i as f32, 1.0));
    }

    /// Slack for index lists and tensor headers; no payload copy fits in it.
    const METADATA_BYTES: usize = 1 << 14;

    /// Run one session operation and check what it allocates against its output.
    fn session_output_bytes<T: TensorElement + tensor4all_tensorbackend::StorageScalar>(
        copies: usize,
        operation: impl FnOnce(
            &mut tensor4all_tensorbackend::explicit::Session<'_>,
        ) -> std::result::Result<IdxTensor, IdxTensorError>,
    ) -> Vec<T> {
        let mut engine = tensor4all_tensorbackend::CpuEngine::serial();
        let mut session = tensor4all_tensorbackend::explicit::Session::new(&mut engine);
        let (out, total, _, _) = allocations_during(|| operation(&mut session).unwrap());
        let values = out.dense_host_values::<T>().unwrap();
        let output_bytes = values.len() * size_of::<T>();
        assert!(
            total <= copies * output_bytes + METADATA_BYTES,
            "allocated {total} bytes for a {output_bytes}-byte output"
        );
        values
    }

    /// Indexed operations on a session read a dense host payload in place (#1883).
    fn check_session_indexed_operations<T>(value: impl Fn(usize) -> T)
    where
        T: TensorElement + tensor4all_tensorbackend::StorageScalar + PartialEq + std::fmt::Debug,
    {
        use crate::{
            index_select_on_session, select_indices_on_session, stack_along_new_index_on_session,
        };
        let dims = [64usize, 32, 48];
        let data: Vec<T> = (0..dims.iter().product()).map(value).collect();
        let at = |i: usize, j: usize, k: usize| data[i + dims[0] * (j + dims[1] * k)];
        let indices = dims.map(DynIndex::new_dyn);
        let tensor = IdxTensor::from_dense_compact(indices.to_vec(), data.clone()).unwrap();
        let positions = [7usize, 8, 9, 3];

        for axis in 0..3 {
            let target = DynIndex::new_dyn(positions.len());
            let gathered = session_output_bytes::<T>(1, |session| {
                index_select_on_session(session, &tensor, &indices[axis], target, &positions)
            });
            let mut out_dims = dims;
            out_dims[axis] = positions.len();
            let mut expected = Vec::new();
            for k in 0..out_dims[2] {
                for j in 0..out_dims[1] {
                    for i in 0..out_dims[0] {
                        let mut source = [i, j, k];
                        source[axis] = positions[source[axis]];
                        expected.push(at(source[0], source[1], source[2]));
                    }
                }
            }
            assert_eq!(gathered, expected, "index_select on axis {axis}");

            let selected = session_output_bytes::<T>(1, |session| {
                select_indices_on_session(session, &tensor, &indices[axis..=axis], &[7])
            });
            out_dims[axis] = 1;
            let mut expected = Vec::new();
            for k in 0..out_dims[2] {
                for j in 0..out_dims[1] {
                    for i in 0..out_dims[0] {
                        let mut source = [i, j, k];
                        source[axis] = 7;
                        expected.push(at(source[0], source[1], source[2]));
                    }
                }
            }
            assert_eq!(selected, expected, "select_indices on axis {axis}");
        }

        // Two selected axes around a kept one, and every axis at once.
        let outer = [indices[2].clone(), indices[0].clone()];
        let selected = session_output_bytes::<T>(1, |session| {
            select_indices_on_session(session, &tensor, &outer, &[5, 6])
        });
        let expected: Vec<T> = (0..dims[1]).map(|j| at(6, j, 5)).collect();
        assert_eq!(selected, expected);
        let selected = session_output_bytes::<T>(1, |session| {
            select_indices_on_session(session, &tensor, &indices, &[1, 2, 3])
        });
        assert_eq!(selected, vec![at(1, 2, 3)]);

        // Stacking shares its operands; the largest allocation is the output.
        let mut engine = tensor4all_tensorbackend::CpuEngine::serial();
        let mut session = tensor4all_tensorbackend::explicit::Session::new(&mut engine);
        let (stacked, _, _, large) = allocations_during(|| {
            stack_along_new_index_on_session(
                &mut session,
                &[&tensor, &tensor],
                DynIndex::new_dyn(2),
                -1,
            )
            .unwrap()
        });
        assert_eq!(large, 1, "stacking copied an operand");
        assert_eq!(
            stacked.dense_host_values::<T>().unwrap(),
            [data.clone(), data.clone()].concat()
        );
    }

    #[test]
    fn session_indexed_operations_read_a_dense_host_payload_in_place() {
        check_session_indexed_operations::<f64>(|i| i as f64);
        check_session_indexed_operations::<Complex64>(|i| Complex64::new(i as f64, 1.0));
    }

    /// Session kernels borrow contiguous dense host operands (#1883).
    fn check_session_kernels<T>(value: impl Fn(usize) -> T)
    where
        T: TensorElement + tensor4all_tensorbackend::StorageScalar,
    {
        use crate::{
            concatenate_along_index_on_session, conj_on_session, contract_pair_on_session,
            contract_with_options_on_session, dense_values_on_session, inner_product_on_session,
            norm_on_session, permute_on_session, sum_on_session, PairwiseContractionOptions,
        };
        const N: usize = 256;
        let operand_bytes = N * N * size_of::<T>();
        let [i, j] = [N, N].map(DynIndex::new_dyn);
        let dense = |indices: Vec<DynIndex>| {
            let len = indices.iter().map(|index| index.dim()).product();
            IdxTensor::from_dense_compact(indices, (0..len).map(&value).collect::<Vec<T>>())
                .unwrap()
        };
        let matrix = dense(vec![i.clone(), j.clone()]);
        let (left, right) = (dense(vec![i.clone()]), dense(vec![j.clone()]));
        let mut engine = tensor4all_tensorbackend::CpuEngine::serial();
        let mut session = tensor4all_tensorbackend::explicit::Session::new(&mut engine);
        let mut check = |name: &str, copies: usize, run: &mut dyn FnMut(&mut _)| {
            // The first run fills the engine's buffer pool.
            run(&mut session);
            let ((), total, _, _) = allocations_during(|| run(&mut session));
            assert!(
                total < copies * operand_bytes + operand_bytes / 2,
                "{name} allocated {total} bytes; an operand has {operand_bytes}, \
                 and {copies} may be written"
            );
        };

        check("pair", 0, &mut |session| {
            let options = PairwiseContractionOptions::new();
            contract_pair_on_session(session, &matrix, &right, options).unwrap();
        });
        check("two operands", 0, &mut |session| {
            contract_with_options_on_session(session, &[&matrix, &right], Default::default())
                .unwrap();
        });
        check("three operands", 0, &mut |session| {
            let operands = [&left, &matrix, &right];
            contract_with_options_on_session(session, &operands, Default::default()).unwrap();
        });
        check("sum", 0, &mut |session| {
            sum_on_session(session, &matrix).unwrap();
        });
        check("norm", 0, &mut |session| {
            norm_on_session(session, &matrix).unwrap();
        });
        // A complex left operand is conjugated into one temporary.
        let conjugated = usize::from(matrix.is_c64());
        check("inner product", conjugated, &mut |session| {
            inner_product_on_session(session, &matrix, &matrix).unwrap();
        });
        check("permute", 1, &mut |session| {
            permute_on_session(session, &matrix, &[1, 0]).unwrap();
        });
        check("conj", 1, &mut |session| {
            conj_on_session(session, &matrix).unwrap();
        });
        check("dense values", 1, &mut |session| {
            dense_values_on_session::<T>(session, &matrix, matrix.indices()).unwrap();
        });
        let joined = DynIndex::new_dyn(2 * N);
        check("concatenate", 2, &mut |session| {
            concatenate_along_index_on_session(
                session,
                &[&matrix, &matrix],
                &[j.clone(), j.clone()],
                joined.clone(),
            )
            .unwrap();
        });
    }

    #[test]
    fn session_kernels_read_dense_host_operands_in_place() {
        check_session_kernels::<f64>(|i| (i % 7) as f64);
        check_session_kernels::<Complex64>(|i| Complex64::new((i % 7) as f64, 1.0));
    }
}

#[test]
fn min_nonzero_abs_skips_zeros_and_keeps_subnormals() {
    let i = DynIndex::new_dyn(4);
    let real = IdxTensor::from_dense(
        vec![i.clone()],
        vec![0.0, -f64::MAX, f64::from_bits(1), 2.0],
    )
    .unwrap();
    assert_eq!(real.min_nonzero_abs().unwrap(), Some(f64::from_bits(1)));

    // The modulus of a complex element counts, not its smallest part. With
    // a zero part it is exact.
    let complex = IdxTensor::from_dense(
        vec![i.clone()],
        vec![
            Complex64::new(0.0, 0.0),
            Complex64::new(3.0, 4.0),
            Complex64::new(0.0, -1.5),
            Complex64::new(0.0, -2.0),
        ],
    )
    .unwrap();
    assert_eq!(complex.min_nonzero_abs().unwrap(), Some(1.5));

    // With two nonzero parts it is a lower bound within a few ulps: 3 + 4i
    // has modulus exactly 5, reported just below it.
    let rounded = IdxTensor::from_dense(
        vec![i.clone()],
        vec![
            Complex64::new(3.0, 4.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 0.0),
        ],
    )
    .unwrap();
    let value = rounded.min_nonzero_abs().unwrap().unwrap();
    assert!(
        (5.0 - 3.0 * 5.0 * f64::EPSILON..5.0).contains(&value),
        "{value}"
    );

    // hypot(7u, 3u) rounds sqrt(58) u up to 8u (u the smallest subnormal);
    // the bound stays below the true modulus, so floor(log2) is -1072.
    let u = f64::from_bits(1);
    let subnormal = IdxTensor::from_dense(
        vec![i.clone()],
        vec![
            Complex64::new(7.0 * u, 3.0 * u),
            Complex64::new(1.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 0.0),
        ],
    )
    .unwrap();
    // hypot gives 8u; two ulps below is 6u, but max(|re|, |im|) = 7u is
    // larger and still below the true modulus sqrt(58) u ~ 7.6u, in [4u, 8u).
    assert_eq!(subnormal.min_nonzero_abs().unwrap(), Some(7.0 * u));

    let zero = IdxTensor::from_dense(vec![i.clone()], vec![0.0_f64; 4]).unwrap();
    assert_eq!(zero.min_nonzero_abs().unwrap(), None);

    let nan = IdxTensor::from_dense(vec![i], vec![1.0, f64::NAN, 0.0, 2.0]).unwrap();
    assert!(nan.min_nonzero_abs().is_err());
}

#[test]
fn min_nonzero_abs_keeps_the_smallest_complex_subnormals_nonzero() {
    // (entry, expected bound, true modulus). For u + iu and u + 2iu, hypot
    // returns u and 2u, and two ulps below those is 0; the bound must stay
    // positive (max(|re|, |im|)) and below the true modulus, with the same
    // floor(log2).
    let u = f64::from_bits(1);
    let i = DynIndex::new_dyn(1);
    for (entry, expected, modulus) in [
        (Complex64::new(u, u), u, 2f64.sqrt()),
        (Complex64::new(u, 2.0 * u), 2.0 * u, 5f64.sqrt()),
        (Complex64::new(7.0 * u, 3.0 * u), 7.0 * u, 58f64.sqrt()),
    ] {
        let tensor = IdxTensor::from_dense(vec![i.clone()], vec![entry]).unwrap();
        let value = tensor.min_nonzero_abs().unwrap();
        assert_eq!(value, Some(expected), "{entry:e}");
        // The true modulus is `modulus * u`; compare in units of u.
        let value = value.unwrap() / u;
        assert!(value > 0.0 && value <= modulus, "{entry:e}: {value} u");
        assert_eq!(value.log2().floor(), modulus.log2().floor(), "{entry:e}");
    }
}

#[test]
fn component_range_pins_zero_nan_compact_complex_and_single_scan() {
    use crate::TensorVectorSpace;

    let range_and_reads = |tensor: &IdxTensor| {
        EAGER_PAYLOAD_READS.with(|reads| reads.set(0));
        let result = TensorVectorSpace::component_range(tensor);
        (result, EAGER_PAYLOAD_READS.with(Cell::get))
    };

    let i = DynIndex::new_dyn(3);
    let j = DynIndex::new_dyn(3);

    // Zero tensors (dense real with -0.0, dense complex, compact diagonal)
    // report `(0.0, None)` in a single payload scan.
    let zero_real = IdxTensor::from_dense(vec![i.clone()], vec![0.0_f64, -0.0, 0.0]).unwrap();
    let (res, reads) = range_and_reads(&zero_real);
    assert_eq!(res.unwrap(), (0.0, None));
    assert_eq!(reads, 1);

    let zero_complex = IdxTensor::from_dense(
        vec![i.clone()],
        vec![
            Complex64::new(0.0, -0.0),
            Complex64::new(-0.0, 0.0),
            Complex64::new(0.0, 0.0),
        ],
    )
    .unwrap();
    let (res, reads) = range_and_reads(&zero_complex);
    assert_eq!(res.unwrap(), (0.0, None));
    assert_eq!(reads, 1);

    let zero_diag =
        IdxTensor::from_diag(vec![i.clone(), j.clone()], vec![0.0_f64, -0.0, 0.0]).unwrap();
    assert!(zero_diag.is_diag());
    let (res, reads) = range_and_reads(&zero_diag);
    assert_eq!(res.unwrap(), (0.0, None));
    assert_eq!(reads, 1);

    // NaN tensors (real, complex re/im, alongside Inf, compact diagonal) fail
    // with `NaNInput` in a single payload scan.
    let nan_cases = [
        IdxTensor::from_dense(vec![i.clone()], vec![0.0, f64::NAN, 1.0]).unwrap(),
        IdxTensor::from_dense(vec![i.clone()], vec![f64::INFINITY, f64::NAN, 0.0]).unwrap(),
        IdxTensor::from_dense(
            vec![i.clone()],
            vec![
                Complex64::new(0.0, 0.0),
                Complex64::new(f64::NAN, 1.0),
                Complex64::new(2.0, 0.0),
            ],
        )
        .unwrap(),
        IdxTensor::from_dense(
            vec![i.clone()],
            vec![
                Complex64::new(0.0, 0.0),
                Complex64::new(1.0, f64::NAN),
                Complex64::new(2.0, 0.0),
            ],
        )
        .unwrap(),
        IdxTensor::from_diag(vec![i.clone(), j.clone()], vec![1.0, f64::NAN, 0.0]).unwrap(),
    ];
    for tensor in &nan_cases {
        let (res, reads) = range_and_reads(tensor);
        assert!(
            matches!(
                res,
                Err(IdxTensorError::NaNInput {
                    operation: "component_range"
                })
            ),
            "expected NaNInput for component_range, got {res:?}"
        );
        assert_eq!(reads, 1);
    }

    // Compact complex diagonal payload with very different real and imaginary
    // magnitudes: both extreme parts are reported directly (unlike `hypot`-based
    // moduli, which hide the tiny imaginary part next to the huge real part).
    let huge = 2.0_f64.powi(600);
    let tiny = 2.0_f64.powi(-600);
    let compact_complex = IdxTensor::from_diag(
        vec![i.clone(), j.clone()],
        vec![
            Complex64::new(huge, -tiny),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 1.0),
        ],
    )
    .unwrap();
    assert!(compact_complex.is_diag());
    let (res, reads) = range_and_reads(&compact_complex);
    assert_eq!(res.unwrap(), (huge, Some(tiny)));
    assert_eq!(reads, 1);

    // Subnormal imaginary part next to unit real part on a compact complex
    // diagonal: `min_nonzero_abs` sees modulus `1.0`, while `component_range`
    // exposes the subnormal part.
    let subnormal = f64::from_bits(1);
    let compact_subnormal = IdxTensor::from_diag(
        vec![i.clone(), j.clone()],
        vec![
            Complex64::new(1.0, subnormal),
            Complex64::new(0.0, -4.0),
            Complex64::new(0.0, 0.0),
        ],
    )
    .unwrap();
    assert!(compact_subnormal.is_diag());
    assert_eq!(compact_subnormal.min_nonzero_abs().unwrap(), Some(1.0));
    let (res, reads) = range_and_reads(&compact_subnormal);
    assert_eq!(res.unwrap(), (4.0, Some(subnormal)));
    assert_eq!(reads, 1);

    // Non-NaN infinity reports `(INFINITY, Some(smallest))`.
    let inf_tensor =
        IdxTensor::from_dense(vec![i.clone()], vec![f64::INFINITY, 0.0, -0.25]).unwrap();
    let (res, reads) = range_and_reads(&inf_tensor);
    assert_eq!(res.unwrap(), (f64::INFINITY, Some(0.25)));
    assert_eq!(reads, 1);

    // Context-scoped `component_range_in` matches on a CPU execution context.
    let ctx = ExecutionContext::Cpu(
        crate::legacy::default_cpu_execution_context().expect("default CPU context"),
    );
    assert_eq!(
        TensorVectorSpace::component_range_in(&compact_complex, &ctx).unwrap(),
        (huge, Some(tiny))
    );
    assert_eq!(
        TensorVectorSpace::component_range_in(&zero_real, &ctx).unwrap(),
        (0.0, None)
    );
}

/// A context-scoped structured contraction of host-only operands runs on the
/// caller's context and returns a value owned by it, not by the process-global
/// runtime (#1403); the values match the context-free route.
#[test]
fn structured_host_contraction_in_context_stays_in_that_context() {
    use tensor4all_tensorbackend::CpuExecutionContext;

    let backend = tensor4all_tensorbackend::CpuBackend::with_threads(1).expect("1T CPU backend");
    let context = Arc::new(CpuExecutionContext::from_backend(backend));
    let execution = ExecutionContext::Cpu(Arc::clone(&context));
    let i = DynIndex::new_dyn(3);
    let j = DynIndex::new_dyn(3);
    let k = DynIndex::new_dyn(3);
    let diag = |values: Vec<f64>| Arc::new(Storage::new_diag(values).unwrap());
    let lhs =
        IdxTensor::from_storage(vec![i.clone(), j.clone()], diag(vec![1.0, 2.0, 3.0])).unwrap();
    let rhs =
        IdxTensor::from_storage(vec![j.clone(), k.clone()], diag(vec![4.0, 5.0, 6.0])).unwrap();
    assert!(
        lhs.storage.eager().is_none() && rhs.storage.eager().is_none(),
        "precondition: host-only compact operands take the native route"
    );

    let scoped = lhs
        .try_contract_pairwise_default_with_options_in(
            &rhs,
            PairwiseContractionOptions::new(),
            &execution,
        )
        .unwrap();
    let runtime = scoped
        .storage
        .eager()
        .expect("the result wraps an eager payload")
        .runtime();
    assert_eq!(runtime.id(), context.eager_runtime().unwrap().id());

    let implicit = lhs
        .try_contract_pairwise_default_with_options(&rhs, PairwiseContractionOptions::new())
        .unwrap();
    assert_eq!(
        scoped.to_vec::<f64>().unwrap(),
        implicit.to_vec::<f64>().unwrap()
    );
}

mod scalar_context;

/// Bit-identity of the strided `permute_host_col_major` against the
/// per-element implementation it replaced (#1538).
mod permute_host_col_major_strided {
    use super::*;

    /// The previous per-element implementation, kept verbatim as the oracle.
    fn permute_host_col_major_reference<T: Copy>(
        data: &[T],
        dims: &[usize],
        perm: &[usize],
    ) -> anyhow::Result<Vec<T>> {
        let new_dims: Vec<usize> = perm.iter().map(|&axis| dims[axis]).collect();
        let len = checked_product(&new_dims)?;
        if len == 0 {
            return Ok(Vec::new());
        }
        let strides = IdxTensor::col_major_strides(dims)?;
        let mut output = Vec::with_capacity(len);
        for linear in 0..len {
            let coordinates = IdxTensor::col_major_coordinates(linear, &new_dims);
            let mut source_coordinates = vec![0usize; dims.len()];
            for (new_axis, &old_axis) in perm.iter().enumerate() {
                source_coordinates[old_axis] = coordinates[new_axis];
            }
            let offset = IdxTensor::col_major_offset(&source_coordinates, &strides)?;
            output.push(*data.get(offset).ok_or_else(|| {
                anyhow::anyhow!("column-major permutation read offset {offset} is out of bounds")
            })?);
        }
        Ok(output)
    }

    fn permutations(n: usize) -> Vec<Vec<usize>> {
        fn go(prefix: &mut Vec<usize>, used: &mut [bool], out: &mut Vec<Vec<usize>>) {
            if prefix.len() == used.len() {
                out.push(prefix.clone());
                return;
            }
            for axis in 0..used.len() {
                if !used[axis] {
                    used[axis] = true;
                    prefix.push(axis);
                    go(prefix, used, out);
                    prefix.pop();
                    used[axis] = false;
                }
            }
        }
        let mut out = Vec::new();
        go(&mut Vec::new(), &mut vec![false; n], &mut out);
        out
    }

    /// Tiny xorshift so the random permutations are seeded and dependency-free.
    struct XorShift(u64);
    impl XorShift {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn shuffled(&mut self, n: usize) -> Vec<usize> {
            let mut perm: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                perm.swap(i, (self.next() % (i as u64 + 1)) as usize);
            }
            perm
        }
    }

    /// Element `i` is a distinct f64 bit pattern; some are -0.0 or subnormal.
    fn f64_value(i: usize) -> f64 {
        match i % 7 {
            0 => -0.0,
            1 => f64::from_bits(i as u64 + 1), // subnormal
            _ => i as f64 * 0.5 - 3.25,
        }
    }

    fn f64_data(len: usize) -> Vec<f64> {
        (0..len).map(f64_value).collect()
    }

    fn c64_data(len: usize) -> Vec<Complex64> {
        (0..len)
            .map(|i| Complex64::new(f64_value(i), f64_value(len - i)))
            .collect()
    }

    fn i64_data(len: usize) -> Vec<i64> {
        (0..len).map(|i| i as i64 * 31 - 7).collect()
    }

    /// Compare new and reference bit for bit on all dtypes; returns comparisons made.
    fn check(dims: &[usize], perm: &[usize]) -> usize {
        let len: usize = dims.iter().product();

        let data = f64_data(len);
        let new = IdxTensor::permute_host_col_major(&data, dims, perm).unwrap();
        let old = permute_host_col_major_reference(&data, dims, perm).unwrap();
        assert_eq!(new.len(), old.len(), "dims {dims:?} perm {perm:?}");
        for (a, b) in new.iter().zip(&old) {
            assert_eq!(a.to_bits(), b.to_bits(), "f64 dims {dims:?} perm {perm:?}");
        }

        let data = c64_data(len);
        let new = IdxTensor::permute_host_col_major(&data, dims, perm).unwrap();
        let old = permute_host_col_major_reference(&data, dims, perm).unwrap();
        assert_eq!(new.len(), old.len(), "dims {dims:?} perm {perm:?}");
        for (a, b) in new.iter().zip(&old) {
            assert_eq!(a.re.to_bits(), b.re.to_bits(), "c64 {dims:?} {perm:?}");
            assert_eq!(a.im.to_bits(), b.im.to_bits(), "c64 {dims:?} {perm:?}");
        }

        let data = i64_data(len);
        let new = IdxTensor::permute_host_col_major(&data, dims, perm).unwrap();
        let old = permute_host_col_major_reference(&data, dims, perm).unwrap();
        assert_eq!(new, old, "i64 dims {dims:?} perm {perm:?}");
        3
    }

    #[test]
    fn matches_reference_for_every_permutation_up_to_rank_four() {
        let full = [2usize, 3, 4, 5];
        let mut dim_sets: Vec<Vec<usize>> = (1..=4).map(|r| full[..r].to_vec()).collect();
        dim_sets.extend([
            vec![1, 3, 1, 5],
            vec![4, 1, 2, 1],
            vec![1, 1, 1, 1],
            vec![3, 1],
            vec![5, 0, 2, 3],
            vec![0, 4],
            vec![2, 3, 0],
        ]);
        let mut comparisons = 0;
        for dims in &dim_sets {
            for perm in permutations(dims.len()) {
                comparisons += check(dims, &perm);
            }
        }
        // 4 prefixes (1+2+6+24 perms) + 3x24 + 2 + 24 + 2 + 6 = 33+72+34 perms, 3 dtypes each.
        assert_eq!(comparisons, 3 * (33 + 72 + 2 + 24 + 2 + 6));
    }

    #[test]
    fn matches_reference_for_seeded_random_permutations_at_rank_five_and_six() {
        let mut rng = XorShift(0x9E37_79B9_7F4A_7C15);
        let mut comparisons = 0;
        for dims in [
            vec![2usize, 3, 2, 4, 3],
            vec![3, 1, 2, 2, 4],
            vec![2, 3, 2, 1, 3, 2],
            vec![2, 2, 3, 2, 2, 3],
        ] {
            for _ in 0..40 {
                let perm = rng.shuffled(dims.len());
                comparisons += check(&dims, &perm);
            }
        }
        assert_eq!(comparisons, 4 * 40 * 3);
    }

    #[test]
    fn identity_and_rank_zero_are_copies() {
        let data = f64_data(24);
        let out = IdxTensor::permute_host_col_major(&data, &[2, 3, 4], &[0, 1, 2]).unwrap();
        assert_eq!(out, data);
        let out = IdxTensor::permute_host_col_major(&[7.5_f64], &[], &[]).unwrap();
        assert_eq!(out, vec![7.5]);
    }

    #[test]
    fn rejects_invalid_input() {
        let data = f64_data(6);
        // wrong data length (short and long)
        assert!(IdxTensor::permute_host_col_major(&data[..5], &[2, 3], &[1, 0]).is_err());
        assert!(IdxTensor::permute_host_col_major(&data, &[2, 2], &[1, 0]).is_err());
        // not a permutation: duplicate, out of range, wrong length
        assert!(IdxTensor::permute_host_col_major(&data, &[2, 3], &[0, 0]).is_err());
        assert!(IdxTensor::permute_host_col_major(&data, &[2, 3], &[0, 2]).is_err());
        assert!(IdxTensor::permute_host_col_major(&data, &[2, 3], &[0]).is_err());
        // the old implementation also rejects a short buffer
        assert!(permute_host_col_major_reference(&data[..5], &[2, 3], &[1, 0]).is_err());
    }

    #[test]
    fn host_dense_permuted_matches_permute_indices_then_to_vec() {
        let dims = [3usize, 2, 4];
        let indices: Vec<DynIndex> = dims.iter().map(|&d| DynIndex::new_dyn(d)).collect();
        let tensor = IdxTensor::from_dense(indices.clone(), f64_data(24)).unwrap();
        let new_order = vec![indices[2].clone(), indices[0].clone(), indices[1].clone()];

        let (new_dims, values) = tensor.host_dense_permuted::<f64>(&new_order).unwrap();
        let reference = tensor.permute_indices(&new_order).unwrap();
        assert_eq!(new_dims, vec![4, 3, 2]);
        assert_eq!(new_dims, reference.dims());
        let expected = reference.to_vec::<f64>().unwrap();
        assert_eq!(values.len(), expected.len());
        for (a, b) in values.iter().zip(&expected) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn host_dense_permuted_on_materialized_storage_matches_reference() {
        let dims = [3usize, 2, 4];
        let indices: Vec<DynIndex> = dims.iter().map(|&d| DynIndex::new_dyn(d)).collect();
        let storage =
            tensor4all_tensorbackend::Storage::from_dense_col_major(f64_data(24), &dims).unwrap();
        let tensor = IdxTensor::from_storage(indices.clone(), storage.into()).unwrap();
        let new_order = vec![indices[2].clone(), indices[0].clone(), indices[1].clone()];

        let (new_dims, values) = tensor.host_dense_permuted::<f64>(&new_order).unwrap();
        let reference = tensor.permute_indices(&new_order).unwrap();
        assert_eq!(new_dims, vec![4, 3, 2]);
        let expected = reference.to_vec::<f64>().unwrap();
        assert_eq!(values, expected);
    }

    #[test]
    fn contract_pair_on_session_rank_above_stack_rank() {
        use crate::defaults::contract_pair_on_session;
        use crate::PairwiseContractionOptions;
        use tensor4all_tensorbackend::{CpuBackend, CpuExecutionContext};

        let shared = DynIndex::new_dyn(2);
        let mut lhs_indices: Vec<DynIndex> = (0..16).map(|_| DynIndex::new_dyn(1)).collect();
        lhs_indices.push(shared.clone());
        let mut rhs_indices: Vec<DynIndex> = vec![shared];
        rhs_indices.extend((0..16).map(|_| DynIndex::new_dyn(1)));

        let lhs = IdxTensor::from_dense(lhs_indices, vec![2.0_f64, 3.0]).unwrap();
        let rhs = IdxTensor::from_dense(rhs_indices, vec![5.0_f64, 7.0]).unwrap();

        let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1).unwrap());
        let product = context
            .with_concrete_session(|session| {
                contract_pair_on_session(session, &lhs, &rhs, PairwiseContractionOptions::default())
            })
            .unwrap()
            .unwrap();
        assert_eq!(product.indices().len(), 32);
        assert_eq!(product.to_vec::<f64>().unwrap(), vec![31.0]);
    }
}

mod vector_ops;

/// A batched diagonal, the form of an SRC prefix at a site without outputs, is
/// expanded by the session column operations (#1883).
fn check_structured_session_columns<T>(value: impl Fn(usize) -> T)
where
    T: TensorElement + tensor4all_tensorbackend::StorageScalar + PartialEq + std::fmt::Debug,
{
    use crate::{
        concatenate_along_index_on_session, contract_pair_on_session, index_select_on_session,
        PairwiseContractionOptions,
    };
    let mut engine = tensor4all_tensorbackend::CpuEngine::serial();
    let mut session = tensor4all_tensorbackend::explicit::Session::new(&mut engine);
    let legs = [3, 3].map(DynIndex::new_dyn);
    let batch = DynIndex::new_dyn(4);
    let diagonal = IdxTensor::from_diag(legs.to_vec(), (1..4).map(&value).collect()).unwrap();
    let columns =
        IdxTensor::from_dense(vec![batch.clone()], (5..9).map(&value).collect::<Vec<T>>()).unwrap();
    let options = PairwiseContractionOptions::new;
    let structured =
        contract_pair_on_session(&mut session, &diagonal, &columns, options()).unwrap();
    assert_eq!(structured.storage_kind(), StorageKind::Structured);
    let all = structured.dense_host_values::<T>().unwrap();

    let middle = DynIndex::new_dyn(2);
    let selected =
        index_select_on_session(&mut session, &structured, &batch, middle.clone(), &[1, 2])
            .unwrap();
    let selected_values = selected.dense_host_values::<T>().unwrap();
    assert_eq!(selected_values, all[9..27]);

    let joined = concatenate_along_index_on_session(
        &mut session,
        &[&structured, &selected],
        &[batch, middle],
        DynIndex::new_dyn(6),
    )
    .unwrap();
    assert_eq!(
        joined.dense_host_values::<T>().unwrap(),
        [all, selected_values].concat()
    );
}

#[test]
fn session_column_operations_expand_a_structured_operand() {
    check_structured_session_columns::<f64>(|k| k as f64);
    check_structured_session_columns::<Complex64>(|k| Complex64::new(k as f64, 0.5));
}
