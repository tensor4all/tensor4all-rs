//! An implicit eager entry nested inside the process-global CPU engine borrow.
//!
//! The implicit frontend uses the process-global default CPU context's engine.
//! While that engine is already borrowed on this thread, a nested entry must be
//! reported as the typed re-entry error instead of waiting for the engine.

use std::sync::Arc;

use num_complex::Complex64;
use tensor4all_core::{
    factorize_in, outer_product, AnyScalar, DynIndex, ExecutionContext, FactorizeOptions,
    IdxTensor, IdxTensorError,
};
use tensor4all_tensorbackend::{
    with_default_backend, CpuBackend, CpuExecutionContext, CpuExecutionContextError,
    ExecutionContextEntryError,
};

#[test]
fn implicit_entry_inside_the_default_engine_borrow_reports_reentered() {
    let i = DynIndex::new_dyn(2);
    let j = DynIndex::new_dyn(2);
    let tensor =
        IdxTensor::from_dense(vec![i.clone(), j.clone()], vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();

    let error = with_default_backend(|_engine| {
        tensor
            .permute(&[1, 0])
            .expect_err("an implicit eager entry cannot re-enter the borrowed default engine")
    });

    match error {
        IdxTensorError::EngineEntry {
            source: ExecutionContextEntryError::Cpu(CpuExecutionContextError::Reentered),
        } => {}
        other => panic!("expected the typed re-entry refusal, got {other:?}"),
    }
}

/// A context-aware factorization runs on the caller's engine even while the
/// process-global default engine is borrowed on the same thread.
#[test]
fn context_factorization_runs_while_the_default_engine_is_borrowed() {
    let context = ExecutionContext::Cpu(Arc::new(CpuExecutionContext::from_backend(
        CpuBackend::with_threads(1).unwrap(),
    )));
    let i = DynIndex::new_dyn(4);
    let j = DynIndex::new_dyn(3);
    let data: Vec<f64> = (0..12).map(|value| value as f64).collect();
    let tensor = IdxTensor::from_dense_in(&context, vec![i.clone(), j.clone()], data).unwrap();

    for options in [FactorizeOptions::qr(), FactorizeOptions::svd()] {
        let result = with_default_backend(|_engine| {
            factorize_in(&tensor, std::slice::from_ref(&i), &options, &context)
                .expect("the context factorization must not reach the borrowed default engine")
        });
        assert!(result.rank > 0);
        assert_eq!(result.left.dims()[0], 4);
        assert_eq!(result.right.dims().last().copied(), Some(3));
    }
}

/// Dense outer products and scalings with a change of dtype do not enter the
/// engine, so threads that work on independent tensors do not wait for each
/// other (#1906). An entry would be refused here, because this thread already
/// holds the engine that the operands' runtime belongs to.
#[test]
fn dense_outer_product_and_scale_run_while_their_engine_is_borrowed() {
    let context = Arc::new(CpuExecutionContext::from_backend(
        CpuBackend::with_threads(1).unwrap(),
    ));
    let execution = ExecutionContext::Cpu(Arc::clone(&context));
    let (i, j) = (DynIndex::new_dyn(2), DynIndex::new_dyn(1));
    let core = vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -4.0)];
    let onehot = vec![0.0_f64, 1.0];
    let alpha = AnyScalar::new_complex(2.0, -1.0);
    let check = |core: &IdxTensor, ones: &IdxTensor, onehot: &IdxTensor| {
        for product in [outer_product(core, ones), outer_product(ones, core)] {
            let product = product.expect("a dense outer product needs no engine");
            assert_eq!(
                product.dense_host_values::<Complex64>().unwrap(),
                core.dense_host_values::<Complex64>().unwrap()
            );
        }
        let scaled = onehot
            .scale(alpha.clone())
            .expect("a dense scaling needs no engine");
        assert_eq!(
            scaled.dense_host_values::<Complex64>().unwrap(),
            vec![Complex64::new(0.0, 0.0), Complex64::new(2.0, -1.0)]
        );
        // The engine is really held: an operation that enters it is refused.
        assert!(matches!(
            outer_product(core, ones).unwrap().permute(&[1, 0]),
            Err(IdxTensorError::EngineEntry {
                source: ExecutionContextEntryError::Cpu(CpuExecutionContextError::Reentered),
            })
        ));
    };

    let owned = (
        IdxTensor::from_dense_in(&execution, vec![i.clone()], core.clone()).unwrap(),
        IdxTensor::from_dense_in(&execution, vec![j.clone()], vec![1.0_f64]).unwrap(),
        IdxTensor::from_dense_in(&execution, vec![i.clone()], onehot.clone()).unwrap(),
    );
    context
        .with_session(|_engine| check(&owned.0, &owned.1, &owned.2))
        .unwrap();
    outer_product(&owned.0, &owned.1)
        .unwrap()
        .validate_context(&execution)
        .unwrap();

    let global = (
        IdxTensor::from_dense(vec![i.clone()], core).unwrap(),
        IdxTensor::from_dense(vec![j], vec![1.0_f64]).unwrap(),
        IdxTensor::from_dense(vec![i], onehot).unwrap(),
    );
    with_default_backend(|_engine| check(&global.0, &global.1, &global.2));
}

/// Above 512 KiB both operations need the engine, so the documented limit
/// decides whether a thread that already holds the engine gets a result.
#[test]
fn large_outer_product_and_scale_are_refused_while_their_engine_is_borrowed() {
    let context = Arc::new(CpuExecutionContext::from_backend(
        CpuBackend::with_threads(1).unwrap(),
    ));
    let execution = ExecutionContext::Cpu(Arc::clone(&context));
    let one = IdxTensor::from_dense_in(
        &execution,
        vec![DynIndex::new_dyn(1)],
        vec![Complex64::new(1.0, 0.0)],
    )
    .unwrap();
    // 2^15 Complex64 values are exactly 512 KiB.
    for (len, succeeds) in [(1 << 15, true), ((1 << 15) + 1, false)] {
        let real =
            IdxTensor::from_dense_in(&execution, vec![DynIndex::new_dyn(len)], vec![1.0_f64; len])
                .unwrap();
        let results = context
            .with_session(|_engine| {
                [
                    outer_product(&real, &one),
                    real.scale(AnyScalar::new_complex(0.0, 1.0)),
                ]
            })
            .unwrap();
        for result in results {
            match result {
                Ok(_) => assert!(succeeds, "{len} values"),
                Err(error) => assert!(
                    !succeeds
                        && matches!(
                            error,
                            IdxTensorError::EngineEntry {
                                source: ExecutionContextEntryError::Cpu(
                                    CpuExecutionContextError::Reentered
                                ),
                            }
                        ),
                    "{len} values: {error:?}"
                ),
            }
        }
    }
}
