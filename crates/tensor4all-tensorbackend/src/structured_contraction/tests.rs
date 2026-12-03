use super::*;
use crate::context::{CpuBackend, CpuExecutionContext};
use crate::tenferro_bridge::{einsum_native_tensor_reads_in, einsum_native_tensors_in};
use num_complex::Complex64;
use tenferro::DType;
use tenferro_cpu::CpuEngine;

fn layout(dims: &[usize], classes: &[usize]) -> StructuredLayout {
    StructuredLayout::new(dims.to_vec(), classes.to_vec()).unwrap()
}

/// Deterministic values that are not dyadic, so a different summation order
/// shows up in the low bits.
fn values(len: usize, seed: u64) -> Vec<f64> {
    (0..len as u64)
        .map(|n| {
            let mixed = (n + 1)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(seed * 40_503)
                % 10_007;
            mixed as f64 / 997.0 - 5.0
        })
        .collect()
}

fn complex_values(len: usize, seed: u64) -> Vec<Complex64> {
    values(len, seed)
        .into_iter()
        .zip(values(len, seed + 17))
        .map(|(re, im)| Complex64::new(re, im))
        .collect()
}

fn context() -> CpuExecutionContext {
    CpuExecutionContext::from_backend(CpuBackend::with_threads(1).unwrap())
}

fn bits(tensor: &NativeTensor) -> Vec<u64> {
    match tensor.dtype() {
        DType::F64 => tensor
            .as_slice::<f64>()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect(),
        DType::C64 => tensor
            .as_slice::<Complex64>()
            .unwrap()
            .iter()
            .flat_map(|value| [value.re.to_bits(), value.im.to_bits()])
            .collect(),
        other => panic!("unexpected result dtype {other:?}"),
    }
}

#[test]
fn plans_diag_diag_partial_as_diag_output() {
    let plan = StructuredContractionPlan::new(
        &[layout(&[3, 3], &[0, 0]), layout(&[3, 3], &[0, 0])],
        &[vec![0, 1], vec![1, 2]],
        &[0, 2],
    )
    .unwrap();
    assert_eq!(plan.output_axis_classes(), &[0, 0]);
    assert_eq!(plan.output_payload_roots().len(), 1);
}

#[test]
fn plans_general_structured_output_classes() {
    let plan = StructuredContractionPlan::new(
        &[
            layout(&[2, 2, 3], &[0, 0, 1]),
            layout(&[3, 5, 5], &[0, 1, 1]),
        ],
        &[vec![0, 1, 2], vec![2, 3, 4]],
        &[0, 1, 3, 4],
    )
    .unwrap();
    assert_eq!(plan.output_axis_classes(), &[0, 0, 1, 1]);
    assert_eq!(plan.output_payload_dims(), &[2, 5]);
}

#[test]
fn detects_payload_repeated_labels() {
    let plan = StructuredContractionPlan::new(
        &[layout(&[3, 3], &[0, 1]), layout(&[3, 3], &[0, 0])],
        &[vec![0, 1], vec![0, 1]],
        &[],
    )
    .unwrap();
    assert_eq!(plan.operand_class_roots(0), Some(&[0, 0][..]));
    assert_eq!(plan.operand_class_roots(1), Some(&[0][..]));
}

#[test]
fn rejects_inconsistent_layouts_and_labels() {
    let invalid = |result: Result<StructuredContractionPlan>| {
        assert!(matches!(
            result.unwrap_err(),
            StructuredContractionError::Invalid { .. }
        ));
    };
    assert!(matches!(
        StructuredLayout::new(vec![3], vec![0, 0]).unwrap_err(),
        StructuredContractionError::Invalid { .. }
    ));
    assert!(StructuredLayout::new(vec![3, 2], vec![0, 0]).is_err());
    assert!(StructuredLayout::new(vec![3, 3], vec![1, 0]).is_err());

    let dense = layout(&[3, 2], &[0, 1]);
    // Operand and label counts differ.
    invalid(StructuredContractionPlan::new(
        std::slice::from_ref(&dense),
        &[],
        &[],
    ));
    // A label list shorter than its operand.
    invalid(StructuredContractionPlan::new(
        std::slice::from_ref(&dense),
        &[vec![0]],
        &[0],
    ));
    // One label with two dimensions.
    invalid(StructuredContractionPlan::new(
        std::slice::from_ref(&dense),
        &[vec![0, 0]],
        &[0],
    ));
    // A diagonal of extent 3 tied to the extent-2 axis of the dense operand.
    invalid(StructuredContractionPlan::new(
        &[dense.clone(), layout(&[3, 3], &[0, 0])],
        &[vec![0, 1], vec![1, 2]],
        &[0, 2],
    ));
    // An output label absent from the inputs.
    invalid(StructuredContractionPlan::new(
        &[dense],
        &[vec![0, 1]],
        &[7],
    ));
}

#[test]
fn rejects_payloads_that_do_not_match_the_plan() {
    let diag = Storage::new_diag(vec![1.0_f64, 2.0]).unwrap();
    let plan = StructuredContractionPlan::new(
        &[layout(&[2, 2], &[0, 0]), layout(&[2, 2], &[0, 1])],
        &[vec![0, 1], vec![1, 2]],
        &[0, 2],
    )
    .unwrap();
    let mut exec = CpuEngine::serial();

    let count = contract_structured(&[CompactPayload::Storage(&diag)], &plan, &mut exec);
    assert!(matches!(
        count.unwrap_err(),
        StructuredContractionError::Invalid { .. }
    ));

    // The second operand's layout has two payload axes; a diagonal has one.
    let rank = contract_structured(
        &[
            CompactPayload::Storage(&diag),
            CompactPayload::Storage(&diag),
        ],
        &plan,
        &mut exec,
    );
    let error = rank.unwrap_err();
    assert!(matches!(error, StructuredContractionError::Invalid { .. }));
    assert!(error.to_string().contains("payload 1 has rank 1"));

    // Right rank, wrong extent: the plan was built for a length-2 diagonal.
    // Here the dense operand's length-2 axis would make the einsum fail later
    // with a backend error; the shape check reports `Invalid` up front.
    let long_diag = Storage::new_diag(vec![1.0_f64, 2.0, 3.0]).unwrap();
    let dense = Storage::from_dense_col_major(vec![1.0_f64, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let shape = contract_structured(
        &[
            CompactPayload::Storage(&long_diag),
            CompactPayload::Storage(&dense),
        ],
        &plan,
        &mut exec,
    );
    let error = shape.unwrap_err();
    assert!(matches!(error, StructuredContractionError::Invalid { .. }));
    assert!(error
        .to_string()
        .contains("payload 0 has shape [3] but its layout expects [2]"));

    // A single diagonal operand has no other axis to disagree with: without the
    // shape check this returned `Ok` with a payload of shape [3].
    let alone = StructuredContractionPlan::new(&[layout(&[2, 2], &[0, 0])], &[vec![0, 1]], &[0, 1])
        .unwrap();
    let error =
        contract_structured(&[CompactPayload::Storage(&long_diag)], &alone, &mut exec).unwrap_err();
    assert!(matches!(error, StructuredContractionError::Invalid { .. }));
    assert!(error
        .to_string()
        .contains("payload 0 has shape [3] but its layout expects [2]"));

    // A strided storage is checked from its metadata, before it is copied.
    let strided =
        Storage::new_structured(vec![1.0_f64; 6], vec![2, 3], vec![3, 1], vec![0, 1]).unwrap();
    let error = contract_structured(
        &[
            CompactPayload::Storage(&diag),
            CompactPayload::Storage(&strided),
        ],
        &plan,
        &mut exec,
    )
    .unwrap_err();
    assert!(matches!(error, StructuredContractionError::Invalid { .. }));
    assert!(error
        .to_string()
        .contains("payload 1 has shape [2, 3] but its layout expects [2, 2]"));
}

#[test]
fn a_later_malformed_payload_is_reported_before_earlier_payload_work() {
    // Operand 0 ties both of its axes to one label, so it needs a diagonal
    // extraction; as a bool tensor (which, unlike integers, is not widened to
    // f64) that step fails with a backend error, raised before the engine is
    // called. Operand 1 has the wrong extent. Checking every shape first
    // reports operand 1, so this pins the error precedence of the preflight;
    // it does not observe engine calls.
    let plan = StructuredContractionPlan::new(
        &[layout(&[2, 2], &[0, 1]), layout(&[2, 2], &[0, 0])],
        &[vec![0, 0], vec![0, 1]],
        &[],
    )
    .unwrap();
    let flags =
        NativeTensor::from_vec_col_major(vec![2, 2], vec![true, false, false, true]).unwrap();
    let long_diag = Storage::new_diag(vec![1.0_f64, 2.0, 3.0]).unwrap();
    let error = contract_structured(
        &[
            CompactPayload::Read(TensorRead::from_tensor(&flags)),
            CompactPayload::Storage(&long_diag),
        ],
        &plan,
        &mut CpuEngine::serial(),
    )
    .unwrap_err();
    assert!(
        matches!(error, StructuredContractionError::Invalid { .. }),
        "{error}"
    );
    assert!(error
        .to_string()
        .contains("payload 1 has shape [3] but its layout expects [2]"));
}

#[test]
fn trace_extracts_the_payload_diagonal_exactly() {
    // sum_n A[n, n] * w[n] with integer data, so the value is exact.
    let a =
        Storage::from_dense_col_major((1..=9).map(f64::from).collect::<Vec<_>>(), &[3, 3]).unwrap();
    let w = Storage::new_diag(vec![1.0_f64, -2.0, 3.0]).unwrap();
    let plan = StructuredContractionPlan::new(
        &[layout(&[3, 3], &[0, 1]), layout(&[3, 3], &[0, 0])],
        &[vec![0, 1], vec![0, 1]],
        &[],
    )
    .unwrap();
    let result = contract_structured(
        &[CompactPayload::Storage(&a), CompactPayload::Storage(&w)],
        &plan,
        &mut CpuEngine::serial(),
    )
    .unwrap();
    assert!(result.shape().is_empty());
    assert_eq!(
        result.as_slice::<f64>().unwrap(),
        &[1.0 - 2.0 * 5.0 + 3.0 * 9.0]
    );
}

#[test]
fn borrowed_reads_and_strided_storage_give_the_same_result() {
    // A(i, j) stored row-major (non-contiguous in column-major order) is
    // copied once; the same values as a column-major read are borrowed.
    let row_major = vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    let strided = Storage::new_structured(row_major, vec![2, 3], vec![3, 1], vec![0, 1]).unwrap();
    let col_major =
        NativeTensor::from_vec_col_major(vec![2, 3], vec![1.0_f64, 4.0, 2.0, 5.0, 3.0, 6.0])
            .unwrap();
    let w = Storage::new_diag(vec![1.0_f64, 10.0, 100.0]).unwrap();
    let plan = StructuredContractionPlan::new(
        &[layout(&[2, 3], &[0, 1]), layout(&[3, 3], &[0, 0])],
        &[vec![0, 1], vec![1, 2]],
        &[0, 2],
    )
    .unwrap();
    let mut exec = CpuEngine::serial();

    let from_storage = contract_structured(
        &[
            CompactPayload::Storage(&strided),
            CompactPayload::Storage(&w),
        ],
        &plan,
        &mut exec,
    )
    .unwrap();
    let from_read = contract_structured(
        &[
            CompactPayload::Read(TensorRead::from_tensor(&col_major)),
            CompactPayload::Storage(&w),
        ],
        &plan,
        &mut exec,
    )
    .unwrap();
    assert_eq!(from_storage.shape(), &[2, 3]);
    assert_eq!(
        from_storage.as_slice::<f64>().unwrap(),
        &[1.0, 4.0, 20.0, 50.0, 300.0, 600.0]
    );
    assert_eq!(bits(&from_storage), bits(&from_read));
}

/// The route this module replaced in `tensor4all-core`: diagonal extraction
/// through `einsum_native_tensors_in` and the payload einsum through
/// `einsum_native_tensor_reads_in`, both on a context.
fn contract_through_context_route(
    ctx: &CpuExecutionContext,
    payloads: &[&Storage],
    plan: &StructuredContractionPlan,
) -> NativeTensor {
    let mut owned = Vec::new();
    let mut labels = Vec::new();
    for (operand, storage) in payloads.iter().enumerate() {
        let roots = plan.operand_class_roots(operand).unwrap().to_vec();
        let mut input = storage_payload_native_read_input(storage).unwrap();
        let mut current = roots.clone();
        while let Some((axis_a, axis_b)) = first_duplicate_pair(&current) {
            let mut ids: Vec<usize> = (0..current.len()).collect();
            ids[axis_b] = ids[axis_a];
            let out: Vec<usize> = ids
                .iter()
                .enumerate()
                .filter_map(|(axis, &id)| (axis != axis_b).then_some(id))
                .collect();
            let tensor = input.as_read().tensor_view().unwrap().duplicate().unwrap();
            let extracted =
                einsum_native_tensors_in(ctx, &[(&tensor, ids.as_slice())], &out).unwrap();
            input = NativeTensorReadInput::Owned(extracted);
            current.remove(axis_b);
        }
        owned.push(input);
        labels.push(current);
    }
    let operands = owned
        .iter()
        .zip(labels.iter())
        .map(|(input, labels)| (input, labels.as_slice()))
        .collect::<Vec<_>>();
    einsum_native_tensor_reads_in(ctx, &operands, plan.output_payload_roots()).unwrap()
}

/// Same values, same bits as the context route of `tensor4all-core` that this
/// module replaced, for one dtype and for mixed `f64`/`c64` operands, with and
/// without diagonal extraction (tensor4all-rs#1380 PR 2 acceptance: the
/// surviving implementation keeps its summation order).
#[test]
fn matches_the_replaced_context_route_bitwise() {
    let (a, r, b) = (7, 13, 5);
    let ctx = context();

    let usv_plan = StructuredContractionPlan::new(
        &[
            layout(&[a, r], &[0, 1]),
            layout(&[r, r], &[0, 0]),
            layout(&[r, b], &[0, 1]),
        ],
        &[vec![0, 1], vec![1, 2], vec![2, 3]],
        &[0, 3],
    )
    .unwrap();
    let s = Storage::new_diag(values(r, 1)).unwrap();
    let u_real = Storage::from_dense_col_major(values(a * r, 2), &[a, r]).unwrap();
    let v_real = Storage::from_dense_col_major(values(r * b, 3), &[r, b]).unwrap();
    let u_complex = Storage::from_dense_col_major(complex_values(a * r, 4), &[a, r]).unwrap();
    let v_complex = Storage::from_dense_col_major(complex_values(r * b, 5), &[r, b]).unwrap();
    let s_complex = Storage::new_diag(complex_values(r, 6)).unwrap();

    let trace_plan = StructuredContractionPlan::new(
        &[layout(&[r, r], &[0, 1]), layout(&[r, r], &[0, 0])],
        &[vec![0, 1], vec![0, 1]],
        &[],
    )
    .unwrap();
    let square_real = Storage::from_dense_col_major(values(r * r, 7), &[r, r]).unwrap();
    let square_complex = Storage::from_dense_col_major(complex_values(r * r, 8), &[r, r]).unwrap();

    let cases: [(&str, &StructuredContractionPlan, Vec<&Storage>); 6] = [
        ("usv f64", &usv_plan, vec![&u_real, &s, &v_real]),
        (
            "usv c64",
            &usv_plan,
            vec![&u_complex, &s_complex, &v_complex],
        ),
        ("usv c64 x f64", &usv_plan, vec![&u_complex, &s, &v_complex]),
        ("trace f64", &trace_plan, vec![&square_real, &s]),
        ("trace c64", &trace_plan, vec![&square_complex, &s_complex]),
        ("trace c64 x f64", &trace_plan, vec![&square_complex, &s]),
    ];
    for (name, plan, storages) in cases {
        let payloads = storages
            .iter()
            .map(|storage| CompactPayload::Storage(storage))
            .collect::<Vec<_>>();
        let new = ctx
            .with_session(|engine| contract_structured(&payloads, plan, engine))
            .unwrap()
            .unwrap();
        let old = contract_through_context_route(&ctx, &storages, plan);
        assert_eq!(new.dtype(), old.dtype(), "{name}");
        assert_eq!(new.shape(), old.shape(), "{name}");
        assert_eq!(bits(&new), bits(&old), "{name}");
    }
}
