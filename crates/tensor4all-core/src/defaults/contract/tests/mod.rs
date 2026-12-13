use super::*;
use crate::defaults::{Index, TagSet};
use crate::TensorContractionLike;
use num_complex::Complex64;
use std::time::Duration;
use tensor4all_tensorbackend::StorageKind;

fn make_test_tensor(shape: &[usize], ids: &[u64]) -> IdxTensor {
    let indices: Vec<DynIndex> = ids
        .iter()
        .zip(shape.iter())
        .map(|(&id, &dim)| Index::new(DynId(id), dim))
        .collect();
    let total_size: usize = shape.iter().product();
    let data: Vec<Complex64> = (0..total_size)
        .map(|i| Complex64::new(i as f64, 0.0))
        .collect();
    IdxTensor::from_dense(indices, data).unwrap()
}

fn make_test_tensor_from_data(
    shape: &[usize],
    indices: Vec<DynIndex>,
    data: Vec<f64>,
) -> IdxTensor {
    assert_eq!(shape.iter().product::<usize>(), data.len());
    assert_eq!(shape.len(), indices.len());
    IdxTensor::from_dense(indices, data).unwrap()
}

fn col_major_offset(coords: &[usize], dims: &[usize]) -> usize {
    let mut stride = 1usize;
    let mut offset = 0usize;
    for (&coord, &dim) in coords.iter().zip(dims.iter()) {
        assert!(coord < dim);
        offset += coord * stride;
        stride *= dim;
    }
    offset
}

// ========================================================================
// contract tests
// ========================================================================

#[test]
fn test_contract_empty() {
    let tensors: Vec<&IdxTensor> = vec![];
    let result = contract(&tensors);
    assert!(result.is_err());
}

#[test]
fn test_contract_single() {
    let tensor = make_test_tensor(&[2, 3], &[1, 2]);
    let result = contract(&[&tensor]).unwrap();
    assert_eq!(result.dims(), tensor.dims());
}

#[test]
fn test_contract_pair_nary_entry() {
    // A[i,j] * B[j,k] -> C[i,k]
    let a = make_test_tensor(&[2, 3], &[1, 2]); // i=1, j=2
    let b = make_test_tensor(&[3, 4], &[2, 3]); // j=2, k=3
    let result = contract(&[&a, &b]).unwrap();
    assert_eq!(result.dims(), vec![2, 4]); // i, k
}

#[test]
fn test_contract_default_entry_rejects_disconnected_inputs() {
    let i = DynIndex::new_dyn(2);
    let j = DynIndex::new_dyn(3);

    let a = IdxTensor::from_dense(vec![i], vec![1.0_f64, 2.0]).unwrap();
    let b = IdxTensor::from_dense(vec![j], vec![3.0_f64, 4.0, 5.0]).unwrap();

    let err = contract(&[&a, &b]).unwrap_err();
    assert!(err.to_string().contains("Disconnected"));
}

#[test]
fn test_contract_same_id_different_tags_is_disconnected() {
    let id = DynId(90);
    let site = Index::new_with_tags(id, 2, TagSet::from_str("site").unwrap());
    let link = Index::new_with_tags(id, 2, TagSet::from_str("link").unwrap());

    let a = IdxTensor::from_dense(vec![site], vec![1.0_f64, 2.0]).unwrap();
    let b = IdxTensor::from_dense(vec![link], vec![3.0_f64, 4.0]).unwrap();

    let err = contract(&[&a, &b]).unwrap_err();
    assert!(err.to_string().contains("Disconnected"));
}

#[test]
fn test_outer_product_is_explicit_disconnected_entry() {
    let i = DynIndex::new_dyn(2);
    let j = DynIndex::new_dyn(3);

    let a = IdxTensor::from_dense(vec![i.clone()], vec![1.0_f64, 2.0]).unwrap();
    let b = IdxTensor::from_dense(vec![j.clone()], vec![3.0_f64, 4.0, 5.0]).unwrap();

    let result = outer_product(&a, &b).unwrap();
    assert_eq!(result.indices(), &[i, j]);
    assert_eq!(
        result.to_vec::<f64>().unwrap(),
        vec![3.0, 6.0, 4.0, 8.0, 5.0, 10.0]
    );
}

#[test]
fn test_contract_diag_diag_partial_preserves_diagonal_storage() {
    let i = Index::new(DynId(1), 3);
    let j = Index::new(DynId(2), 3);
    let k = Index::new(DynId(3), 3);

    let a = IdxTensor::from_diag(vec![i.clone(), j.clone()], vec![1.0_f64, 2.0, 3.0]).unwrap();
    let b = IdxTensor::from_diag(vec![j, k.clone()], vec![4.0_f64, 5.0, 6.0]).unwrap();

    let result = contract(&[&a, &b]).unwrap();

    assert_eq!(result.dims(), vec![3, 3]);
    assert!(result.is_diag());
    assert_eq!(
        result.to_storage().unwrap().storage_kind(),
        StorageKind::Diagonal
    );

    let expected = IdxTensor::from_diag(vec![i, k], vec![4.0_f64, 10.0, 18.0]).unwrap();
    assert!(result.isapprox(&expected, 1e-12, 0.0).unwrap());
}

#[test]
fn test_contract_three() {
    // A[i,j] * B[j,k] * C[k,l] -> D[i,l]
    let a = make_test_tensor(&[2, 3], &[1, 2]); // i=1, j=2
    let b = make_test_tensor(&[3, 4], &[2, 3]); // j=2, k=3
    let c = make_test_tensor(&[4, 5], &[3, 4]); // k=3, l=4
    let result = contract(&[&a, &b, &c]).unwrap();
    let mut sorted_dims = result.dims();
    sorted_dims.sort();
    assert_eq!(sorted_dims, vec![2, 5]); // i=2, l=5
}

#[test]
fn test_contract_four() {
    // A[i,j] * B[j,k] * C[k,l] * D[l,m] -> E[i,m]
    let a = make_test_tensor(&[2, 3], &[1, 2]);
    let b = make_test_tensor(&[3, 4], &[2, 3]);
    let c = make_test_tensor(&[4, 5], &[3, 4]);
    let d = make_test_tensor(&[5, 6], &[4, 5]);
    let result = contract(&[&a, &b, &c, &d]).unwrap();
    let mut sorted_dims = result.dims();
    sorted_dims.sort();
    assert_eq!(sorted_dims, vec![2, 6]); // i=2, m=6
}

#[test]
fn test_outer_product_matrix_matrix() {
    // A[i,j] * B[k,l] (no common indices) -> outer product C[i,j,k,l]
    let a = make_test_tensor(&[2, 3], &[1, 2]);
    let b = make_test_tensor(&[4, 5], &[3, 4]);
    let result = outer_product(&a, &b).unwrap();
    let result_dims = result.dims();
    let total_elements: usize = result_dims.iter().product();
    assert_eq!(total_elements, 2 * 3 * 4 * 5);
    assert_eq!(result_dims.len(), 4);
}

#[test]
fn test_outer_product_vector_vector() {
    // A[i] * B[j] (no common indices) -> outer product C[i,j]
    let a = make_test_tensor(&[2], &[1]); // i=1
    let b = make_test_tensor(&[3], &[2]); // j=2
    let result = outer_product(&a, &b).unwrap();
    let result_dims = result.dims();
    let total_elements: usize = result_dims.iter().product();
    assert_eq!(total_elements, 2 * 3);
    assert_eq!(result.dims().len(), 2);
}

#[test]
fn test_contract_disconnected_error() {
    let a = make_test_tensor(&[2, 3], &[1, 2]);
    let b = make_test_tensor(&[4, 5], &[3, 4]);
    let result = contract(&[&a, &b]);
    assert!(result.is_err());
    assert!(result
        .unwrap_err()
        .to_string()
        .to_lowercase()
        .contains("disconnected"));
}

#[test]
fn test_contract_with_options_retains_shared_batch_index() {
    let batch = Index::new(DynId(10), 2);
    let i = Index::new(DynId(11), 2);
    let k = Index::new(DynId(12), 3);
    let j = Index::new(DynId(13), 2);

    let a = make_test_tensor_from_data(
        &[2, 2, 3],
        vec![batch.clone(), i.clone(), k.clone()],
        (1..=12).map(|x| x as f64).collect(),
    );
    let b = make_test_tensor_from_data(
        &[2, 3, 2],
        vec![batch.clone(), k.clone(), j.clone()],
        (1..=12).map(|x| 0.5 * x as f64).collect(),
    );

    let retain_indices = [batch.clone()];
    let options = ContractionOptions::new().with_retain_indices(&retain_indices);
    let result = contract_with_options(&[&a, &b], options).unwrap();

    assert_eq!(result.indices(), &[batch.clone(), i.clone(), j.clone()]);
    assert_eq!(result.dims(), vec![2, 2, 2]);

    let a_data = a.to_vec::<f64>().unwrap();
    let b_data = b.to_vec::<f64>().unwrap();
    let a_dims = a.dims();
    let b_dims = b.dims();
    let mut expected = Vec::new();
    for j_idx in 0..2 {
        for i_idx in 0..2 {
            for b_idx in 0..2 {
                let mut sum = 0.0;
                for k_idx in 0..3 {
                    let a_offset = col_major_offset(&[b_idx, i_idx, k_idx], &a_dims);
                    let b_offset = col_major_offset(&[b_idx, k_idx, j_idx], &b_dims);
                    sum += a_data[a_offset] * b_data[b_offset];
                }
                expected.push(sum);
            }
        }
    }

    assert_eq!(result.to_vec::<f64>().unwrap(), expected);

    let trait_result = IdxTensor::contract_retaining_indices(&[&a, &b], &[batch]).unwrap();
    assert_eq!(trait_result.indices(), result.indices());
    assert_eq!(trait_result.to_vec::<f64>().unwrap(), expected);
}

#[test]
fn test_tensor_contract_with_options_retains_shared_index() {
    let batch = Index::new(DynId(60), 2);
    let i = Index::new(DynId(61), 2);
    let k = Index::new(DynId(62), 3);
    let j = Index::new(DynId(63), 2);

    let a = make_test_tensor_from_data(
        &[2, 2, 3],
        vec![batch.clone(), i.clone(), k.clone()],
        vec![1.0; 12],
    );
    let b = make_test_tensor_from_data(
        &[2, 3, 2],
        vec![batch.clone(), k.clone(), j.clone()],
        vec![1.0; 12],
    );

    let result = contract_pair_with_options(
        &a,
        &b,
        ContractionOptions::new().with_retain_indices(std::slice::from_ref(&batch)),
    )
    .unwrap();

    assert_eq!(result.indices(), &[batch, i, j]);
    assert_eq!(result.dims(), vec![2, 2, 2]);
    assert_eq!(result.to_vec::<f64>().unwrap(), vec![3.0; 8]);
}

#[test]
fn test_contract_retains_exact_same_id_prime_index() {
    let batch = Index::new(DynId(64), 2);
    let batch_prime = batch.prime();
    let k = Index::new(DynId(65), 3);

    let a = make_test_tensor_from_data(
        &[2, 2, 3],
        vec![batch.clone(), batch_prime.clone(), k.clone()],
        vec![1.0; 12],
    );
    let b = make_test_tensor_from_data(
        &[2, 2, 3],
        vec![batch.clone(), batch_prime.clone(), k.clone()],
        vec![1.0; 12],
    );

    let retain_indices = [batch_prime.clone()];
    let options = ContractionOptions::new().with_retain_indices(&retain_indices);
    let result = contract_with_options(&[&a, &b], options).unwrap();

    assert_eq!(result.indices(), &[batch_prime]);
    assert_eq!(result.dims(), vec![2]);
    assert_eq!(result.to_vec::<f64>().unwrap(), vec![6.0, 6.0]);
}

#[test]
fn test_contract_with_options_supports_three_way_retained_label() {
    let batch = Index::new(DynId(20), 2);
    let i = Index::new(DynId(21), 2);
    let j = Index::new(DynId(22), 3);
    let k = Index::new(DynId(23), 2);

    let a = make_test_tensor_from_data(
        &[2, 2],
        vec![batch.clone(), i.clone()],
        vec![1.0, 2.0, 3.0, 4.0],
    );
    let b = make_test_tensor_from_data(
        &[2, 3],
        vec![batch.clone(), j.clone()],
        vec![5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
    );
    let c = make_test_tensor_from_data(
        &[2, 2],
        vec![batch.clone(), k.clone()],
        vec![11.0, 12.0, 13.0, 14.0],
    );

    let retain_indices = [batch.clone()];
    let options = ContractionOptions::new().with_retain_indices(&retain_indices);
    let result = contract_with_options(&[&a, &b, &c], options).unwrap();

    assert_eq!(
        result.indices(),
        &[batch.clone(), i.clone(), j.clone(), k.clone()]
    );
    assert_eq!(result.dims(), vec![2, 2, 3, 2]);

    let a_data = a.to_vec::<f64>().unwrap();
    let b_data = b.to_vec::<f64>().unwrap();
    let c_data = c.to_vec::<f64>().unwrap();
    let a_dims = a.dims();
    let b_dims = b.dims();
    let c_dims = c.dims();
    let mut expected = Vec::new();
    for k_idx in 0..2 {
        for j_idx in 0..3 {
            for i_idx in 0..2 {
                for batch_idx in 0..2 {
                    let a_offset = col_major_offset(&[batch_idx, i_idx], &a_dims);
                    let b_offset = col_major_offset(&[batch_idx, j_idx], &b_dims);
                    let c_offset = col_major_offset(&[batch_idx, k_idx], &c_dims);
                    expected.push(a_data[a_offset] * b_data[b_offset] * c_data[c_offset]);
                }
            }
        }
    }

    assert_eq!(result.to_vec::<f64>().unwrap(), expected);
}

#[test]
fn test_contract_with_options_errors_for_missing_retained_index() {
    let i = Index::new(DynId(30), 2);
    let j = Index::new(DynId(31), 3);
    let missing = Index::new(DynId(32), 2);

    let a = make_test_tensor_from_data(&[2], vec![i.clone()], vec![1.0, 2.0]);
    let b = make_test_tensor_from_data(&[3], vec![j.clone()], vec![3.0, 4.0, 5.0]);

    let retain_indices = [missing];
    let options = ContractionOptions::new().with_retain_indices(&retain_indices);
    let result = contract_with_options(&[&a, &b], options);

    assert!(result.is_err());
}

#[test]
fn test_contract_with_options_retained_index_connects_components() {
    let batch = Index::new(DynId(40), 2);
    let i = Index::new(DynId(41), 2);
    let j = Index::new(DynId(42), 3);

    let a = make_test_tensor_from_data(
        &[2, 2],
        vec![batch.clone(), i.clone()],
        vec![1.0, 2.0, 3.0, 4.0],
    );
    let b = make_test_tensor_from_data(
        &[2, 3],
        vec![batch.clone(), j.clone()],
        vec![5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
    );

    let retain_indices = [batch.clone()];
    let options = ContractionOptions::new().with_retain_indices(&retain_indices);
    let result = contract_with_options(&[&a, &b], options).unwrap();

    assert_eq!(result.indices(), &[batch.clone(), i.clone(), j.clone()]);
    assert_eq!(result.dims(), vec![2, 2, 3]);

    let a_data = a.to_vec::<f64>().unwrap();
    let b_data = b.to_vec::<f64>().unwrap();
    let a_dims = a.dims();
    let b_dims = b.dims();
    let mut expected = Vec::new();
    for j_idx in 0..3 {
        for i_idx in 0..2 {
            for batch_idx in 0..2 {
                let a_offset = col_major_offset(&[batch_idx, i_idx], &a_dims);
                let b_offset = col_major_offset(&[batch_idx, j_idx], &b_dims);
                expected.push(a_data[a_offset] * b_data[b_offset]);
            }
        }
    }

    assert_eq!(result.to_vec::<f64>().unwrap(), expected);
}

#[test]
fn test_prepared_with_options_matches_ordinary() {
    let batch = Index::new(DynId(70), 2);
    let i = Index::new(DynId(71), 2);
    let k = Index::new(DynId(72), 3);
    let j = Index::new(DynId(73), 2);

    let a = make_test_tensor_from_data(
        &[2, 2, 3],
        vec![batch.clone(), i.clone(), k.clone()],
        (1..=12).map(|x| x as f64).collect(),
    );
    let b = make_test_tensor_from_data(
        &[2, 3, 2],
        vec![batch.clone(), k.clone(), j.clone()],
        (1..=12).map(|x| (x as f64) * 0.5).collect(),
    );

    let retain_indices = [batch.clone()];
    let options = ContractionOptions::new().with_retain_indices(&retain_indices);
    let prepared = PreparedContraction::new(&[&a, &b], options)
        .unwrap()
        .execute(&[&a, &b])
        .unwrap();
    let borrowed = contract_with_options(&[&a, &b], options).unwrap();

    assert_eq!(prepared.indices(), borrowed.indices());
    assert_eq!(prepared.dims(), borrowed.dims());
    assert_eq!(
        prepared.to_vec::<f64>().unwrap(),
        borrowed.to_vec::<f64>().unwrap()
    );
}

#[test]
fn test_prepared_single_matches_ordinary() {
    let a = make_test_tensor_from_data(
        &[2, 3],
        vec![Index::new(DynId(74), 2), Index::new(DynId(75), 3)],
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    );
    let options = ContractionOptions::new();

    let prepared = PreparedContraction::new(&[&a], options)
        .unwrap()
        .execute(&[&a])
        .unwrap();
    let borrowed = contract_with_options(&[&a], options).unwrap();

    assert_eq!(prepared.indices(), borrowed.indices());
    assert_eq!(
        prepared.to_vec::<f64>().unwrap(),
        borrowed.to_vec::<f64>().unwrap()
    );
}

#[test]
fn test_prepared_pair_preserves_structured_storage() {
    let i = Index::new(DynId(76), 3);
    let j = Index::new(DynId(77), 3);
    let k = Index::new(DynId(78), 3);

    let a = IdxTensor::from_diag(vec![i.clone(), j.clone()], vec![1.0_f64, 2.0, 3.0]).unwrap();
    let b = IdxTensor::from_diag(vec![j, k.clone()], vec![4.0_f64, 5.0, 6.0]).unwrap();
    let options = ContractionOptions::new();

    let prepared = PreparedContraction::new(&[&a, &b], options)
        .unwrap()
        .execute(&[&a, &b])
        .unwrap();
    let borrowed = contract_with_options(&[&a, &b], options).unwrap();

    assert_eq!(prepared.indices(), borrowed.indices());
    assert_eq!(
        prepared.to_storage().unwrap().storage_kind(),
        StorageKind::Diagonal
    );
    assert!(prepared.isapprox(&borrowed, 1e-12, 0.0).unwrap());
    let expected = IdxTensor::from_diag(vec![i, k], vec![4.0_f64, 10.0, 18.0]).unwrap();
    assert!(prepared.isapprox(&expected, 1e-12, 0.0).unwrap());
}

#[test]
fn test_prepared_supports_three_way_retained_label() {
    let batch = Index::new(DynId(80), 2);
    let i = Index::new(DynId(81), 2);
    let j = Index::new(DynId(82), 3);
    let k = Index::new(DynId(83), 2);

    let a = make_test_tensor_from_data(
        &[2, 2],
        vec![batch.clone(), i.clone()],
        vec![1.0, 2.0, 3.0, 4.0],
    );
    let b = make_test_tensor_from_data(
        &[2, 3],
        vec![batch.clone(), j.clone()],
        vec![5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
    );
    let c = make_test_tensor_from_data(
        &[2, 2],
        vec![batch.clone(), k.clone()],
        vec![11.0, 12.0, 13.0, 14.0],
    );

    let retain_indices = [batch.clone()];
    let options = ContractionOptions::new().with_retain_indices(&retain_indices);
    let prepared = PreparedContraction::new(&[&a, &b, &c], options)
        .unwrap()
        .execute(&[&a, &b, &c])
        .unwrap();
    let borrowed = contract_with_options(&[&a, &b, &c], options).unwrap();

    assert_eq!(
        prepared.indices(),
        &[batch.clone(), i.clone(), j.clone(), k.clone()]
    );
    assert_eq!(prepared.dims(), vec![2, 2, 3, 2]);
    assert_eq!(prepared.indices(), borrowed.indices());
    assert_eq!(
        prepared.to_vec::<f64>().unwrap(),
        borrowed.to_vec::<f64>().unwrap()
    );
}

#[test]
fn test_prepared_retained_contraction_preserves_gradients() {
    let batch = Index::new(DynId(90), 2);
    let i = Index::new(DynId(91), 2);
    let k = Index::new(DynId(92), 3);
    let j = Index::new(DynId(93), 2);

    let x = make_test_tensor_from_data(
        &[2, 2, 3],
        vec![batch.clone(), i.clone(), k.clone()],
        (1..=12).map(|value| value as f64).collect(),
    )
    .enable_grad()
    .unwrap();
    let y = make_test_tensor_from_data(
        &[2, 3, 2],
        vec![batch.clone(), k.clone(), j.clone()],
        vec![1.0; 12],
    );

    let retain_indices = [batch.clone()];
    let options = ContractionOptions::new().with_retain_indices(&retain_indices);
    let prepared = PreparedContraction::new(&[&x, &y], options)
        .unwrap()
        .execute(&[&x, &y])
        .unwrap();

    let ones = IdxTensor::from_dense(prepared.indices().to_vec(), vec![1.0; 8]).unwrap();
    let loss = contract(&[&prepared, &ones]).unwrap();
    loss.backward().unwrap();

    let grad = x.grad().unwrap().unwrap();
    assert_eq!(grad.dims(), vec![2, 2, 3]);
    assert_eq!(grad.to_vec::<f64>().unwrap(), vec![2.0; 12]);
}

fn assert_untracked_result_is_valid_ad_constant(constant: IdxTensor, expected: Vec<f64>) {
    assert!(!constant.tracks_grad());
    assert_eq!(constant.to_vec::<f64>().unwrap(), expected);

    let tracked = IdxTensor::from_dense(constant.indices().to_vec(), vec![1.0_f64; expected.len()])
        .unwrap()
        .enable_grad()
        .unwrap();
    let loss = contract(&[&constant, &tracked]).unwrap();
    loss.backward().unwrap();

    let grad = tracked.grad().unwrap().unwrap();
    assert_eq!(grad.to_vec::<f64>().unwrap(), expected);
}

fn assert_untracked_contraction_result_is_valid_ad_constant(prepared: bool) {
    let i = Index::new(DynId(94), 2);
    let k = Index::new(DynId(95), 2);
    let j = Index::new(DynId(96), 2);
    let a = make_test_tensor_from_data(
        &[2, 2],
        vec![i.clone(), k.clone()],
        vec![1.0, 2.0, 3.0, 4.0],
    );
    let b = make_test_tensor_from_data(&[2, 2], vec![k, j.clone()], vec![5.0, 6.0, 7.0, 8.0]);
    let constant = if prepared {
        PreparedContraction::new(&[&a, &b], ContractionOptions::new())
            .unwrap()
            .execute(&[&a, &b])
            .unwrap()
    } else {
        contract(&[&a, &b]).unwrap()
    };
    assert_untracked_result_is_valid_ad_constant(constant, vec![23.0, 34.0, 31.0, 46.0]);
}

#[test]
fn test_borrowed_untracked_result_remains_a_valid_ad_constant() {
    assert_untracked_contraction_result_is_valid_ad_constant(false);
}

#[test]
fn test_prepared_untracked_result_remains_a_valid_ad_constant() {
    assert_untracked_contraction_result_is_valid_ad_constant(true);
}

#[test]
fn test_mixed_dtype_pairwise_result_remains_a_valid_ad_constant() {
    let i = Index::new(DynId(97), 2);
    let k = Index::new(DynId(98), 2);
    let j = Index::new(DynId(99), 2);
    let a = IdxTensor::from_dense(vec![i, k.clone()], vec![1.0_f32, 2.0, 3.0, 4.0]).unwrap();
    let b = IdxTensor::from_dense(vec![k, j], vec![5.0_f64, 6.0, 7.0, 8.0]).unwrap();

    let result = contract_pair(&a, &b).unwrap();
    assert_untracked_result_is_valid_ad_constant(result, vec![23.0, 34.0, 31.0, 46.0]);
}

#[test]
fn test_mixed_dtype_tensordot_result_remains_a_valid_ad_constant() {
    let i = Index::new(DynId(100), 2);
    let left = Index::new(DynId(101), 2);
    let right = Index::new(DynId(102), 2);
    let j = Index::new(DynId(103), 2);
    let a = IdxTensor::from_dense(vec![i, left.clone()], vec![1.0_f32, 2.0, 3.0, 4.0]).unwrap();
    let b = IdxTensor::from_dense(vec![right.clone(), j], vec![5.0_f64, 6.0, 7.0, 8.0]).unwrap();

    let result = tensordot(&a, &b, &[(left, right)]).unwrap();
    assert_untracked_result_is_valid_ad_constant(result, vec![23.0, 34.0, 31.0, 46.0]);
}

#[test]
fn test_mixed_dtype_outer_product_result_remains_a_valid_ad_constant() {
    let i = Index::new(DynId(104), 2);
    let j = Index::new(DynId(105), 2);
    let a = IdxTensor::from_dense(vec![i], vec![1.0_f32, 2.0]).unwrap();
    let b = IdxTensor::from_dense(vec![j], vec![3.0_f64, 4.0]).unwrap();

    let result = outer_product(&a, &b).unwrap();
    assert_untracked_result_is_valid_ad_constant(result, vec![3.0, 6.0, 4.0, 8.0]);
}

#[test]
fn test_find_tensor_connected_components_trivial_cases() {
    let empty: Vec<&IdxTensor> = Vec::new();
    assert!(find_tensor_connected_components(&empty).is_empty());

    let a = make_test_tensor(&[2, 3], &[1, 2]);
    assert_eq!(find_tensor_connected_components(&[&a]), vec![vec![0]]);
}

#[test]
fn test_find_tensor_connected_components_multiple_components() {
    let a = make_test_tensor(&[2, 3], &[1, 2]);
    let b = make_test_tensor(&[3, 4], &[2, 3]);
    let c = make_test_tensor(&[5, 6], &[4, 5]);

    assert_eq!(
        find_tensor_connected_components(&[&a, &b, &c]),
        vec![vec![0, 1], vec![2]]
    );
}

#[test]
fn test_union_find_remap_and_tensor_id_helpers() {
    let i = DynId(1);
    let j = DynId(2);
    let k = DynId(3);

    let mut uf = AxisUnionFind::default();
    uf.union(i, j);

    assert_eq!(uf.remap(i), uf.remap(j));
    assert_ne!(uf.remap(i), uf.remap(k));
    assert_eq!(
        uf.remap_ids(&[i, j, k]),
        vec![uf.remap(i), uf.remap(j), uf.remap(k)]
    );

    let a = make_test_tensor(&[2, 3], &[1, 2]);
    let b = make_test_tensor(&[3, 4], &[2, 3]);
    let remapped = remap_tensor_ids(&[&a, &b], &mut uf);
    assert_eq!(remapped[0].len(), 2);
    assert_eq!(remapped[1].len(), 2);

    let output = vec![Index::new(DynId(1), 2), Index::new(DynId(3), 4)];
    let remapped_output = remap_output_ids(&output, &mut uf);
    assert_eq!(remapped_output.len(), 2);

    let sizes = collect_sizes(&[&a, &b], &mut uf);
    assert_eq!(sizes[&uf.remap(DynId(1))], 2);
    assert_eq!(sizes[&uf.remap(DynId(2))], 2);
    assert_eq!(sizes[&uf.remap(DynId(3))], 4);
}

#[test]
fn prepared_dense_nary_records_profile_output_dimensions() {
    crate::diagnostics::with_test_diagnostics(
        |config| config.contract_profile = true,
        || {
            reset_contract_profile();
            let i = Index::new(DynId(801), 2);
            let j = Index::new(DynId(802), 3);
            let k = Index::new(DynId(803), 2);
            let l = Index::new(DynId(804), 4);
            let a = IdxTensor::from_dense(vec![i.clone(), j.clone()], vec![1.0; 6]).unwrap();
            let b = IdxTensor::from_dense(vec![j, k.clone()], vec![2.0; 6]).unwrap();
            let c = IdxTensor::from_dense(vec![k, l.clone()], vec![3.0; 8]).unwrap();
            let operands = [&a, &b, &c];
            let plan = PreparedContraction::new(&operands, ContractionOptions::new()).unwrap();
            CONTRACT_PROFILE_STATE.with(|state| assert!(state.borrow().is_empty()));

            let result = plan.execute(&operands).unwrap();
            assert_eq!(result.indices(), &[i, l]);
            assert_eq!(result.to_vec::<f64>().unwrap(), vec![36.0; 8]);
            CONTRACT_PROFILE_STATE.with(|state| {
                let state = state.borrow();
                assert_eq!(state.len(), 1);
                let (signature, entry) = state.iter().next().unwrap();
                assert_eq!(entry.calls, 1);
                assert_eq!(signature.output_dims, vec![2, 4]);
                assert_eq!(signature.operands.len(), 3);
            });
            reset_contract_profile();
        },
    );
}

#[test]
fn test_contract_profile_helpers() {
    crate::diagnostics::with_test_diagnostics(
        |config| config.contract_profile = true,
        || {
            reset_contract_profile();

            let signature = ContractSignature {
                operands: vec![ContractOperandSignature {
                    dims: vec![2, 3],
                    ids: vec![1, 2],
                    is_diag: false,
                }],
                output_ids: vec![1],
                output_dims: vec![2],
            };
            record_contract_profile(signature.clone(), Duration::from_micros(10));
            CONTRACT_PROFILE_STATE.with(|state| {
                let state = state.borrow();
                let entry = state.get(&signature).unwrap();
                assert_eq!(entry.calls, 1);
                assert_eq!(entry.total_time, Duration::from_micros(10));
            });
            print_and_reset_contract_profile();
            CONTRACT_PROFILE_STATE.with(|state| assert!(state.borrow().is_empty()));
            reset_contract_profile();
        },
    );
}

// ========================================================================
// Connected contraction semantics
// ========================================================================

#[test]
fn test_contract_all_pairs() {
    // A[i,j], B[j,k], C[i,l] - tensors 0, 1, 2
    let a = make_test_tensor(&[2, 3], &[1, 2]); // i=1, j=2
    let b = make_test_tensor(&[3, 4], &[2, 3]); // j=2, k=3
    let c = make_test_tensor(&[2, 5], &[1, 4]); // i=1, l=4
    let result = contract(&[&a, &b, &c]).unwrap();
    let mut sorted_dims = result.dims();
    sorted_dims.sort();
    assert_eq!(sorted_dims, vec![4, 5]); // k=4, l=5
}

#[test]
fn test_contract_disconnected_component_error() {
    let a = make_test_tensor(&[2, 3], &[1, 2]); // i=1, j=2
    let b = make_test_tensor(&[3, 4], &[2, 3]); // j=2, k=3
    let c = make_test_tensor(&[6, 5], &[5, 4]); // m=5, l=4 (no common with B)
    let result = contract(&[&a, &b, &c]);
    assert!(result.is_err());
    let err_msg = result.unwrap_err().to_string().to_lowercase();
    assert!(
        err_msg.contains("disconnected") || err_msg.contains("no contractable indices"),
        "Expected error about disconnected tensors or missing contractable indices, got: {err_msg}"
    );
}

#[test]
fn test_contract_components_then_explicit_outer_product() {
    let a = make_test_tensor(&[2, 3], &[1, 2]); // i=1, j=2
    let b = make_test_tensor(&[3, 4], &[2, 3]); // j=2, k=3
    let c = make_test_tensor(&[4, 5], &[4, 5]); // m=4, n=5
    let d = make_test_tensor(&[5, 6], &[5, 6]); // n=5, p=6
    let left = contract(&[&a, &b]).unwrap();
    let right = contract(&[&c, &d]).unwrap();
    let result = outer_product(&left, &right).unwrap();
    assert_eq!(result.dims().len(), 4);
    let mut sorted_dims = result.dims();
    sorted_dims.sort();
    assert_eq!(sorted_dims, vec![2, 4, 4, 6]);
}

// ========================================================================
// Union-Find tests
// ========================================================================

#[test]
fn test_union_find_basic() {
    let mut uf = AxisUnionFind::new();

    let a = DynId(1);
    let b = DynId(2);
    let c = DynId(3);

    uf.make_set(a);
    uf.make_set(b);
    uf.make_set(c);

    assert_ne!(uf.find(a), uf.find(b));
    assert_ne!(uf.find(b), uf.find(c));

    uf.union(a, b);
    assert_eq!(uf.find(a), uf.find(b));
    assert_ne!(uf.find(a), uf.find(c));

    uf.union(b, c);
    assert_eq!(uf.find(a), uf.find(b));
    assert_eq!(uf.find(b), uf.find(c));
    assert_eq!(uf.find(a), uf.find(c));
}

#[test]
fn test_union_find_chain() {
    let mut uf = AxisUnionFind::new();

    let i = DynId(1);
    let j = DynId(2);
    let k = DynId(3);
    let l = DynId(4);

    uf.union(i, j);
    uf.union(j, k);
    uf.union(k, l);

    let rep = uf.find(i);
    assert_eq!(uf.find(j), rep);
    assert_eq!(uf.find(k), rep);
    assert_eq!(uf.find(l), rep);
}

#[test]
fn test_remap_ids() {
    let mut uf = AxisUnionFind::new();

    let i = DynId(1);
    let j = DynId(2);
    let k = DynId(3);

    uf.union(i, j);

    let ids = vec![i, j, k];
    let remapped = uf.remap_ids(&ids);

    assert_eq!(remapped[0], remapped[1]);
    assert_ne!(remapped[0], remapped[2]);
}

#[test]
fn test_three_diag_chain() {
    let mut uf = AxisUnionFind::new();

    let i = DynId(1);
    let j = DynId(2);
    let k = DynId(3);
    let l = DynId(4);

    uf.union(i, j);
    uf.union(j, k);
    uf.union(k, l);

    let rep = uf.find(i);
    assert_eq!(uf.find(j), rep);
    assert_eq!(uf.find(k), rep);
    assert_eq!(uf.find(l), rep);
}

#[test]
fn test_three_diag_star() {
    let mut uf = AxisUnionFind::new();

    let a = DynId(1);
    let b = DynId(2);
    let c = DynId(3);
    let d = DynId(4);

    uf.union(a, b);
    uf.union(a, c);
    uf.union(a, d);

    let rep = uf.find(a);
    assert_eq!(uf.find(b), rep);
    assert_eq!(uf.find(c), rep);
    assert_eq!(uf.find(d), rep);
}

#[test]
fn test_diag_with_three_axes() {
    let mut uf = AxisUnionFind::new();

    let i = DynId(1);
    let j = DynId(2);
    let k = DynId(3);
    let l = DynId(4);

    uf.union(i, j);
    uf.union(j, k);

    let rep = uf.find(i);
    assert_eq!(uf.find(j), rep);
    assert_eq!(uf.find(k), rep);
    assert_ne!(uf.find(l), rep);
}

#[test]
fn test_two_separate_diag_groups() {
    let mut uf = AxisUnionFind::new();

    let a = DynId(1);
    let b = DynId(2);
    let c = DynId(3);
    let d = DynId(4);

    uf.union(a, b);
    uf.union(c, d);

    assert_eq!(uf.find(a), uf.find(b));
    assert_eq!(uf.find(c), uf.find(d));
    assert_ne!(uf.find(a), uf.find(c));
}

#[test]
fn test_diag_and_dense_mixed() {
    let mut uf = AxisUnionFind::new();

    let i = DynId(1);
    let j = DynId(2);
    let k = DynId(3);

    uf.union(i, j);
    uf.make_set(k);

    assert_eq!(uf.find(i), uf.find(j));
    assert_ne!(uf.find(j), uf.find(k));
}

#[test]
fn test_complex_network() {
    let mut uf = AxisUnionFind::new();

    let a = DynId(1);
    let b = DynId(2);
    let c = DynId(3);
    let d = DynId(4);
    let e = DynId(5);
    let f = DynId(6);

    uf.union(a, b);
    uf.union(b, c);
    uf.make_set(d);
    uf.union(d, e);
    uf.union(e, f);

    let rep1 = uf.find(a);
    assert_eq!(uf.find(b), rep1);
    assert_eq!(uf.find(c), rep1);

    let rep2 = uf.find(d);
    assert_eq!(uf.find(e), rep2);
    assert_eq!(uf.find(f), rep2);

    assert_ne!(rep1, rep2);
}

#[test]
fn test_single_diag_tensor() {
    let mut uf = AxisUnionFind::new();

    let i = DynId(1);
    let j = DynId(2);

    uf.union(i, j);

    assert_eq!(uf.find(i), uf.find(j));
}

#[test]
fn test_empty_union_find() {
    let mut uf = AxisUnionFind::new();

    let x = DynId(42);
    uf.make_set(x);
    assert_eq!(uf.find(x), x);
}

#[test]
fn test_idempotent_union() {
    let mut uf = AxisUnionFind::new();

    let a = DynId(1);
    let b = DynId(2);

    uf.union(a, b);
    let rep1 = uf.find(a);

    uf.union(a, b);
    let rep2 = uf.find(a);

    uf.union(b, a);
    let rep3 = uf.find(a);

    assert_eq!(rep1, rep2);
    assert_eq!(rep2, rep3);
}

#[test]
fn test_self_union() {
    let mut uf = AxisUnionFind::new();

    let a = DynId(1);
    uf.union(a, a);

    assert_eq!(uf.find(a), a);
}

#[test]
fn test_four_diag_tensors_chain() {
    let mut uf = AxisUnionFind::new();

    let i = DynId(1);
    let j = DynId(2);
    let k = DynId(3);
    let l = DynId(4);
    let m = DynId(5);

    uf.union(i, j);
    uf.union(j, k);
    uf.union(k, l);
    uf.union(l, m);

    let rep = uf.find(i);
    assert_eq!(uf.find(j), rep);
    assert_eq!(uf.find(k), rep);
    assert_eq!(uf.find(l), rep);
    assert_eq!(uf.find(m), rep);
}

#[test]
fn test_diag_tensors_merge_two_chains() {
    let mut uf = AxisUnionFind::new();

    let a = DynId(1);
    let b = DynId(2);
    let c = DynId(3);
    let d = DynId(4);
    let e = DynId(5);

    uf.union(a, b);
    uf.union(b, c);
    uf.union(d, e);
    uf.union(e, c);

    let rep = uf.find(a);
    assert_eq!(uf.find(b), rep);
    assert_eq!(uf.find(c), rep);
    assert_eq!(uf.find(d), rep);
    assert_eq!(uf.find(e), rep);
}

#[test]
fn test_remap_preserves_order() {
    let mut uf = AxisUnionFind::new();

    let i = DynId(1);
    let j = DynId(2);
    let k = DynId(3);
    let l = DynId(4);

    uf.union(i, j);
    uf.union(k, l);

    let ids = vec![i, j, k, l, i, k];
    let remapped = uf.remap_ids(&ids);

    assert_eq!(remapped.len(), 6);
    assert_eq!(remapped[0], remapped[1]);
    assert_eq!(remapped[2], remapped[3]);
    assert_ne!(remapped[0], remapped[2]);
    assert_eq!(remapped[0], remapped[4]);
    assert_eq!(remapped[2], remapped[5]);
}

// ========================================================================
// dense contract tests
// ========================================================================

fn make_dense_tensor(shape: &[usize], ids: &[u64]) -> IdxTensor {
    let indices: Vec<DynIndex> = ids
        .iter()
        .zip(shape.iter())
        .map(|(&id, &dim)| Index::new(DynId(id), dim))
        .collect();
    let total_size: usize = shape.iter().product();
    let data: Vec<Complex64> = (0..total_size)
        .map(|i| Complex64::new((i + 1) as f64, 0.0))
        .collect();
    IdxTensor::from_dense(indices, data).unwrap()
}

#[test]
fn test_contract_empty_dense_entry() {
    let tensors: Vec<&IdxTensor> = vec![];
    let result = contract(&tensors);
    assert!(result.is_err());
}

#[test]
fn test_contract_single_dense_entry() {
    let tensor = make_dense_tensor(&[2, 3], &[1, 2]);
    let result = contract(&[&tensor]).unwrap();
    assert_eq!(result.dims(), tensor.dims());
}

#[test]
fn test_contract_pair_dense() {
    // A[i,j] * B[j,k] -> C[i,k]
    let a = make_dense_tensor(&[2, 3], &[1, 2]); // i=1, j=2
    let b = make_dense_tensor(&[3, 4], &[2, 3]); // j=2, k=3
    let result = contract(&[&a, &b]).unwrap();
    assert_eq!(result.dims(), vec![2, 4]); // i, k
}

#[test]
fn test_contract_three_dense() {
    // A[i,j] * B[j,k] * C[k,l] -> D[i,l]
    let a = make_dense_tensor(&[2, 3], &[1, 2]); // i=1, j=2
    let b = make_dense_tensor(&[3, 4], &[2, 3]); // j=2, k=3
    let c = make_dense_tensor(&[4, 5], &[3, 4]); // k=3, l=4
    let result = contract(&[&a, &b, &c]).unwrap();
    let mut sorted_dims = result.dims();
    sorted_dims.sort();
    assert_eq!(sorted_dims, vec![2, 5]); // i=2, l=5
}

#[test]
fn test_build_contraction_plan_small_matches_hashed() {
    let assert_plans_equal = |lhs: &IdxTensor, rhs: &IdxTensor| {
        let fast = build_contraction_plan(&[lhs, rhs], ContractionOptions::new());
        let hashed = build_contraction_plan_hashed(&[lhs, rhs], ContractionOptions::new());
        match (fast, hashed) {
            (Ok(f), Ok(h)) => {
                assert_eq!(f.input_ids, h.input_ids);
                assert_eq!(f.output_ids, h.output_ids);
                assert_eq!(f.result_indices, h.result_indices);
                assert_eq!(f.result_axis_classes, h.result_axis_classes);
            }
            (Err(_), Err(_)) => {}
            (f, h) => panic!("small vs hashed mismatch: fast={f:?}, hashed={h:?}"),
        }
    };

    // Rank 4 pair (well inside <= 8 fast path)
    let a = make_dense_tensor(&[2, 2, 2, 2], &[1, 2, 3, 4]);
    let b = make_dense_tensor(&[2, 2, 2, 2], &[3, 4, 5, 6]);
    assert_plans_equal(&a, &b);

    // Rank 8 boundary (still uses small-rank linear path)
    let a8 = make_dense_tensor(&[1; 8], &[1, 2, 3, 4, 5, 6, 7, 8]);
    let b8 = make_dense_tensor(&[1; 8], &[5, 6, 7, 8, 9, 10, 11, 12]);
    assert_plans_equal(&a8, &b8);

    // Asymmetric (8, 9) ranks, scalar (0, 0) / (0, 3), and self-contraction (&a, &a)
    let b9 = make_dense_tensor(&[1; 9], &[6, 7, 8, 9, 10, 11, 12, 13, 14]);
    assert_plans_equal(&a8, &b9);
    let s0 = IdxTensor::from_dense(vec![], vec![2.5_f64]).unwrap();
    let v3 = make_dense_tensor(&[2, 2, 2], &[1, 2, 3]);
    assert_plans_equal(&s0, &s0);
    assert_plans_equal(&s0, &v3);
    assert_plans_equal(&a, &a);

    // Same-ID indices differing by prime level, tags, or dim must NOT contract
    // (kills `is_contractable -> same_id` mutation).
    let shared = DynIndex::new(DynId(10), 2);
    let extra_a = DynIndex::new(DynId(20), 2);
    let extra_b_prime = extra_a.prime();
    let extra_b_tags =
        DynIndex::new_with_tags(DynId(20), 2, crate::TagSet::from_str("alt").unwrap());
    let extra_b_dim = DynIndex::new(DynId(20), 3);

    let ta = IdxTensor::from_dense(vec![shared.clone(), extra_a.clone()], vec![1.0; 4]).unwrap();
    let tb_prime =
        IdxTensor::from_dense(vec![shared.clone(), extra_b_prime.clone()], vec![1.0; 4]).unwrap();
    let tb_tags =
        IdxTensor::from_dense(vec![shared.clone(), extra_b_tags.clone()], vec![1.0; 4]).unwrap();
    let tb_dim =
        IdxTensor::from_dense(vec![shared.clone(), extra_b_dim.clone()], vec![1.0; 6]).unwrap();

    assert_plans_equal(&ta, &tb_prime);
    assert_plans_equal(&ta, &tb_tags);
    assert_plans_equal(&ta, &tb_dim);
    // Explicitly verify that the non-contractable same-ID pairs stay in the output
    let p_prime = build_contraction_plan(&[&ta, &tb_prime], ContractionOptions::new()).unwrap();
    assert_eq!(p_prime.result_indices, vec![extra_a.clone(), extra_b_prime]);
    let p_tags = build_contraction_plan(&[&ta, &tb_tags], ContractionOptions::new()).unwrap();
    assert_eq!(p_tags.result_indices, vec![extra_a, extra_b_tags]);
    assert!(build_contraction_plan(&[&ta, &tb_dim], ContractionOptions::new()).is_err());

    // Diagonal/structured operands whose contracted bond merges axis_classes
    // (kills `union` deletion in `build_contraction_plan_pair_small`).
    let i_out = DynIndex::new(DynId(101), 2);
    let j_bond = DynIndex::new(DynId(102), 2);
    let k_out = DynIndex::new(DynId(103), 2);
    let diag_a = IdxTensor::from_diag(vec![i_out.clone(), j_bond.clone()], vec![2.0, 3.0]).unwrap();
    let diag_b = IdxTensor::from_diag(vec![j_bond, k_out.clone()], vec![5.0, 7.0]).unwrap();
    assert_plans_equal(&diag_a, &diag_b);
    let diag_plan = build_contraction_plan(&[&diag_a, &diag_b], ContractionOptions::new()).unwrap();
    assert_eq!(diag_plan.result_indices, vec![i_out, k_out]);
    assert_eq!(diag_plan.result_axis_classes, vec![0, 0]);
}

#[test]
fn test_build_contraction_plan_small_duplicate_output_error() {
    // Test validate_unique_output_indices on both <= 8 (linear) and > 8 (FxHashSet) paths.
    let i1 = DynIndex::new(DynId(1), 2);
    let i2 = DynIndex::new(DynId(2), 2);
    assert!(validate_unique_output_indices(&[i1.clone(), i2.clone()]).is_ok());
    assert!(validate_unique_output_indices(&[i1.clone(), i1.clone()]).is_err());

    let unique9: Vec<DynIndex> = (1..=9).map(|k| DynIndex::new(DynId(k), 2)).collect();
    assert!(validate_unique_output_indices(&unique9).is_ok());
    let mut dup9 = unique9;
    dup9[8] = dup9[0].clone();
    assert!(validate_unique_output_indices(&dup9).is_err());
}
