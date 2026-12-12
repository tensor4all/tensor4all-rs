//! The owned growth path must reproduce the borrowed incremental path bit for
//! bit (#696): same ranks, same `R` at every step, same final `Q`.

use std::sync::Arc;

use num_complex::Complex64;
use tensor4all_tensorbackend::{
    default_cpu_execution_context, CpuBackend, CpuExecutionContext, ExecutionContext,
};

use super::super::IdxTensor;
use crate::defaults::DynIndex;
use crate::index_like::IndexLike;
use crate::tensor_like::{
    Canonical, FactorizeAlg, FactorizeError, FactorizeResult, ProbeBatchGrowth,
    TensorFactorizationLike,
};
use crate::TensorElement;

trait Sample: TensorElement + Copy {
    fn sample(seed: usize) -> Self;
    fn bits(values: Vec<Self>) -> Vec<(u64, u64)>;
}

impl Sample for f64 {
    fn sample(seed: usize) -> Self {
        ((seed * 7919 + 13) % 101) as f64 / 50.0 - 1.0
    }

    fn bits(values: Vec<Self>) -> Vec<(u64, u64)> {
        values.into_iter().map(|v| (v.to_bits(), 0)).collect()
    }
}

impl Sample for Complex64 {
    fn sample(seed: usize) -> Self {
        Complex64::new(f64::sample(seed), f64::sample(seed + 31))
    }

    fn bits(values: Vec<Self>) -> Vec<(u64, u64)> {
        values
            .into_iter()
            .map(|v| (v.re.to_bits(), v.im.to_bits()))
            .collect()
    }
}

fn tensor_bits<S: Sample>(tensor: &IdxTensor) -> Vec<(u64, u64)> {
    S::bits(tensor.to_vec::<S>().unwrap())
}

/// Batches of an 8-row sketch: a full-rank start, a block with one column
/// that repeats an earlier one (dependent-column path), a fully dependent
/// block (rank unchanged, bond reused), and a final full-rank block.
fn batches<S: Sample>(row: &DynIndex) -> Vec<(IdxTensor, DynIndex)> {
    let rows = row.dim();
    let column = |seed: usize| {
        (0..rows)
            .map(|r| S::sample(seed * rows + r))
            .collect::<Vec<_>>()
    };
    let layouts: [&[usize]; 4] = [&[1, 2], &[3, 1, 4], &[2, 3], &[5, 6]];
    layouts
        .iter()
        .map(|seeds| {
            let batch = DynIndex::new_dyn(seeds.len());
            let data = seeds.iter().flat_map(|&seed| column(seed)).collect();
            (
                IdxTensor::from_dense(vec![row.clone(), batch.clone()], data).unwrap(),
                batch,
            )
        })
        .collect()
}

fn assert_same_result<S: Sample>(
    owned: &FactorizeResult<IdxTensor>,
    borrowed: &FactorizeResult<IdxTensor>,
) {
    assert_eq!(owned.rank, borrowed.rank);
    assert_eq!(owned.bond_index.dim(), borrowed.bond_index.dim());
    assert_eq!(owned.left.indices().len(), borrowed.left.indices().len());
    assert_eq!(
        tensor_bits::<S>(&owned.left),
        tensor_bits::<S>(&borrowed.left)
    );
    assert_eq!(
        tensor_bits::<S>(&owned.right),
        tensor_bits::<S>(&borrowed.right)
    );
}

fn owned_growth_matches_borrowed_path<S: Sample>() {
    let row = DynIndex::new_dyn(8);
    let left = std::slice::from_ref(&row);
    let mut borrowed: Option<FactorizeResult<IdxTensor>> = None;
    let mut owned: Option<ProbeBatchGrowth<IdxTensor>> = None;
    let mut ranks = Vec::new();
    for (batch_tensor, batch) in batches::<S>(&row) {
        let next_borrowed = IdxTensor::factorize_probe_batch_incremental(
            borrowed.as_ref(),
            &batch_tensor,
            &batch,
            left,
        )
        .unwrap();
        let previous_bond = owned.as_ref().map(|growth| growth.bond_index.clone());
        let next_owned =
            IdxTensor::grow_probe_batch(owned.take(), &batch_tensor, &batch, left).unwrap();
        assert!(
            next_owned.left().is_none(),
            "the host path defers the Q factor"
        );
        assert_eq!(next_owned.rank, next_borrowed.rank);
        assert_eq!(
            tensor_bits::<S>(&next_owned.right),
            tensor_bits::<S>(&next_borrowed.right)
        );
        if ranks.last() == Some(&next_owned.rank) {
            assert_eq!(previous_bond.as_ref(), Some(&next_owned.bond_index));
        }
        // Materializing at any step gives the borrowed path's Q.
        let finished = IdxTensor::finish_probe_batch(next_owned.clone(), left).unwrap();
        assert_same_result::<S>(&finished, &next_borrowed);
        ranks.push(next_owned.rank);
        borrowed = Some(next_borrowed);
        owned = Some(next_owned);
    }
    assert_eq!(ranks, vec![2, 4, 4, 6]);
}

#[test]
fn owned_growth_matches_borrowed_path_f64() {
    owned_growth_matches_borrowed_path::<f64>();
}

#[test]
fn owned_growth_matches_borrowed_path_c64() {
    owned_growth_matches_borrowed_path::<Complex64>();
}

#[test]
fn owned_growth_returns_previous_for_an_empty_batch() {
    let row = DynIndex::new_dyn(8);
    let left = std::slice::from_ref(&row);
    let (first, first_batch) = batches::<f64>(&row).remove(0);
    let growth = IdxTensor::grow_probe_batch(None, &first, &first_batch, left).unwrap();
    // An empty batch axis appends nothing; the tensor itself is never read
    // (a zero-extent `IdxTensor` cannot be built), as on the borrowed path.
    let empty_batch = DynIndex::new_dyn(0);
    let grown =
        IdxTensor::grow_probe_batch(Some(growth.clone()), &first, &empty_batch, left).unwrap();
    assert_eq!(grown.rank, growth.rank);
    assert_eq!(grown.bond_index, growth.bond_index);
    assert_eq!(
        tensor_bits::<f64>(&grown.right),
        tensor_bits::<f64>(&growth.right)
    );
}

#[test]
fn owned_growth_without_update_state_rederives_it_like_the_borrowed_path() {
    let row = DynIndex::new_dyn(8);
    let left = std::slice::from_ref(&row);
    let mut steps = batches::<f64>(&row).into_iter();
    let (first, _) = steps.next().unwrap();
    // A plain full-rank QR carries no incremental update state.
    let plain = first
        .factorize_full_rank(left, FactorizeAlg::QR, Canonical::Left)
        .unwrap();
    let (second, second_batch) = steps.next().unwrap();
    let borrowed =
        IdxTensor::factorize_probe_batch_incremental(Some(&plain), &second, &second_batch, left)
            .unwrap();
    let owned = IdxTensor::grow_probe_batch(
        Some(ProbeBatchGrowth::from_factorization(plain)),
        &second,
        &second_batch,
        left,
    )
    .unwrap();
    assert!(owned.left().is_some(), "the fallback keeps Q materialized");
    let owned = IdxTensor::finish_probe_batch(owned, left).unwrap();
    assert_same_result::<f64>(&owned, &borrowed);
}

#[test]
fn owned_growth_with_a_state_of_another_scalar_type_falls_back_like_the_borrowed_path() {
    let row = DynIndex::new_dyn(8);
    let left = std::slice::from_ref(&row);
    let (first, first_batch) = batches::<f64>(&row).remove(0);
    let (complex, complex_batch) = batches::<Complex64>(&row).remove(1);
    let borrowed_previous =
        IdxTensor::factorize_probe_batch_incremental(None, &first, &first_batch, left).unwrap();
    let borrowed = IdxTensor::factorize_probe_batch_incremental(
        Some(&borrowed_previous),
        &complex,
        &complex_batch,
        left,
    );
    let owned_previous = IdxTensor::grow_probe_batch(None, &first, &first_batch, left).unwrap();
    let owned = IdxTensor::grow_probe_batch(Some(owned_previous), &complex, &complex_batch, left)
        .and_then(|growth| IdxTensor::finish_probe_batch(growth, left));
    match (owned, borrowed) {
        (Ok(owned), Ok(borrowed)) => assert_same_result::<Complex64>(&owned, &borrowed),
        (Err(owned), Err(borrowed)) => assert_eq!(owned.to_string(), borrowed.to_string()),
        (owned, borrowed) => panic!(
            "paths disagree: owned ok = {}, borrowed ok = {}",
            owned.is_ok(),
            borrowed.is_ok()
        ),
    }
}

#[test]
fn owned_growth_rejects_unsupported_scalar_types() {
    let row = DynIndex::new_dyn(2);
    let batch = DynIndex::new_dyn(1);
    let tensor =
        IdxTensor::from_dense(vec![row.clone(), batch.clone()], vec![1.0_f32, 0.0]).unwrap();
    let error = IdxTensor::grow_probe_batch(None, &tensor, &batch, &[row]).unwrap_err();
    assert!(matches!(error, FactorizeError::UnsupportedStorage(_)));
}

#[test]
fn deferred_growth_without_its_state_cannot_be_materialized() {
    let row = DynIndex::new_dyn(8);
    let (first, first_batch) = batches::<f64>(&row).remove(0);
    let growth =
        IdxTensor::grow_probe_batch(None, &first, &first_batch, std::slice::from_ref(&row))
            .unwrap();
    let (growth, state) = growth.take_incremental_qr_state();
    assert!(state.is_some());
    let error = IdxTensor::finish_probe_batch(growth, &[row]).unwrap_err();
    assert!(matches!(error, FactorizeError::UnsupportedStorage(_)));
}

fn context_growth_matches_borrowed_context_path(context: &ExecutionContext) {
    let row = DynIndex::new_dyn(8);
    let left = std::slice::from_ref(&row);
    let mut borrowed: Option<FactorizeResult<IdxTensor>> = None;
    let mut owned: Option<ProbeBatchGrowth<IdxTensor>> = None;
    for (batch_tensor, batch) in batches::<f64>(&row) {
        let batch_tensor = IdxTensor::from_dense_in(
            context,
            batch_tensor.indices().to_vec(),
            batch_tensor.to_vec::<f64>().unwrap(),
        )
        .unwrap();
        let next_borrowed = IdxTensor::factorize_probe_batch_incremental_in(
            borrowed.as_ref(),
            &batch_tensor,
            &batch,
            left,
            context,
        )
        .unwrap();
        let next_owned =
            IdxTensor::grow_probe_batch_in(owned.take(), &batch_tensor, &batch, left, context)
                .unwrap();
        assert_eq!(next_owned.rank, next_borrowed.rank);
        assert_eq!(
            tensor_bits::<f64>(&next_owned.right),
            tensor_bits::<f64>(&next_borrowed.right)
        );
        borrowed = Some(next_borrowed);
        owned = Some(next_owned);
    }
    let owned = IdxTensor::finish_probe_batch(owned.unwrap(), left).unwrap();
    assert_same_result::<f64>(&owned, borrowed.as_ref().unwrap());
}

#[test]
fn context_growth_on_the_global_cpu_context_matches_the_borrowed_path() {
    let context = ExecutionContext::Cpu(default_cpu_execution_context());
    assert!(context.is_global_default_cpu());
    context_growth_matches_borrowed_context_path(&context);
}

#[test]
fn context_growth_on_an_explicit_cpu_context_matches_the_borrowed_path() {
    let context = ExecutionContext::Cpu(Arc::new(CpuExecutionContext::from_backend(
        CpuBackend::new(),
    )));
    assert!(!context.is_global_default_cpu());
    context_growth_matches_borrowed_context_path(&context);
}

#[test]
fn context_growth_rejects_a_previous_factor_from_another_context() {
    let explicit = ExecutionContext::Cpu(Arc::new(CpuExecutionContext::from_backend(
        CpuBackend::new(),
    )));
    let row = DynIndex::new_dyn(8);
    let left = std::slice::from_ref(&row);
    let mut steps = batches::<f64>(&row).into_iter();
    let (first, first_batch) = steps.next().unwrap();
    // Grown on the process-global runtime, then continued in another context.
    let previous = IdxTensor::grow_probe_batch(None, &first, &first_batch, left).unwrap();
    let (second, second_batch) = steps.next().unwrap();
    let second = IdxTensor::from_dense_in(
        &explicit,
        second.indices().to_vec(),
        second.to_vec::<f64>().unwrap(),
    )
    .unwrap();
    assert!(IdxTensor::grow_probe_batch_in(
        Some(previous),
        &second,
        &second_batch,
        left,
        &explicit
    )
    .is_err());
    // A batch from another context is rejected even without a previous step.
    let (third, third_batch) = steps.next().unwrap();
    assert!(IdxTensor::grow_probe_batch_in(None, &third, &third_batch, left, &explicit).is_err());
}
