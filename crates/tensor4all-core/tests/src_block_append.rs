//! Growing an SRC sketch appends to the previous factors instead of
//! factorizing the whole sketch again (#1878).

use std::sync::Arc;

use num_complex::Complex64;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use tensor4all_core::{
    contract_pair_on_session, factorize_src_batch_on_session, fuse_indices_on_session,
    grow_src_batch_on_session, src_batch_error_estimate_on_session, AnyScalar, DynIndex,
    ExecutionContext, FactorizeError, FactorizeResult, IdxTensor, IndexLike, LinearizationOrder,
    PairwiseContractionOptions, ProbeBatchGrowth, TensorContractionLike, TensorElement,
    TensorFactorizationLike,
};
use tensor4all_tensorbackend::{explicit::Session, CpuBackend, CpuEngine, CpuExecutionContext};

/// Scalars of the tests, built from real and imaginary parts.
trait Sample:
    TensorElement + Into<AnyScalar> + Copy + std::fmt::Debug + PartialEq + std::ops::Add<Output = Self>
{
    fn new(re: f64, im: f64) -> Self;
}
impl Sample for f64 {
    fn new(re: f64, _: f64) -> Self {
        re
    }
}
impl Sample for Complex64 {
    fn new(re: f64, im: f64) -> Self {
        Complex64::new(re, im)
    }
}

type Result<T> = std::result::Result<T, FactorizeError>;

/// One growth step on a caller-owned session.
fn on_session(
    previous: Option<&FactorizeResult<IdxTensor>>,
    sketch: &IdxTensor,
    batch: &DynIndex,
    left: &[DynIndex],
) -> Result<FactorizeResult<IdxTensor>> {
    let mut engine = CpuEngine::serial();
    factorize_src_batch_on_session(
        &mut Session::new(&mut engine),
        previous,
        sketch,
        batch,
        left,
    )
}

fn cpu_context() -> ExecutionContext {
    ExecutionContext::Cpu(Arc::new(CpuExecutionContext::from_backend(
        CpuBackend::with_threads(1).unwrap(),
    )))
}

/// Largest entry of `actual - expected`; the indices are matched by identity.
fn largest_difference(actual: &IdxTensor, expected: &IdxTensor) -> f64 {
    actual
        .axpby(
            AnyScalar::new_real(1.0),
            expected,
            AnyScalar::new_real(-1.0),
        )
        .unwrap()
        .maxabs()
        .unwrap()
}

/// Column-major columns `range` of a pseudo-random matrix; column `k` does not
/// depend on the range it is asked for in.
fn columns<T: Sample>(rows: usize, range: std::ops::Range<usize>, scale: f64) -> Vec<T> {
    let mut values = Vec::new();
    for column in range {
        let mut rng = ChaCha8Rng::seed_from_u64(column as u64);
        for _ in 0..rows {
            let [re, im] = [(); 2].map(|()| scale * rng.random_range(-1.0..1.0));
            values.push(T::new(re, im));
        }
    }
    values
}

/// Check `left * right == sketch` and `left^H left == 1` relative to `scale`.
fn assert_factorizes<T: Sample>(
    factor: &FactorizeResult<IdxTensor>,
    left: &[DynIndex],
    sketch: Vec<T>,
    scale: f64,
) {
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let product = contract_pair_on_session(
        &mut session,
        &factor.left,
        &factor.right,
        PairwiseContractionOptions::new(),
    )
    .unwrap();
    let mut indices = left.to_vec();
    indices.push(factor.right.indices()[1].clone());
    let expected = IdxTensor::from_dense_compact(indices, sketch).unwrap();
    let residual = largest_difference(&product, &expected) / scale;
    assert!(residual < 1e-12, "residual {residual:e}");

    let bond = factor.bond_index.clone();
    let primed = DynIndex::new_dyn(bond.dim());
    let conjugate = factor.left.replaceind(&bond, &primed).unwrap();
    let gram = contract_pair_on_session(
        &mut session,
        &factor.left,
        &conjugate,
        PairwiseContractionOptions::new().with_rhs_conj(true),
    )
    .unwrap();
    let identity = (0..bond.dim() * bond.dim())
        .map(|k| {
            if k % bond.dim() == k / bond.dim() {
                1.0
            } else {
                0.0
            }
        })
        .collect::<Vec<f64>>();
    let identity = IdxTensor::from_dense_compact(vec![bond, primed], identity).unwrap();
    let loss = largest_difference(&gram, &identity);
    assert!(loss < 1e-13, "orthogonality loss {loss:e}");
}

fn sketch<T: Sample>(left: &[DynIndex], values: Vec<T>) -> (IdxTensor, DynIndex) {
    let rows: usize = left.iter().map(IndexLike::dim).product();
    let batch = DynIndex::new_dyn(values.len() / rows);
    let mut indices = left.to_vec();
    indices.push(batch.clone());
    (
        IdxTensor::from_dense_compact(indices, values).unwrap(),
        batch,
    )
}

fn grows_by_appending<T: Sample + tensor4all_tensorbackend::StorageScalar>() {
    let left = [DynIndex::new_dyn(4), DynIndex::new_dyn(6)];
    let mut previous: Option<FactorizeResult<IdxTensor>> = None;
    for range in [0..7, 7..10, 10..18] {
        let (tensor, batch) = sketch(&left, columns::<T>(24, range.clone(), 1.0));
        // The axis order of the sketch must not matter.
        let tensor = tensor
            .permute_indices(&[batch.clone(), left[1].clone(), left[0].clone()])
            .unwrap();
        let next = on_session(previous.as_ref(), &tensor, &batch, &left).unwrap();
        assert_eq!(next.rank, range.end);
        assert_factorizes(&next, &left, columns::<T>(24, 0..range.end, 1.0), 1.0);
        if let Some(previous) = &previous {
            // The old basis and its coefficients are kept bit for bit.
            let old = previous.left.dense_host_values::<T>().unwrap();
            let new = next.left.dense_host_values::<T>().unwrap();
            assert_eq!(new[..old.len()], old[..]);
            let old = previous.right.dense_host_values::<T>().unwrap();
            let new = next.right.dense_host_values::<T>().unwrap();
            for (old, new) in old
                .chunks_exact(previous.rank)
                .zip(new.chunks_exact(next.rank))
            {
                assert_eq!(new[..previous.rank], old[..]);
                assert!(new[previous.rank..].iter().all(|x| *x == T::new(0.0, 0.0)));
            }
        }
        previous = Some(next);
    }
}

#[test]
fn growth_keeps_the_previous_factors_f64() {
    grows_by_appending::<f64>();
}

#[test]
fn growth_keeps_the_previous_factors_c64() {
    grows_by_appending::<Complex64>();
}

/// Column `k` of the combinations below: old columns 0 and 1 of `basis`.
fn dependent_growth<T: Sample>(scale: f64) {
    let rows = 9;
    let left = [DynIndex::new_dyn(rows)];
    let basis = columns::<f64>(rows, 0..4, scale);
    let combine = |weights: [f64; 4]| -> Vec<T> {
        (0..rows)
            .map(|row| {
                let value = (0..4).map(|k| weights[k] * basis[k * rows + row]).sum();
                T::new(value, 0.0)
            })
            .collect()
    };
    let unit = |k: usize| std::array::from_fn(|j| if j == k { 1.0 } else { 0.0 });
    // Rank 2 with a dependent column in the first batch.
    let first = [unit(0), [2.0, 0.0, 0.0, 0.0], unit(1)]
        .map(combine)
        .concat();
    // Inside the old range, new, dependent on the old and the new one, new.
    let second = [
        [1.0, -1.0, 0.0, 0.0],
        unit(2),
        [0.5, 0.0, 3.0, 0.0],
        unit(3),
    ]
    .map(combine)
    .concat();
    // Entirely inside the range.
    let third = [[1.0, 1.0, 1.0, 1.0]].map(combine).concat();

    let mut all = Vec::new();
    let mut previous = None;
    for (values, rank) in [(first, 2), (second, 4), (third, 4)] {
        all.extend_from_slice(&values);
        let (tensor, batch) = sketch(&left, values);
        let next = on_session(previous.as_ref(), &tensor, &batch, &left).unwrap();
        assert_eq!(next.rank, rank, "scale {scale:e}");
        assert_factorizes(&next, &left, all.clone(), scale);
        previous = Some(next);
    }
}

#[test]
fn growth_drops_dependent_columns_at_every_scale() {
    for scale in [1e-200, 1e-100, 1.0, 1e100, 1e200] {
        dependent_growth::<f64>(scale);
        dependent_growth::<Complex64>(scale);
    }
}

fn nearly_dependent_growth<T: Sample>() {
    let rows = 40;
    let left = [DynIndex::new_dyn(rows)];
    let old = columns::<T>(rows, 0..12, 1.0);
    let (tensor, batch) = sketch(&left, old.clone());
    let first = on_session(None, &tensor, &batch, &left).unwrap();
    // Old columns plus a perturbation far below them, but above the threshold.
    let new = columns::<T>(rows, 20..26, 1e-10)
        .into_iter()
        .zip(&old)
        .map(|(noise, &old)| old + noise)
        .collect::<Vec<_>>();
    let (tensor, batch) = sketch(&left, new.clone());
    let grown = on_session(Some(&first), &tensor, &batch, &left).unwrap();
    assert_eq!(grown.rank, 18);
    assert_factorizes(&grown, &left, [old, new].concat(), 1.0);
}

#[test]
fn growth_stays_orthogonal_for_columns_nearly_in_the_old_range() {
    nearly_dependent_growth::<f64>();
    nearly_dependent_growth::<Complex64>();
}

#[test]
fn growth_past_the_row_count_saturates() {
    let left = [DynIndex::new_dyn(5)];
    let mut previous = None;
    for (range, rank) in [(0..4, 4), (4..7, 5), (7..9, 5)] {
        let end = range.end;
        let (tensor, batch) = sketch(&left, columns::<Complex64>(5, range, 1.0));
        let next = on_session(previous.as_ref(), &tensor, &batch, &left).unwrap();
        assert_eq!(next.rank, rank);
        assert_factorizes(&next, &left, columns::<Complex64>(5, 0..end, 1.0), 1.0);
        previous = Some(next);
    }
}

#[test]
fn growth_refuses_incompatible_previous_factors() {
    let left = [DynIndex::new_dyn(4)];
    let (tensor, batch) = sketch(&left, columns::<f64>(4, 0..2, 1.0));
    let first = on_session(None, &tensor, &batch, &left).unwrap();

    let (complex, complex_batch) = sketch(&left, columns::<Complex64>(4, 2..3, 1.0));
    let error = on_session(Some(&first), &complex, &complex_batch, &left).unwrap_err();
    assert!(
        matches!(error, FactorizeError::ComputationError(_)),
        "{error}"
    );

    // A "basis" with more columns than rows cannot be an isometry.
    let row = [DynIndex::new_dyn(1)];
    let bond = DynIndex::new_dyn(2);
    let wide = FactorizeResult::new(
        IdxTensor::from_dense_compact(vec![row[0].clone(), bond.clone()], vec![1.0, 0.0]).unwrap(),
        IdxTensor::from_dense_compact(vec![bond.clone(), DynIndex::new_dyn(1)], vec![1.0, 0.0])
            .unwrap(),
        bond,
        None,
        2,
    );
    let (tensor, batch) = sketch(&row, vec![1.0_f64]);
    let error = on_session(Some(&wide), &tensor, &batch, &row).unwrap_err();
    assert!(
        format!("{error:?}").contains("2 columns for 1 rows"),
        "{error:?}"
    );
}

/// `tensor` with its first entry replaced by `value`.
fn with_first_entry(tensor: &IdxTensor, value: f64) -> IdxTensor {
    let mut values = tensor.dense_host_values::<f64>().unwrap();
    values[0] = value;
    IdxTensor::from_dense_compact(tensor.indices().to_vec(), values).unwrap()
}

/// `factor` with other tensors on the same bond.
fn with_factors(
    factor: &FactorizeResult<IdxTensor>,
    left: IdxTensor,
    right: IdxTensor,
) -> FactorizeResult<IdxTensor> {
    FactorizeResult::new(left, right, factor.bond_index.clone(), None, factor.rank)
}

#[test]
fn growth_refuses_non_finite_operands() {
    let left = [DynIndex::new_dyn(4)];
    let (tensor, batch) = sketch(&left, columns::<f64>(4, 0..2, 1.0));
    let first = on_session(None, &tensor, &batch, &left).unwrap();
    let (tensor, batch) = sketch(&left, columns::<f64>(4, 2..3, 1.0));
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let bad_left = with_first_entry(&first.left, bad);
        let bad_right = with_first_entry(&first.right, bad);
        let bad_tensor = with_first_entry(&tensor, bad);
        for (what, previous, tensor) in [
            (
                "left",
                Some(with_factors(&first, bad_left, first.right.clone())),
                &tensor,
            ),
            (
                "right",
                Some(with_factors(&first, first.left.clone(), bad_right)),
                &tensor,
            ),
            ("sketch", Some(first.clone()), &bad_tensor),
            ("sketch", None, &bad_tensor),
        ] {
            let result = on_session(previous.as_ref(), tensor, &batch, &left);
            assert!(
                matches!(result, Err(FactorizeError::ComputationError(_))),
                "{bad} in {what}"
            );
        }
    }
}

#[test]
fn growth_accepts_columns_whose_norm_overflows() {
    let left = [DynIndex::new_dyn(5)];
    let units = (0..20)
        .map(|k| if k % 6 == 0 { 1.0 } else { 0.0 })
        .collect();
    let (tensor, batch) = sketch::<f64>(&left, units);
    let first = on_session(None, &tensor, &batch, &left).unwrap();
    let huge = 1.2e308;
    let (tensor, batch) = sketch(&left, vec![huge, huge, huge, huge, 0.0]);
    let grown = on_session(Some(&first), &tensor, &batch, &left).unwrap();
    assert_eq!(grown.rank, 4);
    let right = grown.right.dense_host_values::<f64>().unwrap();
    for value in &right[16..] {
        assert!((value.abs() / huge - 1.0).abs() < 1e-14, "{value:e}");
    }
}

fn growth_from_a_zero_batch<T: Sample + tensor4all_tensorbackend::StorageScalar>() {
    let left = [DynIndex::new_dyn(6)];
    let zeros = |columns: usize| vec![T::new(0.0, 0.0); 6 * columns];
    let mut previous = None;
    let mut all = Vec::new();
    for (values, rank) in [
        (zeros(2), 0),
        (zeros(1), 0),
        (columns::<T>(6, 0..3, 1.0), 3),
        (zeros(1), 3),
    ] {
        all.extend_from_slice(&values);
        let (tensor, batch) = sketch(&left, values);
        let next = on_session(previous.as_ref(), &tensor, &batch, &left).unwrap();
        assert_eq!(next.rank, rank);
        assert_eq!(next.bond_index.dim(), rank);
        assert_eq!(next.right.indices()[1].dim(), all.len() / 6);
        if rank > 0 {
            assert_factorizes(&next, &left, all.clone(), 1.0);
        }
        previous = Some(next);
    }
}

#[test]
fn growth_starts_from_an_all_zero_batch() {
    growth_from_a_zero_batch::<f64>();
    growth_from_a_zero_batch::<Complex64>();
}

#[test]
fn growth_refuses_factors_of_another_scalar_type() {
    let left = [DynIndex::new_dyn(4)];
    let (tensor, batch) = sketch(&left, columns::<f64>(4, 0..2, 1.0));
    let first = on_session(None, &tensor, &batch, &left).unwrap();
    let complex = |tensor: &IdxTensor| {
        let values = tensor.dense_host_values::<f64>().unwrap();
        let values = values.iter().map(|&x| Complex64::new(x, 0.0)).collect();
        IdxTensor::from_dense_compact(tensor.indices().to_vec(), values).unwrap()
    };
    let (complex_left, complex_right) = (complex(&first.left), complex(&first.right));
    // Inside the old range, so that no new basis column hides a mismatch.
    let inside = columns::<f64>(4, 0..1, 1.0);
    let (real_sketch, batch) = sketch(&left, inside);
    let complex_sketch = complex(&real_sketch);
    for (what, previous, tensor) in [
        (
            "left, real sketch",
            with_factors(&first, complex_left.clone(), first.right.clone()),
            &real_sketch,
        ),
        (
            "right, real sketch",
            with_factors(&first, first.left.clone(), complex_right.clone()),
            &real_sketch,
        ),
        (
            "left, complex sketch",
            with_factors(&first, first.left.clone(), complex_right),
            &complex_sketch,
        ),
        (
            "right, complex sketch",
            with_factors(&first, complex_left, first.right.clone()),
            &complex_sketch,
        ),
    ] {
        let result = on_session(Some(&previous), tensor, &batch, &left);
        let Err(FactorizeError::ComputationError(error)) = result else {
            panic!("{what}: accepted");
        };
        assert!(
            format!("{error:?}").contains("scalar type"),
            "{what}: {error:?}"
        );
    }
}

/// A sketch over `left` with zero columns.
fn empty_sketch<T: Sample>(left: &[DynIndex; 1]) -> (IdxTensor, DynIndex) {
    // The right factor of an all-zero sketch has zero rows; use them as columns.
    let (zero, zero_batch) = sketch(
        &[DynIndex::new_dyn(3)],
        vec![T::new(0.0, 0.0); 3 * left[0].dim()],
    );
    let zero = on_session(None, &zero, &zero_batch, &zero.indices()[..1]).unwrap();
    let columns = zero.right.indices()[1].clone();
    let empty = zero.right.replaceind(&columns, &left[0]).unwrap();
    (empty, zero.bond_index)
}

/// An empty batch keeps the previous factors on a session and in a context.
fn empty_batch_keeps_the_factors<T: Sample + tensor4all_tensorbackend::StorageScalar>() {
    let rows = DynIndex::new_dyn(4);
    let left = [rows.clone()];
    let (empty, empty_batch) = empty_sketch::<T>(&left);
    assert_eq!(empty_batch.dim(), 0);

    let (tensor, batch) = sketch(&left, columns::<T>(4, 0..2, 1.0));
    let first = on_session(None, &tensor, &batch, &left).unwrap();
    let same = |actual: &IdxTensor, expected: &IdxTensor| {
        assert_eq!(actual.indices(), expected.indices());
        assert_eq!(
            actual.dense_host_values::<T>().unwrap(),
            expected.dense_host_values::<T>().unwrap()
        );
    };
    let kept = on_session(Some(&first), &empty, &empty_batch, &left).unwrap();
    assert_eq!(kept.rank, 2);
    same(&kept.left, &first.left);
    same(&kept.right, &first.right);

    let context = cpu_context();
    let kept = IdxTensor::factorize_probe_batch_incremental_in(
        Some(&first),
        &empty,
        &empty_batch,
        &left,
        &context,
    )
    .unwrap();
    kept.left.validate_context(&context).unwrap();
    assert_eq!(
        kept.left.to_vec::<T>().unwrap(),
        first.left.dense_host_values::<T>().unwrap()
    );
    assert_eq!(
        kept.right.to_vec::<T>().unwrap(),
        first.right.dense_host_values::<T>().unwrap()
    );

    // Nothing to keep, and rows that are not those of the previous factors.
    assert!(on_session(None, &empty, &empty_batch, &left).is_err());
    let other = [DynIndex::new_dyn(4)];
    let moved = empty.replaceind(&rows, &other[0]).unwrap();
    assert!(on_session(Some(&first), &moved, &empty_batch, &other).is_err());
    assert!(on_session(Some(&first), &moved, &empty_batch, &left).is_err());
}

#[test]
fn growth_by_an_empty_batch_keeps_the_previous_factors() {
    empty_batch_keeps_the_factors::<f64>();
    empty_batch_keeps_the_factors::<Complex64>();
}

fn assert_refused(result: Result<FactorizeResult<IdxTensor>>, what: &str) {
    match result {
        Err(FactorizeError::ComputationError(_)) => {}
        Err(error) => panic!("{what}: {error:?}"),
        Ok(factor) => panic!("{what}: accepted with rank {}", factor.rank),
    }
}

/// Factors of rank 0 of an all-zero sketch with `2^(2 + 4 * steps)` columns over
/// `left`. They hold no entries, so the width needs no memory.
fn wide_factors_of_rank_zero<T: Sample>(
    left: &[DynIndex; 1],
    steps: usize,
) -> FactorizeResult<IdxTensor> {
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let (tensor, batch) = sketch(left, vec![T::new(0.0, 0.0); 4 * left[0].dim()]);
    let zero = factorize_src_batch_on_session(&mut session, None, &tensor, &batch, left).unwrap();
    let mut right = zero.right.clone();
    for _ in 0..steps {
        let ones =
            IdxTensor::from_dense_compact(vec![DynIndex::new_dyn(16)], vec![T::new(1.0, 0.0); 16])
                .unwrap();
        right = contract_pair_on_session(
            &mut session,
            &right,
            &ones,
            PairwiseContractionOptions::new(),
        )
        .unwrap();
    }
    let columns = right.indices()[1..].to_vec();
    let right = fuse_indices_on_session(
        &mut session,
        &right,
        &columns,
        DynIndex::new_dyn(4 << (4 * steps)),
        LinearizationOrder::ColumnMajor,
    )
    .unwrap();
    with_factors(&zero, zero.left.clone(), right)
}

fn oversized_growth<T: Sample>() {
    let left = [DynIndex::new_dyn(4)];
    // The rank tolerance exceeds one for the first two; the entries of the last
    // exceed a 47-bit address space.
    for (steps, old_width) in [(15, 1 << 62), (12, 1 << 50), (11, 1 << 46)] {
        let previous = wide_factors_of_rank_zero::<T>(&left, steps);
        assert_eq!(previous.right.indices()[1].dim(), old_width);
        for block in [columns::<T>(4, 0..1, 1.0), columns::<T>(4, 0..4, 1.0)] {
            let (tensor, batch) = sketch(&left, block);
            let result = on_session(Some(&previous), &tensor, &batch, &left);
            assert_refused(result, &format!("{old_width} + {}", batch.dim()));
        }
    }
}

#[test]
fn growth_refuses_sizes_it_cannot_handle() {
    oversized_growth::<f64>();
    oversized_growth::<Complex64>();
}

#[test]
fn empty_batch_does_not_skip_the_checks_of_the_previous_factors() {
    let left = [DynIndex::new_dyn(2)];
    let bond = DynIndex::new_dyn(2);
    let left_axes = vec![left[0].clone(), bond.clone()];
    let right_axes = vec![bond.clone(), DynIndex::new_dyn(2)];
    let dense = |axes: &[DynIndex], first: f64| {
        IdxTensor::from_dense_compact(axes.to_vec(), vec![first, 0.0, 0.0, 1.0]).unwrap()
    };
    let diagonal = |axes: &[DynIndex]| IdxTensor::from_diag(axes.to_vec(), vec![1.0, 1.0]).unwrap();
    let (empty, empty_batch) = empty_sketch::<f64>(&left);
    let (block, batch) = sketch(&left, columns::<f64>(2, 0..1, 1.0));
    let context = cpu_context();
    for (what, q, r) in [
        (
            "diagonal left",
            diagonal(&left_axes),
            dense(&right_axes, 1.0),
        ),
        (
            "diagonal right",
            dense(&left_axes, 1.0),
            diagonal(&right_axes),
        ),
        (
            "NaN left",
            dense(&left_axes, f64::NAN),
            dense(&right_axes, 1.0),
        ),
        (
            "NaN right",
            dense(&left_axes, 1.0),
            dense(&right_axes, f64::NAN),
        ),
    ] {
        let previous = FactorizeResult::new(q, r, bond.clone(), None, 2);
        // The empty batch must be refused where a batch with columns is.
        for (tensor, batch) in [(&block, &batch), (&empty, &empty_batch)] {
            let result = on_session(Some(&previous), tensor, batch, &left);
            assert_refused(result, &format!("{what}, {} columns", batch.dim()));
            let result = IdxTensor::factorize_probe_batch_incremental_in(
                Some(&previous),
                tensor,
                batch,
                &left,
                &context,
            );
            assert_refused(result, &format!("{what}, {} columns, context", batch.dim()));
        }
    }
}

#[test]
fn growth_of_a_sketch_without_rows_does_not_panic() {
    let wide = wide_factors_of_rank_zero::<f64>(&[DynIndex::new_dyn(4)], 15).right;
    let (narrow, _) = sketch(&[DynIndex::new_dyn(4)], vec![0.0; 12]);
    let narrow = on_session(None, &narrow, &narrow.indices()[1], &narrow.indices()[..1]);
    let narrow = narrow.unwrap().right;
    // The zero-size bonds of these right factors serve as the rows.
    for tensor in [narrow, wide] {
        let (left, batch) = (tensor.indices()[..1].to_vec(), tensor.indices()[1].clone());
        // An error or factors of rank 0, then the same for a growth step.
        if let Ok(first) = on_session(None, &tensor, &batch, &left) {
            assert_eq!(first.rank, 0);
            if let Ok(next) = on_session(Some(&first), &tensor, &batch, &left) {
                assert_eq!(next.rank, 0);
            }
        }
    }
}

#[test]
fn explicit_cpu_context_appends_like_a_session() {
    let context = cpu_context();
    let left = [DynIndex::new_dyn(8)];
    let (mut scoped, mut session): (Option<FactorizeResult<_>>, Option<_>) = (None, None);
    for range in [0..3, 3..5] {
        let end = range.end;
        let (host, batch) = sketch(&left, columns::<Complex64>(8, range, 1.0));
        let bound = host.adopt_into(&context).unwrap();
        let next = IdxTensor::factorize_probe_batch_incremental_in(
            scoped.as_ref(),
            &bound,
            &batch,
            &left,
            &context,
        )
        .unwrap();
        next.left.validate_context(&context).unwrap();
        next.right.validate_context(&context).unwrap();
        let expected = on_session(session.as_ref(), &host, &batch, &left).unwrap();
        for (actual, expected) in [(&next.left, &expected.left), (&next.right, &expected.right)] {
            assert_eq!(
                actual.to_vec::<Complex64>().unwrap(),
                expected.dense_host_values::<Complex64>().unwrap()
            );
        }
        assert_eq!(next.rank, end);
        scoped = Some(next);
        session = Some(expected);
    }
}

/// One owned growth step on a caller-owned session.
fn grow(
    previous: Option<ProbeBatchGrowth<IdxTensor>>,
    sketch: &IdxTensor,
    batch: &DynIndex,
    left: &[DynIndex],
) -> Result<ProbeBatchGrowth<IdxTensor>> {
    let mut engine = CpuEngine::serial();
    grow_src_batch_on_session(
        &mut Session::new(&mut engine),
        previous,
        sketch,
        batch,
        left,
    )
}

fn finish(
    growth: ProbeBatchGrowth<IdxTensor>,
    left: &[DynIndex],
) -> Result<FactorizeResult<IdxTensor>> {
    IdxTensor::finish_probe_batch(growth, left)
}

fn values<T: Sample + tensor4all_tensorbackend::StorageScalar>(tensor: &IdxTensor) -> Vec<T> {
    tensor.dense_host_values::<T>().unwrap()
}

/// Owned growth has the ranks and values of the borrowed function, bit for bit.
fn owned_growth_matches_the_borrowed_one<T: Sample + tensor4all_tensorbackend::StorageScalar>() {
    let left = [DynIndex::new_dyn(4), DynIndex::new_dyn(3)];
    let zeros = |columns: usize| vec![T::new(0.0, 0.0); 12 * columns];
    let mut repeated = columns::<T>(12, 1..3, 1.0);
    repeated.extend(columns::<T>(12, 5..6, 1.0));
    let (mut borrowed, mut owned) = (None, None);
    for (block, rank) in [
        (zeros(2), 0),
        (columns::<T>(12, 0..5, 1.0), 5),
        (repeated, 6),
        (columns::<T>(12, 2..4, 1.0), 6),
        (columns::<T>(12, 6..16, 1.0), 12),
    ] {
        let (tensor, batch) = sketch(&left, block);
        let expected = on_session(borrowed.as_ref(), &tensor, &batch, &left).unwrap();
        let actual = grow(owned.take(), &tensor, &batch, &left).unwrap();
        assert_eq!((actual.rank, actual.bond_index.dim()), (rank, rank));
        assert_eq!(expected.rank, rank);
        assert!(actual.left().is_none());
        assert_eq!(values::<T>(&actual.right), values::<T>(&expected.right));
        // Every step can be finished, and a clone does not share its buffer.
        let finished = finish(actual.clone(), &left).unwrap();
        assert_eq!(
            finished.left.indices(),
            [&left[..], std::slice::from_ref(&actual.bond_index)].concat()
        );
        assert_eq!(values::<T>(&finished.left), values::<T>(&expected.left));
        borrowed = Some(expected);
        owned = Some(actual);
    }
}

#[test]
fn owned_growth_matches_the_borrowed_growth() {
    owned_growth_matches_the_borrowed_one::<f64>();
    owned_growth_matches_the_borrowed_one::<Complex64>();
}

/// A growth can continue one that another route made, or one with another row order.
fn owned_growth_takes_other_growths<T: Sample + tensor4all_tensorbackend::StorageScalar>() {
    let left = [DynIndex::new_dyn(4), DynIndex::new_dyn(3)];
    let swapped = [left[1].clone(), left[0].clone()];
    let (first, batch) = sketch(&left, columns::<T>(12, 0..3, 1.0));
    let (second, next_batch) = sketch(&left, columns::<T>(12, 3..5, 1.0));
    let complete = on_session(None, &first, &batch, &left).unwrap();
    let host = IdxTensor::grow_probe_batch(None, &first, &batch, &left).unwrap();
    assert!(host.left().is_none());
    for previous in [
        ProbeBatchGrowth::from_factorization(complete),
        host,
        grow(None, &first, &batch, &swapped).unwrap(),
    ] {
        let grown = grow(Some(previous), &second, &next_batch, &left).unwrap();
        assert_eq!(grown.rank, 5);
        let finished = finish(grown, &left).unwrap();
        assert_factorizes(&finished, &left, columns::<T>(12, 0..5, 1.0), 1.0);
    }
    // The host route continues a growth made on a session.
    let on_session = grow(None, &first, &batch, &left).unwrap();
    let grown = IdxTensor::grow_probe_batch(Some(on_session), &second, &next_batch, &left).unwrap();
    let finished = finish(grown, &left).unwrap();
    assert_factorizes(&finished, &left, columns::<T>(12, 0..5, 1.0), 1.0);
}

#[test]
fn owned_growth_continues_other_growth_values() {
    owned_growth_takes_other_growths::<f64>();
    owned_growth_takes_other_growths::<Complex64>();
}

#[test]
fn owned_growth_by_an_empty_batch_keeps_the_factors() {
    let left = [DynIndex::new_dyn(4)];
    let (tensor, batch) = sketch(&left, columns::<f64>(4, 0..2, 1.0));
    let first = grow(None, &tensor, &batch, &left).unwrap();
    let (empty, empty_batch) = empty_sketch::<f64>(&left);
    assert!(grow(None, &empty, &empty_batch, &left).is_err());
    let same = grow(Some(first.clone()), &empty, &empty_batch, &left).unwrap();
    assert_eq!(same.bond_index, first.bond_index);
    assert_eq!(values::<f64>(&same.right), values::<f64>(&first.right));
    let (same, first) = (finish(same, &left).unwrap(), finish(first, &left).unwrap());
    assert_eq!(values::<f64>(&same.left), values::<f64>(&first.left));
}

#[test]
fn owned_growth_checks_its_operands() {
    let left = [DynIndex::new_dyn(4)];
    let (tensor, batch) = sketch(&left, columns::<f64>(4, 0..2, 1.0));
    let first = grow(None, &tensor, &batch, &left).unwrap();
    // Inside the old range, so that no new basis column hides a mismatch.
    let (next, next_batch) = sketch(&left, columns::<f64>(4, 0..1, 1.0));
    let (complex, complex_batch) = sketch(&left, columns::<Complex64>(4, 0..1, 1.0));
    let refused = |previous: &ProbeBatchGrowth<IdxTensor>, tensor, batch, left: &_, what| {
        let error = grow(Some(previous.clone()), tensor, batch, left).unwrap_err();
        assert!(
            matches!(error, FactorizeError::ComputationError(_)),
            "{what}: {error:?}"
        );
    };
    refused(&first, &complex, &complex_batch, &left, "scalar type");
    refused(&first, &next, &next_batch, &[DynIndex::new_dyn(4)], "rows");

    let mut changed = first.clone();
    changed.right = with_first_entry(&first.right, f64::NAN);
    refused(&changed, &next, &next_batch, &left, "right factor");
    let mut changed = first.clone();
    let bond = DynIndex::new_dyn(3);
    changed.right =
        IdxTensor::from_dense_compact(vec![bond.clone(), DynIndex::new_dyn(1)], vec![1.0; 3])
            .unwrap();
    changed.bond_index = bond;
    refused(&changed, &next, &next_batch, &left, "bond");
    assert!(finish(changed, &left).is_err());
}

/// Where a growth step and its estimate run.
enum Route {
    Session,
    ContextFree,
}

/// The estimate of every step on `route` equals the one of the whole right factor.
fn updated_estimates_equal_whole_ones<T: Sample + tensor4all_tensorbackend::StorageScalar>(
    route: &Route,
) {
    let rows = 30;
    let left = [DynIndex::new_dyn(rows)];
    let oracle = cpu_context();
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let mut growth = None;
    // Batches of different width whose new directions get smaller and smaller.
    let common = columns::<T>(rows, 100..107, 1.0);
    for (step, range) in [0..5, 5..6, 6..13, 13..16].into_iter().enumerate() {
        let noise = columns::<T>(rows, range.clone(), 10f64.powi(-2 * step as i32));
        let values = noise
            .into_iter()
            .zip(&common)
            .map(|(noise, &common)| if step == 0 { noise } else { noise + common })
            .collect::<Vec<_>>();
        let (tensor, batch) = sketch(&left, values);
        let (next, estimate) = match route {
            Route::Session => {
                let mut next =
                    grow_src_batch_on_session(&mut session, growth, &tensor, &batch, &left)
                        .unwrap();
                let estimate = src_batch_error_estimate_on_session(&mut session, &mut next);
                (next, estimate)
            }
            Route::ContextFree => {
                let mut next = IdxTensor::grow_probe_batch(growth, &tensor, &batch, &left).unwrap();
                let estimate = IdxTensor::probe_batch_error_estimate(&mut next);
                (next, estimate)
            }
        };
        assert_eq!(next.rank, range.end);
        let estimate = estimate.unwrap();
        let right = IdxTensor::from_dense_compact(
            next.right.indices().to_vec(),
            next.right.dense_host_values::<T>().unwrap(),
        )
        .unwrap()
        .adopt_into(&oracle)
        .unwrap();
        let whole = right.src_error_estimate_in(&oracle).unwrap();
        let difference = (estimate.error / whole.error - 1.0).abs();
        assert!(difference < 1e-9, "step {step}: {difference:e}");
        assert!((estimate.norm / whole.norm - 1.0).abs() < 1e-14);
        growth = Some(next);
    }

    // A dependent column: the rank stays, and the estimate covers the column.
    let (tensor, batch) = sketch(&left, columns::<T>(rows, 0..1, 1.0));
    let estimate = match route {
        Route::Session => {
            let mut next =
                grow_src_batch_on_session(&mut session, growth, &tensor, &batch, &left).unwrap();
            assert_eq!(next.rank, 16);
            src_batch_error_estimate_on_session(&mut session, &mut next)
        }
        Route::ContextFree => {
            let mut next = IdxTensor::grow_probe_batch(growth, &tensor, &batch, &left).unwrap();
            assert_eq!(next.rank, 16);
            IdxTensor::probe_batch_error_estimate(&mut next)
        }
    };
    let estimate = estimate.unwrap();
    assert!(estimate.error > 0.0 && estimate.error < estimate.norm);
}

#[test]
fn updated_estimates_equal_whole_ones_on_every_route() {
    let mut routes = vec![Route::Session];
    if cfg!(feature = "global-defaults") {
        routes.push(Route::ContextFree);
    }
    for route in &routes {
        updated_estimates_equal_whole_ones::<f64>(route);
        updated_estimates_equal_whole_ones::<Complex64>(route);
    }
}

/// A right factor that was replaced after its estimate gets its own estimate.
#[test]
fn a_replaced_right_factor_is_not_estimated_with_the_old_inverse() {
    let left = [DynIndex::new_dyn(6)];
    let (tensor, batch) = sketch(&left, columns::<f64>(6, 0..3, 1.0));
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let mut growth = grow_src_batch_on_session(&mut session, None, &tensor, &batch, &left).unwrap();
    let before = src_batch_error_estimate_on_session(&mut session, &mut growth).unwrap();
    let doubled = growth
        .right
        .dense_host_values::<f64>()
        .unwrap()
        .iter()
        .map(|value| 2.0 * value)
        .collect();
    growth.right = IdxTensor::from_dense_compact(growth.right.indices().to_vec(), doubled).unwrap();
    let after = src_batch_error_estimate_on_session(&mut session, &mut growth).unwrap();
    assert!((after.error / before.error - 2.0).abs() < 1e-12);
}

/// Columns whose norms differ by many orders of magnitude (#1968).
fn small_columns_keep_their_directions<T: Sample + tensor4all_tensorbackend::StorageScalar>() {
    let left = [DynIndex::new_dyn(12)];
    for scale in [1e-12, 1.0, 1e12] {
        let mut growth = None;
        // The first batch, too: its columns are judged one by one.
        for (start, scales) in [(0, [1.0, 1e-18]), (2, [1e-9, 1e-20]), (4, [1e-15, 1.0])] {
            let mut values = Vec::new();
            for (column, factor) in scales.into_iter().enumerate() {
                let column = start + column;
                values.extend(columns::<T>(12, column..column + 1, scale * factor));
            }
            let (tensor, batch) = sketch(&left, values);
            growth = Some(grow(growth, &tensor, &batch, &left).unwrap());
        }
        let factors = finish(growth.unwrap(), &left).unwrap();
        assert_eq!(factors.rank, 6, "scale {scale:e}");
        let bond = &factors.bond_index;
        let bra = factors.left.conj().replaceind(bond, &bond.prime()).unwrap();
        let gram = bra.contract_pair(&factors.left).unwrap();
        let one = IdxTensor::diagonal(bond, &bond.prime()).unwrap();
        assert!(largest_difference(&gram, &one) < 1e-13);
    }
}

#[test]
fn growth_judges_each_column_by_its_own_norm() {
    small_columns_keep_their_directions::<f64>();
    small_columns_keep_their_directions::<Complex64>();
}

/// The estimate of a wide right factor is the same on the host and in a session.
#[test]
fn growth_with_dropped_columns_has_an_estimate_on_every_route() {
    let left = [DynIndex::new_dyn(12)];
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let (mut host, mut on_session) = (None, None);
    for start in [0, 3] {
        let mut values = columns::<f64>(12, start..start + 3, 1.0);
        // The last column of the second batch repeats its first one.
        if start > 0 {
            values.copy_within(0..12, 24);
        }
        let (tensor, batch) = sketch(&left, values);
        host = Some(IdxTensor::grow_probe_batch(host, &tensor, &batch, &left).unwrap());
        let grown = grow_src_batch_on_session(&mut session, on_session, &tensor, &batch, &left);
        on_session = Some(grown.unwrap());
        let (host, on_session) = (host.as_mut().unwrap(), on_session.as_mut().unwrap());
        let rank = if start > 0 { 5 } else { 3 };
        assert_eq!((host.rank, on_session.rank), (rank, rank));
        let expected = IdxTensor::probe_batch_error_estimate(host).unwrap();
        let actual = src_batch_error_estimate_on_session(&mut session, on_session).unwrap();
        // Other columns are seen once, so a part of the range is missing.
        assert!(expected.error > 0.1 * expected.norm);
        // The bound for dropped columns is near rounding, so the solve leaves
        // much less than full accuracy.
        let difference = (actual.error / expected.error - 1.0).abs();
        assert!(difference < 1e-4, "{difference:e}");
        assert!((actual.norm / expected.norm - 1.0).abs() < 1e-10);
    }
}
