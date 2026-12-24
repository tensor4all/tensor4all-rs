//! Growing an SRC sketch appends to the previous factors instead of
//! factorizing the whole sketch again (#1878).

use std::sync::Arc;

use num_complex::Complex64;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use tensor4all_core::{
    contract_pair_on_session, factorize_src_batch_on_session, AnyScalar, DynIndex,
    ExecutionContext, FactorizeError, FactorizeResult, IdxTensor, IndexLike,
    PairwiseContractionOptions, TensorElement, TensorFactorizationLike,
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
