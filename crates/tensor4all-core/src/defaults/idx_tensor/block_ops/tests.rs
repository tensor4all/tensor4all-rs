use super::*;
use crate::krylov::{hermitian_krylov_expm_multiply, HermitianKrylovExpmOptions};
use crate::{DynIndex, TensorContractionLike};

fn check<T: BlockScalar>(make: impl Fn(f64, f64) -> T, epsilon: f64) {
    for len in [
        LIBRARY_KERNEL_MIN_LEN - 1,
        LIBRARY_KERNEL_MIN_LEN,
        BLOCK_TILE_LEN,
        BLOCK_TILE_LEN + 1,
        2 * BLOCK_TILE_LEN + 37,
    ] {
        let column = |seed: f64| -> Vec<T> {
            let entry = |i: usize| (i as f64 * seed + seed).sin() / (len as f64).sqrt();
            (0..len).map(|i| make(entry(i), entry(3 * i + 1))).collect()
        };
        let columns: Vec<Vec<T>> = (1..=6).map(|j| column(0.7 * f64::from(j))).collect();
        let basis: Vec<&[T]> = columns.iter().map(Vec::as_slice).collect();
        let vector = column(5.3);
        let close = |a: &[T], b: &[T]| {
            assert_eq!(a.len(), b.len());
            for (a, b) in a.iter().zip(b) {
                let difference = (a.to_complex64() - b.to_complex64()).norm();
                assert!(difference <= 64.0 * epsilon, "len={len}: {difference:e}");
            }
        };

        let coefficients = inner_products_tiled(&basis, &vector);
        close(
            &library_inner_products(&basis, &vector).unwrap(),
            &coefficients,
        );
        let mut expected = vector.clone();
        axpy_many_in_place_tiled::<T, true>(&mut expected, &basis, &coefficients);
        let mut actual = vector.clone();
        library_subtract(&mut actual, &basis, &coefficients).unwrap();
        close(&actual, &expected);
    }
}

#[test]
fn library_kernels_match_the_portable_loops_across_tiles() {
    check(|re, _| re as f32, f64::from(f32::EPSILON));
    check(|re, _| re, f64::EPSILON);
    check(
        |re, im| Complex32::new(re as f32, im as f32),
        f64::from(f32::EPSILON),
    );
    check(Complex64::new, f64::EPSILON);
}

/// `values` over `[4, 3, 5]`, as a contiguous tensor and as a lazy transpose.
fn contiguous_and_transposed<T: BlockScalar + PartialEq + std::fmt::Debug>(
    indices: &[DynIndex; 3],
    values: Vec<T>,
) -> (IdxTensor, IdxTensor) {
    let [a, b, c] = indices.clone();
    let contiguous = IdxTensor::from_dense(indices.to_vec(), values).unwrap();
    // Stored in the order c, a, b.
    let stored = contiguous
        .permute_indices(&[c.clone(), a.clone(), b.clone()])
        .unwrap()
        .to_vec::<T>()
        .unwrap();
    let transposed = IdxTensor::from_dense(vec![c, a.clone(), b.clone()], stored)
        .unwrap()
        .permute_indices(indices)
        .unwrap();
    assert!(transposed.dense_vector_slice::<T>().is_none());
    (contiguous, transposed)
}

fn check_transposed_operand<T: BlockScalar + PartialEq + std::fmt::Debug>(
    make: impl Fn(f64, f64) -> T,
) {
    let indices = [4, 3, 5].map(DynIndex::new_dyn);
    let value = |i: usize| make((i as f64 * 0.7).sin() + 1.5, (i as f64 * 1.3).cos());
    let (contiguous, transposed) =
        contiguous_and_transposed(&indices, (0..60).map(value).collect());
    assert_eq!(
        copy_dense_eager_values::<T>(&transposed).unwrap(),
        contiguous.to_vec::<T>().unwrap()
    );

    let unit = |k: usize| {
        let mut data = vec![make(0.0, 0.0); 60];
        data[k] = make(1.0, 0.0);
        IdxTensor::from_dense(indices.to_vec(), data).unwrap()
    };
    let near_breakdown = {
        let mut data = vec![make(0.0, 0.0); 60];
        data[1] = make(1.0, 0.0);
        data[7] = make(1.0e-12, 0.0);
        contiguous_and_transposed(&indices, data)
    };
    let basis = [unit(1), unit(33)];
    let refs = [&basis[0], &basis[1]];
    for (contiguous, transposed) in [(contiguous, transposed), near_breakdown] {
        let (expected, expected_h) = contiguous
            .try_orthogonalize_cgs2_complex_batched(&refs)
            .unwrap()
            .unwrap();
        let (residual, h) = transposed
            .try_orthogonalize_cgs2_complex_batched(&refs)
            .unwrap()
            .expect("a transposed dense host operand must be admitted");
        assert_eq!(h, expected_h);
        assert_eq!(residual.indices, expected.indices);
        assert_eq!(
            residual.to_vec::<T>().unwrap(),
            expected.to_vec::<T>().unwrap()
        );
        assert!(residual.dense_vector_slice::<T>().is_some());
    }
}

#[test]
fn hermitian_cgs2_accepts_a_transposed_dense_operand() {
    check_transposed_operand::<f32>(|re, _| re as f32);
    check_transposed_operand::<f64>(|re, _| re);
    check_transposed_operand::<Complex32>(|re, im| Complex32::new(re as f32, im as f32));
    check_transposed_operand::<Complex64>(Complex64::new);
}

#[test]
fn transposed_operands_that_need_the_general_path_are_not_copied() {
    let indices = [4, 3, 5].map(DynIndex::new_dyn);
    let (contiguous, transposed) =
        contiguous_and_transposed(&indices, (0..60).map(f64::from).collect());
    // Tracked: the gradient must go through the per-vector operations.
    let tracked = contiguous
        .enable_grad()
        .unwrap()
        .permute_indices(&[indices[2].clone(), indices[0].clone(), indices[1].clone()])
        .unwrap();
    assert!(copy_dense_eager_values::<f64>(&tracked).is_none());
    // Another scalar type.
    assert!(copy_dense_eager_values::<f32>(&transposed).is_none());
    // Compact storage without an eager value, which keeps its own arithmetic.
    let compact =
        IdxTensor::from_dense_compact(vec![indices[0].clone()], vec![1.0_f64; 4]).unwrap();
    assert!(copy_dense_eager_values::<f64>(&compact).is_none());
    // Structured storage.
    let diagonal = IdxTensor::from_diag(
        vec![DynIndex::new_dyn(3), DynIndex::new_dyn(3)],
        vec![1.0_f64, 2.0, 3.0],
    )
    .unwrap();
    assert!(copy_dense_eager_values::<f64>(&diagonal).is_none());
    // The basis itself must be contiguous.
    assert!(transposed
        .try_orthogonalize_cgs2_complex_batched(&[&transposed])
        .unwrap()
        .is_none());
}

/// An operator whose contraction comes out in another index order, as the
/// projected operators of TDVP and DMRG do.
#[test]
fn hermitian_solvers_use_the_block_path_for_a_transposed_operator_output() {
    let (a, b) = (DynIndex::new_dyn(6), DynIndex::new_dyn(5));
    let (a_in, b_in) = (DynIndex::new_dyn(6), DynIndex::new_dyn(5));
    let n = 30;
    // H = H^dagger on (b, a) x (b, a).
    let entry = |i: usize, j: usize| {
        let (lo, hi) = (i.min(j) as f64, i.max(j) as f64);
        let im = if i == j { 0.0 } else { (lo * 0.3 + hi).cos() };
        Complex64::new((lo + 2.0 * hi).sin(), if i < j { im } else { -im })
    };
    let data = (0..n * n).map(|k| entry(k % n, k / n)).collect();
    let h = IdxTensor::from_dense(vec![b.clone(), a.clone(), b_in.clone(), a_in.clone()], data)
        .unwrap();
    let order = [a.clone(), b.clone()];
    let transposed_outputs = std::cell::Cell::new(0);
    let apply = |x: &IdxTensor| -> anyhow::Result<IdxTensor> {
        let x_in = x.replaceind(&a, &a_in)?.replaceind(&b, &b_in)?;
        let y = h.contract_pair(&x_in)?.permute_indices(&order)?;
        if y.dense_vector_slice::<Complex64>().is_none() {
            transposed_outputs.set(transposed_outputs.get() + 1);
            assert!(y.try_orthogonalize_cgs2_complex_batched(&[x])?.is_some());
        }
        Ok(y)
    };
    let contiguous = |x: &IdxTensor| -> anyhow::Result<IdxTensor> {
        let y = apply(x)?;
        Ok(IdxTensor::from_dense(
            y.indices.clone(),
            y.to_vec::<Complex64>()?,
        )?)
    };
    let start = IdxTensor::from_dense(
        order.to_vec(),
        (0..n)
            .map(|i| Complex64::new((i as f64).cos(), 0.1 * i as f64))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let options = HermitianKrylovExpmOptions::default();
    let exponent = Complex64::new(-0.1, -0.7);
    let result = hermitian_krylov_expm_multiply(&apply, exponent, &start, &options).unwrap();
    assert!(transposed_outputs.get() > 1);
    let expected = hermitian_krylov_expm_multiply(contiguous, exponent, &start, &options).unwrap();
    // The same path means the same rounding.
    assert_eq!(
        result.output.to_vec::<Complex64>().unwrap(),
        expected.output.to_vec::<Complex64>().unwrap()
    );
}

fn check_host_operands<T: BlockScalar + PartialEq + std::fmt::Debug>(
    make: impl Fn(f64, f64) -> T,
    admitted: bool,
) {
    let index = DynIndex::new_dyn(300);
    let values = |seed: f64| -> Vec<T> {
        (0..300)
            .map(|i| make((i as f64 * seed).sin(), (i as f64 * seed).cos()))
            .collect()
    };
    let unit = |k: usize| {
        let mut data = vec![make(0.0, 0.0); 300];
        data[k] = make(1.0, 0.0);
        data
    };
    let host = |data: Vec<T>| {
        let storage = Storage::from_dense_col_major(data, &[300]).unwrap();
        IdxTensor::from_storage(vec![index.clone()], Arc::new(storage)).unwrap()
    };
    let eager = |data: Vec<T>| IdxTensor::from_dense(vec![index.clone()], data).unwrap();
    let (w, basis) = (host(values(0.7)), [host(unit(3)), host(unit(200))]);
    let refs = [&basis[0], &basis[1]];
    let result = w.try_orthogonalize_cgs2_complex_host(&refs).unwrap();
    assert_eq!(result.is_some(), admitted);
    let Some((residual, h)) = result else { return };
    assert!(residual.existing_compact_storage().is_some());
    let eager_basis = [eager(unit(3)), eager(unit(200))];
    let (expected, expected_h) = eager(values(0.7))
        .try_orthogonalize_cgs2_complex_batched(&[&eager_basis[0], &eager_basis[1]])
        .unwrap()
        .unwrap();
    assert_eq!(h, expected_h);
    assert_eq!(
        residual.to_vec::<T>().unwrap(),
        expected.to_vec::<T>().unwrap()
    );
    // Eager operands belong to a runtime and take the other entry.
    assert!(eager(values(0.7))
        .try_orthogonalize_cgs2_complex_host(&refs)
        .unwrap()
        .is_none());
}

#[test]
fn host_operands_give_the_result_of_eager_operands() {
    check_host_operands::<f64>(|re, _| re, true);
    check_host_operands::<Complex64>(Complex64::new, true);
    check_host_operands::<f32>(|re, _| re as f32, false);
    check_host_operands::<Complex32>(|re, im| Complex32::new(re as f32, im as f32), false);
}
