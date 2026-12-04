//! Regression values for compact (diagonal / copy-tensor) contractions
//! (tensor4all-rs#1380, PR 2).
//!
//! Every structured result is compared with the same contraction of dense
//! copies of the operands. The operand values are small integers (and
//! integer-valued complex numbers), so every partial sum is exact in `f64` and
//! the comparison is an equality (`maxabs() == 0.0`) whatever the summation
//! order. The bitwise before/after evidence for random values is the
//! `benchmark_structured_contraction` harness, whose result digests do depend on
//! the order.

use num_complex::Complex64;
use tensor4all_core::{contract, contract_pair, AnyScalar, DynIndex, IdxTensor, IndexLike};
use tensor4all_tensorbackend::StorageKind;

fn ints(len: usize, offset: i32) -> Vec<f64> {
    (0..len)
        .map(|n| f64::from((n as i32 * 7 + offset) % 11 - 5))
        .collect()
}

fn complex_ints(len: usize, offset: i32) -> Vec<Complex64> {
    ints(len, offset)
        .into_iter()
        .zip(ints(len, offset + 3))
        .map(|(re, im)| Complex64::new(re, im))
        .collect()
}

/// The dense column-major expansion of a diagonal payload over `rank` axes of
/// extent `values.len()`.
fn dense_diag<T: Copy + Default>(values: &[T], rank: usize) -> Vec<T> {
    let dim = values.len();
    let len = dim.pow(rank as u32);
    let stride: usize = (0..rank).map(|axis| dim.pow(axis as u32)).sum();
    let mut out = vec![T::default(); len];
    for (n, &value) in values.iter().enumerate() {
        out[n * stride] = value;
    }
    out
}

/// The dense twin of `tensor`: same indices, logical values, dense storage.
fn densified(tensor: &IdxTensor) -> IdxTensor {
    if tensor.is_complex() {
        IdxTensor::from_dense(
            tensor.indices().to_vec(),
            tensor.to_vec::<Complex64>().unwrap(),
        )
        .unwrap()
    } else {
        IdxTensor::from_dense(tensor.indices().to_vec(), tensor.to_vec::<f64>().unwrap()).unwrap()
    }
}

fn assert_matches_dense(structured: &IdxTensor, operands: &[&IdxTensor]) {
    let dense = operands.iter().map(|t| densified(t)).collect::<Vec<_>>();
    let refs = dense.iter().collect::<Vec<_>>();
    let reference = contract(&refs).unwrap();
    assert_eq!(structured.indices(), reference.indices());
    assert_eq!(structured.is_complex(), reference.is_complex());
    assert_eq!(structured.sub(&reference).unwrap().maxabs().unwrap(), 0.0);
}

#[test]
fn diagonal_relabel_of_a_dense_f64_operand() {
    let (i, k, j) = (
        DynIndex::new_dyn(4),
        DynIndex::new_dyn(4),
        DynIndex::new_dyn(3),
    );
    let d = IdxTensor::from_diag(vec![i.clone(), k.clone()], ints(4, 1)).unwrap();
    let a = IdxTensor::from_dense(vec![k, j.clone()], ints(12, 2)).unwrap();

    let result = contract_pair(&d, &a).unwrap();
    assert_eq!(result.indices(), &[i, j]);
    assert_matches_dense(&result, &[&d, &a]);
}

#[test]
fn weighted_trace_mixes_c64_dense_and_f64_diagonal() {
    let (i, j) = (DynIndex::new_dyn(5), DynIndex::new_dyn(5));
    let a = IdxTensor::from_dense(vec![i.clone(), j.clone()], complex_ints(25, 4)).unwrap();
    let w = IdxTensor::from_diag(vec![i, j], ints(5, 3)).unwrap();

    let result = contract_pair(&a, &w).unwrap();
    assert!(result.indices().is_empty());
    assert!(result.is_complex());
    assert_matches_dense(&result, &[&a, &w]);
    // sum_n a[n, n] * w[n], spelled out once as a known value.
    let a_values = complex_ints(25, 4);
    let w_values = ints(5, 3);
    let expected: Complex64 = (0..5).map(|n| a_values[n * 6] * w_values[n]).sum();
    assert_eq!(result.to_vec::<Complex64>().unwrap(), vec![expected]);
}

#[test]
fn copy_tensor_into_dense_site_tensor_stays_compact_on_copied_legs() {
    let s = DynIndex::new_dyn(3);
    let (s1, s2) = (DynIndex::new_dyn(3), DynIndex::new_dyn(3));
    let (a, b) = (DynIndex::new_dyn(2), DynIndex::new_dyn(4));
    let copy = IdxTensor::copy_tensor(
        vec![s.clone(), s1.clone(), s2.clone()],
        AnyScalar::new_real(2.0),
    )
    .unwrap();
    let t = IdxTensor::from_dense(vec![s, a.clone(), b.clone()], ints(24, 5)).unwrap();

    let result = contract_pair(&copy, &t).unwrap();
    assert_eq!(result.indices(), &[s1, s2, a, b]);
    // The two copied legs share one payload axis.
    assert_eq!(result.storage().unwrap().axis_classes(), &[0, 0, 1, 2]);
    assert_matches_dense(&result, &[&copy, &t]);
}

#[test]
fn singular_value_sandwich_nary_for_f64_and_mixed_c64() {
    let (a, k, l, b) = (
        DynIndex::new_dyn(3),
        DynIndex::new_dyn(4),
        DynIndex::new_dyn(4),
        DynIndex::new_dyn(2),
    );
    let s = IdxTensor::from_diag(vec![k.clone(), l.clone()], ints(4, 6)).unwrap();
    let u_real = IdxTensor::from_dense(vec![a.clone(), k.clone()], ints(12, 7)).unwrap();
    let v_real = IdxTensor::from_dense(vec![l.clone(), b.clone()], ints(8, 8)).unwrap();
    let u_complex = IdxTensor::from_dense(vec![a.clone(), k], complex_ints(12, 9)).unwrap();
    let v_complex = IdxTensor::from_dense(vec![l, b.clone()], complex_ints(8, 10)).unwrap();

    for (u, v) in [(&u_real, &v_real), (&u_complex, &v_complex)] {
        let result = contract(&[u, &s, v]).unwrap();
        assert_eq!(result.indices(), &[a.clone(), b.clone()]);
        assert_matches_dense(&result, &[u, &s, v]);
    }
}

#[test]
fn diagonal_times_diagonal_stays_diagonal_for_f64_and_c64() {
    let (i, k, j) = (
        DynIndex::new_dyn(4),
        DynIndex::new_dyn(4),
        DynIndex::new_dyn(4),
    );
    let real = IdxTensor::from_diag(vec![i.clone(), k.clone()], ints(4, 1)).unwrap();
    let complex = IdxTensor::from_diag(vec![k, j.clone()], complex_ints(4, 2)).unwrap();

    let result = contract_pair(&real, &complex).unwrap();
    assert_eq!(result.indices(), &[i, j]);
    assert_eq!(
        result.storage().unwrap().storage_kind(),
        StorageKind::Diagonal
    );
    let expected = ints(4, 1)
        .into_iter()
        .zip(complex_ints(4, 2))
        .map(|(x, y)| y * x)
        .collect::<Vec<_>>();
    assert_eq!(
        result.to_vec::<Complex64>().unwrap(),
        dense_diag(&expected, 2)
    );
    assert_matches_dense(&result, &[&real, &complex]);
}

/// REPOSITORY_RULES "Index Identity Semantics": indices with the same ID but a
/// different prime level are different legs. A diagonal between `i` and `i'`
/// contracts only `i'` of a tensor that carries both, and never merges `i` with
/// `i'`.
#[test]
fn same_id_different_prime_level_legs_stay_distinct() {
    let i = DynIndex::new_dyn(3);
    let ip = i.prime();
    let j = DynIndex::new_dyn(2);
    let k = DynIndex::new_dyn(3);
    assert_eq!(i.id(), ip.id());
    assert_ne!(i, ip);

    // delta(i', k) * A(i, i', j): only i' is shared, so i survives as a leg.
    let delta = IdxTensor::diagonal(&ip, &k).unwrap();
    let a = IdxTensor::from_dense(vec![i.clone(), ip.clone(), j.clone()], ints(18, 11)).unwrap();
    let result = contract_pair(&delta, &a).unwrap();
    assert_eq!(result.indices(), &[k.clone(), i.clone(), j.clone()]);
    assert_matches_dense(&result, &[&delta, &a]);

    // A weighted diagonal between i and i' contracted with a c64 tensor on i'.
    let w = IdxTensor::from_diag(vec![i.clone(), ip.clone()], ints(3, 12)).unwrap();
    let b = IdxTensor::from_dense(vec![ip, j.clone()], complex_ints(6, 13)).unwrap();
    let result = contract_pair(&w, &b).unwrap();
    assert_eq!(result.indices(), &[i, j]);
    assert_matches_dense(&result, &[&w, &b]);
}
