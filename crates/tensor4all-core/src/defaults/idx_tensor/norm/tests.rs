use super::{dense_norm, Lassq, BLOCK_COMPONENTS};
use crate::defaults::idx_tensor::IdxTensor;
use crate::{norm_on_session, norm_squared_on_session, DynIndex};
use num_complex::{Complex32, Complex64};
use tensor4all_tensorbackend::{
    CpuBackend, CpuExecutionContext, ScalarTensorElement, StorageScalar,
};

/// Its square is a quarter of a unit in the last place of 1, so adding it to a
/// sum of 1 or more changes nothing.
const SMALL: f64 = 1.0 / (1u64 << 27) as f64;

fn assert_accurate(actual: f64, expected: f64, label: &str) {
    let error = (actual / expected - 1.0).abs();
    assert!(
        error <= 8.0 * f64::EPSILON,
        "{label}: {actual:e}, expected {expected:e}, relative error {error:.1e}"
    );
}

/// Positions of the entries of magnitude 1: first, last, and scattered.
fn large_positions(len: usize) -> Vec<Vec<usize>> {
    vec![
        vec![0],
        vec![len - 1],
        (0..len).step_by(97).collect(),
        (0..len).filter(|k| k % 1009 == 500).collect(),
    ]
}

/// `len` entries `scale * SMALL`, except `scale` at `large`, and the exact sum of
/// squares divided by `scale^2`. Complex entries have equal parts.
fn entries<T: StorageScalar>(len: usize, large: &[usize], scale: f64) -> (Vec<T>, f64) {
    let entry = |value: f64| T::from_widened_parts(value, if T::IS_COMPLEX { value } else { 0.0 });
    let mut data = vec![entry(scale * SMALL); len];
    for &position in large {
        data[position] = entry(scale);
    }
    let parts = if T::IS_COMPLEX { 2.0 } else { 1.0 };
    let small_sum = (len - large.len()) as f64 * SMALL * SMALL;
    (data, parts * (large.len() as f64 + small_sum))
}

fn check_dense<T: StorageScalar + ScalarTensorElement>() {
    let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1).unwrap());
    let block = BLOCK_COMPONENTS;
    let mut lengths = vec![1, 2, 3, 4, 5, 7, 8, 9, 1000, 65_536, 65_537];
    for boundary in [block / 2, block, 2 * block, 16 * block] {
        lengths.extend([boundary - 1, boundary, boundary + 1]);
    }
    for len in lengths {
        for large in large_positions(len) {
            let label = format!("{} len {len}, {} large", T::KIND, large.len());
            let (data, expected) = entries::<T>(len, &large, 1.0);
            let x = IdxTensor::from_dense(vec![DynIndex::new_dyn(len)], data).unwrap();
            let (session_norm, session_squared) = context
                .with_concrete_session(|session| {
                    (
                        norm_on_session(session, &x).unwrap(),
                        norm_squared_on_session(session, &x).unwrap(),
                    )
                })
                .unwrap();
            assert_eq!(session_norm, x.norm().unwrap(), "{label}");
            assert_eq!(session_squared, x.norm_squared().unwrap(), "{label}");
            assert_accurate(session_squared, expected, &label);
            assert_accurate(session_norm, expected.sqrt(), &label);
        }
    }
}

/// Not reachable through a tensor, whose dimensions are positive.
#[test]
fn norm_of_no_values_is_zero() {
    assert_eq!(dense_norm::<false>(&Vec::<f64>::new()), Some(0.0));
    assert_eq!(dense_norm::<true>(&Vec::<Complex64>::new()), Some(0.0));
}

#[test]
fn dense_norm_keeps_small_entries_f64() {
    check_dense::<f64>();
}

#[test]
fn dense_norm_keeps_small_entries_c64() {
    check_dense::<Complex64>();
}

#[test]
fn dense_norm_keeps_small_entries_f32() {
    check_dense::<f32>();
}

#[test]
fn dense_norm_keeps_small_entries_c32() {
    check_dense::<Complex32>();
}

/// Squares that overflow, underflow, or are subnormal take the scaled sum.
fn check_extreme<T: StorageScalar + ScalarTensorElement>() {
    let len = 16_384;
    for exponent in [900, 510, -480, -511, -530, -900] {
        let scale = 2.0_f64.powi(exponent);
        for large in large_positions(len) {
            let label = format!("{} 2^{exponent}, {} large", T::KIND, large.len());
            let (data, expected) = entries::<T>(len, &large, scale);
            let x = IdxTensor::from_dense(vec![DynIndex::new_dyn(len)], data).unwrap();
            let expected = expected.sqrt() * scale;
            assert_accurate(x.norm().unwrap(), expected, &label);
            let axes = vec![DynIndex::new_dyn(128), DynIndex::new_dyn(128)];
            let x = IdxTensor::from_dense(axes, x.to_vec::<T>().unwrap()).unwrap();
            let view = x.permute(&[1, 0]).unwrap();
            assert_accurate(view.norm().unwrap(), expected, &label);
        }
    }
}

#[test]
fn extreme_magnitudes_keep_small_entries() {
    check_extreme::<f64>();
    check_extreme::<Complex64>();
}

#[test]
fn largest_and_smallest_magnitudes_are_scaled_without_loss() {
    let norm = |data: Vec<f64>| {
        let index = DynIndex::new_dyn(data.len());
        let x = IdxTensor::from_dense(vec![index], data).unwrap();
        x.norm().unwrap()
    };
    let tiniest = f64::from_bits(1);
    assert_eq!(norm(vec![f64::MAX]), f64::MAX);
    assert_eq!(norm(vec![f64::MAX; 4]), f64::INFINITY);
    assert_eq!(norm(vec![tiniest]), tiniest);
    assert_eq!(norm(vec![3.0 * tiniest, 4.0 * tiniest]), 5.0 * tiniest);
    assert_eq!(norm(vec![tiniest, f64::MAX, tiniest]), f64::MAX);
}

fn check_noncontiguous<T: StorageScalar + ScalarTensorElement>() {
    let (rows, columns) = (128, 512);
    let indices = vec![DynIndex::new_dyn(rows), DynIndex::new_dyn(columns)];
    for large in large_positions(rows * columns) {
        let (data, expected) = entries::<T>(rows * columns, &large, 1.0);
        let view = IdxTensor::from_dense(indices.clone(), data)
            .unwrap()
            .permute(&[1, 0])
            .unwrap();
        assert!(view.dense_vector_slice::<T>().is_none());
        let label = format!("{} transposed, {} large", T::KIND, large.len());
        assert_accurate(view.norm_squared().unwrap(), expected, &label);
    }
    // Short, because the constructor embeds the payload in a dense matrix.
    let len = 1024;
    for large in large_positions(len) {
        let (data, expected) = entries::<T>(len, &large, 1.0);
        let axes = vec![DynIndex::new_dyn(len), DynIndex::new_dyn(len)];
        let diagonal = IdxTensor::from_diag(axes, data).unwrap();
        let label = format!("{} diagonal, {} large", T::KIND, large.len());
        assert_accurate(diagonal.norm_squared().unwrap(), expected, &label);
    }
}

#[test]
fn noncontiguous_norm_keeps_small_entries() {
    check_noncontiguous::<f64>();
    check_noncontiguous::<Complex64>();
    check_noncontiguous::<f32>();
    check_noncontiguous::<Complex32>();
}

#[test]
fn scaled_sum_is_accurate_for_rising_and_falling_entries() {
    let n = 100_000_u64;
    let expected = (n * (n + 1) * (2 * n + 1) / 6) as f64;
    let sum = |values: &mut dyn Iterator<Item = u64>| {
        let mut sum = Lassq::default();
        values.for_each(|k| sum.add_complex(Complex64::new(k as f64, 0.0)));
        sum.norm().powi(2)
    };
    assert_accurate(sum(&mut (1..=n)), expected, "rising");
    assert_accurate(sum(&mut (1..=n).rev()), expected, "falling");
}

#[test]
fn isapprox_counts_small_differences() {
    let len = 65_536;
    let index = DynIndex::new_dyn(len);
    let (data, squared) = entries::<f64>(len, &[0], 1.0);
    let x = IdxTensor::from_dense(vec![index.clone()], data).unwrap();
    let zero = IdxTensor::from_dense(vec![index], vec![0.0_f64; len]).unwrap();
    // The distance is 1 + 1.8e-12; the 1 alone is within the first tolerance.
    let distance = squared.sqrt();
    assert!(!x
        .isapprox(&zero, 1.0 + 0.5 * (distance - 1.0), 0.0)
        .unwrap());
    assert!(x
        .isapprox(&zero, 1.0 + 2.0 * (distance - 1.0), 0.0)
        .unwrap());
}

/// The distance `sqrt(2) * tiniest` rounds to `tiniest` as an `f64`.
#[test]
fn isapprox_does_not_round_subnormal_distances() {
    let tiniest = f64::from_bits(1);
    let index = DynIndex::new_dyn(3);
    let tensor = |data: [f64; 3]| IdxTensor::from_dense(vec![index.clone()], data.to_vec());
    let approx = |lhs: [f64; 3], rhs: [f64; 3], atol: f64, rtol: f64| {
        let (lhs, rhs) = (tensor(lhs).unwrap(), tensor(rhs).unwrap());
        lhs.isapprox(&rhs, atol, rtol).unwrap()
    };
    let (small, zero) = ([tiniest, tiniest, 0.0], [0.0; 3]);
    assert!(!approx(small, zero, tiniest, 0.0));
    assert!(approx(small, zero, 2.0 * tiniest, 0.0));
    assert!(approx([tiniest, 0.0, 0.0], zero, tiniest, 0.0));

    // The same distance relative to a norm of 1.
    let (lhs, rhs) = ([tiniest, tiniest, 1.0], [0.0, 0.0, 1.0]);
    assert!(!approx(lhs, rhs, 0.0, tiniest));
    assert!(approx(lhs, rhs, 0.0, 2.0 * tiniest));

    // Tolerances and norms at opposite ends of the range.
    let huge = 2.0_f64.powi(1023);
    assert!(approx(small, zero, f64::MAX, 0.0));
    assert!(!approx([huge, 0.0, 0.0], zero, tiniest, tiniest));
    assert!(approx([huge, 0.0, 0.0], zero, huge, 0.0));
    assert!(approx([huge, 0.0, 0.0], zero, 0.0, 1.0));
    assert!(!approx([huge, 0.0, 0.0], zero, 0.0, 1.0 - f64::EPSILON));
    assert!(approx([huge, tiniest, 0.0], [huge, 0.0, 0.0], 0.0, tiniest));
}
