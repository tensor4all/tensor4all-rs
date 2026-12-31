use super::*;
use num_complex::{Complex32, Complex64};
use tensor4all_simplett::TTScalar;

#[test]
fn test_opt_first_pivot_finds_nonzero() {
    // Function that is zero at origin but nonzero elsewhere
    let f = |idx: &MultiIndex| (idx[0] as f64 + idx[1] as f64 + 1.0).powi(2);
    let local_dims = vec![4, 4];
    let first_pivot = vec![0, 0]; // f(0,0) = 1.0

    let pivot = opt_first_pivot::<f64, _>(&f, &local_dims, &first_pivot, 1000);
    // Should find the maximum: f(3,3) = 49.0
    assert_eq!(pivot, vec![3, 3]);
}

#[test]
fn test_opt_first_pivot_already_optimal() {
    let f = |idx: &MultiIndex| idx[0] as f64 * idx[1] as f64;
    let local_dims = vec![4, 4];
    let first_pivot = vec![3, 3]; // Already at maximum

    let pivot = opt_first_pivot::<f64, _>(&f, &local_dims, &first_pivot, 1000);
    assert_eq!(pivot, vec![3, 3]);
}

#[test]
fn test_opt_first_pivot_complex() {
    use num_complex::Complex64;
    let f = |idx: &MultiIndex| Complex64::new(idx[0] as f64 * 2.0, idx[1] as f64 * 3.0);
    let local_dims = vec![4, 4];
    let first_pivot = vec![0, 0];

    let pivot = opt_first_pivot::<Complex64, _>(&f, &local_dims, &first_pivot, 1000);
    // Maximum |f| at (3, 3) = |6 + 9i| = sqrt(117)
    assert_eq!(pivot, vec![3, 3]);
}

fn assert_opt_first_pivot_selects<T>(values: &[T], expected: usize)
where
    T: Scalar + TTScalar,
{
    let f = |idx: &MultiIndex| values[idx[0]];
    let pivot = opt_first_pivot::<T, _>(&f, &[values.len()], &vec![0], 1);
    assert_eq!(pivot, vec![expected]);
}

#[test]
fn opt_first_pivot_preserves_normal_choices_and_handles_extreme_finite_values() {
    assert_opt_first_pivot_selects(&[1.0_f64, -2.0, 2.0], 1);
    assert_opt_first_pivot_selects(&[1.0_f32, -2.0, 2.0], 1);
    assert_opt_first_pivot_selects(
        &[
            Complex64::new(1.0, 0.0),
            Complex64::new(0.0, -2.0),
            Complex64::new(2.0, 0.0),
        ],
        1,
    );
    assert_opt_first_pivot_selects(
        &[
            Complex32::new(1.0, 0.0),
            Complex32::new(0.0, -2.0),
            Complex32::new(2.0, 0.0),
        ],
        1,
    );

    for values in [
        vec![1.5e154_f64, 2.0e154],
        vec![1.0e-162_f64, 1.5e-162],
        vec![1.5e154_f64, 2.0e154, 1.0e100, 1.0e-162],
    ] {
        assert_opt_first_pivot_selects(&values, 1);
    }
    for values in [
        vec![2.0e19_f32, 3.0e19],
        vec![1.0e-23_f32, 1.5e-23],
        vec![2.0e19_f32, 3.0e19, 1.0e10, 1.0e-23],
    ] {
        assert_opt_first_pivot_selects(&values, 1);
    }
    for values in [
        vec![
            Complex64::new(1.0e154, 1.0e154),
            Complex64::new(1.1e154, 1.1e154),
        ],
        vec![
            Complex64::new(f64::MAX, f64::MAX * 0.5),
            Complex64::new(f64::MAX, f64::MAX),
        ],
        vec![
            Complex64::new(0.5e-162, 0.5e-162),
            Complex64::new(0.8e-162, 0.8e-162),
        ],
        vec![
            Complex64::new(1.0e154, 1.0e154),
            Complex64::new(1.1e154, 1.1e154),
            Complex64::new(1.0, 0.0),
            Complex64::new(1.0e-162, 0.0),
        ],
    ] {
        assert_opt_first_pivot_selects(&values, 1);
    }
    for values in [
        vec![
            Complex32::new(1.5e19, 1.5e19),
            Complex32::new(2.0e19, 2.0e19),
        ],
        vec![
            Complex32::new(f32::MAX, f32::MAX * 0.5),
            Complex32::new(f32::MAX, f32::MAX),
        ],
        vec![
            Complex32::new(0.5e-23, 0.5e-23),
            Complex32::new(0.8e-23, 0.8e-23),
        ],
        vec![
            Complex32::new(1.5e19, 1.5e19),
            Complex32::new(2.0e19, 2.0e19),
            Complex32::new(1.0, 0.0),
            Complex32::new(1.0e-23, 0.0),
        ],
    ] {
        assert_opt_first_pivot_selects(&values, 1);
    }
}

#[test]
fn opt_first_pivot_promotes_overflowing_candidate_found_from_normal_start() {
    // Starts at a normal finite value and later meets a candidate whose squared
    // magnitude overflows, exercising the fast-to-cold handover and promotion of
    // the pending overflowing candidate.
    assert_opt_first_pivot_selects(&[1.0_f64, 2.0e154_f64], 1);
    assert_opt_first_pivot_selects(&[1.0_f32, 2.0e19_f32], 1);
}

#[test]
fn opt_first_pivot_continues_extreme_scale_sweeps_until_convergence() {
    let scales = [1.0_f64, 1.0e154, 1.0e-163, 1.0e-200];
    let actual: Vec<_> = scales
        .iter()
        .map(|&scale| {
            let f = |idx: &MultiIndex| match (idx[0], idx[1]) {
                (0, 0) => 1.5 * scale,
                (0, 1) => 2.0 * scale,
                (1, 0) => 1.4 * scale,
                (1, 1) => 3.0 * scale,
                _ => unreachable!(),
            };
            opt_first_pivot::<f64, _>(&f, &[2, 2], &vec![0, 0], 10)
        })
        .collect();
    assert_eq!(actual, vec![vec![1, 1]; scales.len()]);
}

#[test]
fn opt_first_pivot_handles_all_zero_values_without_re_evaluating_the_best() {
    let calls = std::cell::Cell::new(0);
    let f = |_idx: &MultiIndex| {
        calls.set(calls.get() + 1);
        0.0_f64
    };

    let pivot = opt_first_pivot::<f64, _>(&f, &[2, 2], &vec![0, 0], 10);

    assert_eq!(pivot, vec![0, 0]);
    assert_eq!(calls.get(), 5);
}

#[test]
fn opt_first_pivot_orders_complex64_subnormal_keys_by_stable_magnitude() {
    use num_complex::Complex64 as C64;

    let cases64 = [
        ([C64::new(1.6e-162, 1.6e-162), C64::new(2.5e-162, 0.0)], 1),
        ([C64::new(2.5e-162, 0.0), C64::new(1.6e-162, 1.6e-162)], 0),
        ([C64::new(2.0e-162, 0.0), C64::new(1.5e-162, 1.5e-162)], 1),
        ([C64::new(1.5e-162, 1.5e-162), C64::new(2.0e-162, 0.0)], 0),
        ([C64::new(1.4e-162, 1.4e-162), C64::new(1.7e-162, 0.0)], 0),
        ([C64::new(1.7e-162, 0.0), C64::new(1.4e-162, 1.4e-162)], 1),
    ];
    let actual64: Vec<_> = cases64
        .iter()
        .map(|(values, _)| {
            let f = |idx: &MultiIndex| values[idx[0]];
            opt_first_pivot::<C64, _>(&f, &[2], &vec![0], 1)[0]
        })
        .collect();
    let expected64: Vec<_> = cases64.iter().map(|(_, expected)| *expected).collect();
    assert_eq!(actual64, expected64);
}

#[test]
fn opt_first_pivot_orders_complex32_subnormal_keys_by_stable_magnitude() {
    use num_complex::Complex32 as C32;

    let cases32 = [
        ([C32::new(2.3e-23, 2.3e-23), C32::new(2.8e-23, 0.0)], 0),
        ([C32::new(2.8e-23, 0.0), C32::new(2.3e-23, 2.3e-23)], 1),
        ([C32::new(2.7e-23, 2.7e-23), C32::new(4.5e-23, 0.0)], 1),
        ([C32::new(4.5e-23, 0.0), C32::new(2.7e-23, 2.7e-23)], 0),
    ];
    let actual32: Vec<_> = cases32
        .iter()
        .map(|(values, _)| {
            let f = |idx: &MultiIndex| values[idx[0]];
            opt_first_pivot::<C32, _>(&f, &[2], &vec![0], 1)[0]
        })
        .collect();
    let expected32: Vec<_> = cases32.iter().map(|(_, expected)| *expected).collect();
    assert_eq!(actual32, expected32);
}
