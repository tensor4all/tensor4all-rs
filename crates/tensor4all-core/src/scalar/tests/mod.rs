use super::*;

fn test_scalar_generic<T: Scalar>() {
    let one = T::from_f64(1.0);
    let two = T::from_f64(2.0);

    // Basic arithmetic
    let sum = one + one;
    assert!((sum.abs_sq() - 4.0).abs() < 1e-10);

    // Conjugate (for real, conj is identity)
    let conj_two = two.conj();
    assert!((conj_two.abs_sq() - 4.0).abs() < 1e-10);

    // NaN check
    assert!(!one.is_nan());
}

#[test]
fn test_scalar_f64() {
    test_scalar_generic::<f64>();
}

#[test]
fn test_scalar_f32() {
    test_scalar_generic::<f32>();
}

#[test]
fn test_scalar_c64() {
    test_scalar_generic::<Complex64>();

    // Complex-specific test
    let z = Complex64::new(3.0, 4.0);
    assert!((z.abs_sq() - 25.0).abs() < 1e-10);
    assert!((z.abs_val() - 5.0).abs() < 1e-10);

    let z_conj = z.conj();
    assert!((z_conj.re - 3.0).abs() < 1e-10);
    assert!((z_conj.im - (-4.0)).abs() < 1e-10);
}

#[test]
fn test_scalar_c32() {
    test_scalar_generic::<Complex32>();
}

#[test]
fn scalar_c64_magnitude_comparisons_handle_unequal_subnormal_square_keys() {
    let c64_large = Complex64::new(1.4e-162, 1.4e-162);
    let c64_small = Complex64::new(1.7e-162, 0.0);
    let c64_large_sq = c64_large.abs_sq();
    let c64_small_sq = c64_small.abs_sq();
    assert!(c64_large_sq < c64_small_sq);
    assert!(c64_large.abs_sq_is_greater(c64_large_sq, c64_small, c64_small_sq));
    assert!(!c64_small.abs_sq_is_greater(c64_small_sq, c64_large, c64_large_sq));
    assert!(c64_large.abs_val_is_greater(
        c64_large_sq,
        c64_large_sq.sqrt(),
        c64_small,
        c64_small_sq,
        c64_small_sq.sqrt(),
    ));
    assert!(!c64_small.abs_val_is_greater(
        c64_small_sq,
        c64_small_sq.sqrt(),
        c64_large,
        c64_large_sq,
        c64_large_sq.sqrt(),
    ));
}

#[test]
fn scalar_c32_magnitude_comparisons_handle_unequal_subnormal_square_keys() {
    let c32_large = Complex32::new(2.3e-23, 2.3e-23);
    let c32_small = Complex32::new(2.8e-23, 0.0);
    let c32_large_sq = c32_large.abs_sq();
    let c32_small_sq = c32_small.abs_sq();
    assert!(c32_large_sq < c32_small_sq);
    assert!(c32_large.abs_sq_is_greater(c32_large_sq, c32_small, c32_small_sq));
    assert!(!c32_small.abs_sq_is_greater(c32_small_sq, c32_large, c32_large_sq));
    assert!(c32_large.abs_val_is_greater(
        c32_large_sq,
        c32_large_sq.sqrt(),
        c32_small,
        c32_small_sq,
        c32_small_sq.sqrt(),
    ));
    assert!(!c32_small.abs_val_is_greater(
        c32_small_sq,
        c32_small_sq.sqrt(),
        c32_large,
        c32_large_sq,
        c32_large_sq.sqrt(),
    ));
}

#[test]
fn scalar_magnitude_comparisons_keep_nan_and_infinity_ordering() {
    let nan = f64::NAN;
    assert!(!1.0_f64.abs_sq_is_greater(1.0, nan, nan));
    assert!(!nan.abs_sq_is_greater(nan, 1.0, 1.0));

    let infinity = f64::INFINITY;
    let finite_overflow = 1.0e200_f64;
    assert!(infinity.abs_sq_is_greater(
        infinity.abs_sq(),
        finite_overflow,
        finite_overflow.abs_sq(),
    ));
}

#[test]
fn test_abs_and_abs_val_f64() {
    let x: f64 = -3.5;
    // abs returns the absolute value
    assert!((Scalar::abs(x) - 3.5).abs() < 1e-10);
    // abs_val returns the same as abs for real types
    assert!((x.abs_val() - 3.5).abs() < 1e-10);
}

#[test]
fn test_abs_and_abs_val_f32() {
    let x: f32 = -2.5;
    // abs returns the absolute value
    assert!((Scalar::abs(x) - 2.5).abs() < 1e-6);
    // abs_val returns f64
    assert!((x.abs_val() - 2.5).abs() < 1e-6);
}

#[test]
fn test_abs_and_abs_val_c64() {
    let z = Complex64::new(3.0, 4.0);
    // abs returns Complex64 with re=|z|, im=0
    let z_abs = Scalar::abs(z);
    assert!((z_abs.re - 5.0).abs() < 1e-10);
    assert!(z_abs.im.abs() < 1e-10);
    // abs_val returns f64
    assert!((z.abs_val() - 5.0).abs() < 1e-10);
}

#[test]
fn test_abs_and_abs_val_c32() {
    let z = Complex32::new(3.0, 4.0);
    // abs returns Complex32 with re=|z|, im=0
    let z_abs = Scalar::abs(z);
    assert!((z_abs.re - 5.0).abs() < 1e-5);
    assert!(z_abs.im.abs() < 1e-5);
    // abs_val returns f64
    assert!((z.abs_val() - 5.0).abs() < 1e-5);
}
