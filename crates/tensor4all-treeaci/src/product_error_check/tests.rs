use tensor4all_tensorbackend::ScaledSumSquares;

#[test]
fn a_nonzero_ratio_that_underflows_still_fails_a_zero_tolerance() {
    let mut residual = ScaledSumSquares::default();
    residual.add_component(1.0e-200);
    let mut product = ScaledSumSquares::default();
    product.add_component(1.0e200);

    assert_eq!(residual.ratio_to(&product), 0.0);
    assert!(!residual.is_at_most_times(0.0, &product));
    assert!(residual.is_at_most_times(f64::MIN_POSITIVE, &product));
}
