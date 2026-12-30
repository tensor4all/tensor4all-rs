use super::ScaledSumSquares;

#[test]
fn ratio_to_keeps_precision_at_extreme_scales() {
    let expected = (1.0_f64 / 1.25).sqrt();
    for exponent in [-1000, -600, 600, 1000] {
        let scale = 2.0_f64.powi(exponent);
        let mut single = ScaledSumSquares::default();
        single.add_component(scale);
        let mut pair = ScaledSumSquares::default();
        pair.add_component(scale);
        pair.add_component(scale * 0.5);
        let ratio = single.ratio_to(&pair);
        let relative_error = (ratio / expected - 1.0).abs();
        assert!(
            relative_error <= 4.0 * f64::EPSILON,
            "2^{exponent}: {ratio:.17e}, expected {expected:.17e}, relative error {relative_error:.3e}"
        );
    }
}
