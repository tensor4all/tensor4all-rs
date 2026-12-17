use super::*;

#[test]
fn test_svd_truncation_policy_defaults() {
    let policy = SvdTruncationPolicy::new(1e-12);
    assert_eq!(policy.threshold, 1e-12);
    assert_eq!(policy.scale, ThresholdScale::Relative);
    assert_eq!(policy.measure, SingularValueMeasure::Value);
    assert_eq!(policy.rule, TruncationRule::PerValue);
}

#[test]
fn test_svd_truncation_policy_builders() {
    let policy = SvdTruncationPolicy::new(1e-8)
        .with_absolute()
        .with_squared_values()
        .with_discarded_tail_sum();
    assert_eq!(policy.scale, ThresholdScale::Absolute);
    assert_eq!(policy.measure, SingularValueMeasure::SquaredValue);
    assert_eq!(policy.rule, TruncationRule::DiscardedTailSum);
}

#[test]
fn test_decomposition_alg() {
    assert!(DecompositionAlg::SVD.is_svd_based());
    assert!(DecompositionAlg::RSVD.is_svd_based());
    assert!(!DecompositionAlg::QR.is_svd_based());
    assert!(!DecompositionAlg::LU.is_svd_based());
    assert!(!DecompositionAlg::CI.is_svd_based());

    assert!(DecompositionAlg::SVD.is_orthogonal());
    assert!(DecompositionAlg::RSVD.is_orthogonal());
    assert!(DecompositionAlg::QR.is_orthogonal());
    assert!(!DecompositionAlg::LU.is_orthogonal());
    assert!(!DecompositionAlg::CI.is_orthogonal());
}

#[test]
fn test_decomposition_alg_default() {
    let alg: DecompositionAlg = Default::default();
    assert_eq!(alg, DecompositionAlg::SVD);
}

#[test]
fn test_svd_truncation_policy_retained_rank() {
    let s = [1.0, 0.09, 0.09, 0.09, 0.001];
    assert_eq!(SvdTruncationPolicy::new(0.1).retained_rank(&s), 1);
    let tail = SvdTruncationPolicy::new(0.01)
        .with_squared_values()
        .with_discarded_tail_sum();
    // Relative to sum(s^2) = 1.0243: dropping 0.09, 0.09 and 0.001 gives
    // 0.016201 / 1.0243 > 0.01, dropping 0.09 and 0.001 gives 0.008101 / 1.0243 <= 0.01.
    assert_eq!(tail.retained_rank(&s), 3);
    assert_eq!(SvdTruncationPolicy::new(0.5).retained_rank(&[]), 1);
    assert_eq!(SvdTruncationPolicy::new(0.5).retained_rank(&[0.0, 0.0]), 1);
}
