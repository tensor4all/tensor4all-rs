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

#[test]
fn discarded_norm_splits_the_dropped_singular_values() {
    let s = [12.0, 4.0, 3.0, 0.0];
    let of = |policy_rank, rank| DiscardedNorm::of_singular_values(&s, policy_rank, rank);
    // The policy keeps three values and a cap of one drops two of them.
    let both = DiscardedNorm {
        total: 5.0,
        by_max_bond_dim: 5.0,
    };
    assert_eq!(of(3, 1), both);
    assert_eq!(of(2, 1).by_max_bond_dim, 4.0);
    assert_eq!(of(2, 1).total, 5.0);
    assert_eq!(of(2, 2).by_max_bond_dim, 0.0);
    assert_eq!(of(2, 2).total, 3.0);
    assert_eq!(of(4, 4), DiscardedNorm::default());
    // An empty spectrum has the policy rank one and the rank zero.
    let empty = DiscardedNorm::of_singular_values(&[], 1, 0);
    assert_eq!(empty, DiscardedNorm::default());
    // The squares of these values underflow and overflow.
    for scale in [1e-200, 1e200] {
        let values = [4.0 * scale, 3.0 * scale];
        let all = DiscardedNorm::of_singular_values(&values, 2, 0).total;
        assert!((all - 5.0 * scale).abs() < 1e-14 * scale);
    }
}

#[test]
fn relative_discarded_norm_divides_both_parts() {
    let discarded = DiscardedNorm {
        total: 5.0,
        by_max_bond_dim: 4.0,
    };
    let relative = discarded.relative_to(20.0);
    assert_eq!((relative.total, relative.by_max_bond_dim), (0.25, 0.2));
    // A zero tensor loses nothing, so the division by zero is not taken.
    let nothing = DiscardedNorm::default();
    assert_eq!(nothing.relative_to(0.0), nothing);
}
