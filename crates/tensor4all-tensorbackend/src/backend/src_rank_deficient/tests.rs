use super::*;
use crate::CpuEngine;

fn estimate(
    rank: usize,
    width: usize,
    values: &[f64],
) -> std::result::Result<SrcErrorEstimate, BackendLinalgError> {
    let factor = Matrix::from_col_major_vec(rank, width, values.to_vec());
    src_error_estimate_rank_deficient_in(&mut CpuEngine::serial(), &factor, 8)
}

#[test]
fn rejects_factors_without_dropped_columns_or_finite_scale() {
    assert!(estimate(0, 2, &[]).is_err());
    assert!(estimate(2, 2, &[1.0, 0.0, 0.0, 1.0]).is_err());
    assert!(estimate(2, 1, &[1.0, 0.0]).is_err());
    assert!(estimate(1, 2, &[0.0, 0.0]).is_err());
    assert!(estimate(1, 2, &[1.0, f64::NAN]).is_err());
    assert!(estimate(1, 2, &[1.0, f64::INFINITY]).is_err());
}

#[test]
fn scales_with_the_factor_and_accepts_a_zero_column() {
    let values = [3.0, 0.0, 1.0, 0.5, 6.0, 0.0, 0.0, 0.0];
    let reference = estimate(2, 4, &values).unwrap();
    // Only column 1 has a distance, 0.5, from the span of the others.
    assert!((reference.error - 0.25).abs() < 1e-10);
    for scale in [1e-100, 1e-12, 1e12, 1e100] {
        let scaled = estimate(2, 4, &values.map(|value| scale * value)).unwrap();
        assert!((scaled.error / scale - reference.error).abs() < 1e-10);
        assert!((scaled.norm / scale - reference.norm).abs() < 1e-10);
    }
}
