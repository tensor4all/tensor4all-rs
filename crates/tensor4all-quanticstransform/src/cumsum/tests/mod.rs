use super::*;
use tensor4all_simplett::AbstractTensorTrain;

#[test]
fn test_lower_triangle_tensor() {
    let t = lower_triangle_tensor();

    // State 0 -> State 0: diagonal
    assert_eq!(t[0][0][0][0], Complex64::one());
    assert_eq!(t[0][0][1][1], Complex64::one());

    // State 0 -> State 1: y > x
    assert_eq!(t[0][1][1][0], Complex64::one());

    // State 0 -> nowhere: y < x
    assert_eq!(t[0][0][0][1], Complex64::zero());
    assert_eq!(t[0][1][0][1], Complex64::zero());

    // State 1 -> State 1: all ones
    assert_eq!(t[1][1][0][0], Complex64::one());
    assert_eq!(t[1][1][0][1], Complex64::one());
    assert_eq!(t[1][1][1][0], Complex64::one());
    assert_eq!(t[1][1][1][1], Complex64::one());
}

#[test]
fn test_cumsum_mpo_structure() {
    let mpo = cumsum_mpo(4).unwrap();
    assert_eq!(mpo.len(), 4);

    // First tensor: shape (1, 4, 2)
    assert_eq!(mpo.site_tensor(0).left_dim(), 1);
    assert_eq!(mpo.site_tensor(0).site_dim(), 4);
    assert_eq!(mpo.site_tensor(0).right_dim(), 2);

    // Middle tensors: shape (2, 4, 2)
    assert_eq!(mpo.site_tensor(1).left_dim(), 2);
    assert_eq!(mpo.site_tensor(1).site_dim(), 4);
    assert_eq!(mpo.site_tensor(1).right_dim(), 2);

    // Last tensor: shape (2, 4, 1)
    assert_eq!(mpo.site_tensor(3).left_dim(), 2);
    assert_eq!(mpo.site_tensor(3).site_dim(), 4);
    assert_eq!(mpo.site_tensor(3).right_dim(), 1);
}

#[test]
fn test_cumsum_operator_creation() {
    let op = cumsum_operator(4);
    assert!(op.is_ok());
}

#[test]
fn test_cumsum_error_zero_sites() {
    let result = cumsum_operator(0);
    assert!(result.is_err());
}

#[test]
fn test_cumsum_error_one_site() {
    let result = cumsum_operator(1);
    assert!(result.is_err());
    let msg = result.unwrap_err().to_string();
    assert!(msg.contains("at least 2"), "unexpected error: {msg}");
}

#[test]
fn test_cumsum_error_oversized_site_list() {
    let error = cumsum_operator(usize::MAX).unwrap_err();
    assert!(error.to_string().contains("site list"));
}

#[test]
fn test_triangle_error_oversized_site_list() {
    let error = triangle_operator(usize::MAX, TriangleType::Lower).unwrap_err();
    assert!(error.to_string().contains("site list"));
}

#[test]
fn test_triangle_error_one_site() {
    let result = triangle_operator(1, TriangleType::Lower);
    assert!(result.is_err());
    let msg = result.unwrap_err().to_string();
    assert!(msg.contains("at least 2"), "unexpected error: {msg}");
}

/// Contract a triangular MPO into a dense matrix with big-endian bit order.
fn dense_matrix(mpo: &SimpleTensorTrain<Complex64>) -> Vec<Vec<Complex64>> {
    let r = mpo.len();
    let n = 1usize << r;
    let mut matrix = vec![vec![Complex64::zero(); n]; n];
    for (y, row) in matrix.iter_mut().enumerate() {
        for (x, cell) in row.iter_mut().enumerate() {
            let mut state = vec![Complex64::one()];
            for site in 0..r {
                let y_bit = (y >> (r - 1 - site)) & 1;
                let x_bit = (x >> (r - 1 - site)) & 1;
                let s = y_bit * 2 + x_bit;
                let t = mpo.site_tensor(site);
                let mut next = vec![Complex64::zero(); t.right_dim()];
                for (left, amp) in state.iter().enumerate() {
                    if amp.norm() == 0.0 {
                        continue;
                    }
                    for (right, out) in next.iter_mut().enumerate() {
                        *out += *amp * *t.get3(left, s, right);
                    }
                }
                state = next;
            }
            *cell = state[0];
        }
    }
    matrix
}

#[test]
fn test_triangle_mpo_dense_both_orientations() {
    for r in 2..=3 {
        let n = 1usize << r;
        let lower = dense_matrix(&triangle_mpo(r, TriangleType::Lower).unwrap());
        let upper = dense_matrix(&triangle_mpo(r, TriangleType::Upper).unwrap());
        let cumsum = dense_matrix(&cumsum_mpo(r).unwrap());

        for i in 0..n {
            for j in 0..n {
                let lower_expected = if i > j {
                    Complex64::one()
                } else {
                    Complex64::zero()
                };
                let upper_expected = if i < j {
                    Complex64::one()
                } else {
                    Complex64::zero()
                };
                assert_eq!(lower[i][j], lower_expected, "lower r={r} [{i},{j}]");
                assert_eq!(upper[i][j], upper_expected, "upper r={r} [{i},{j}]");
                assert_eq!(cumsum[i][j], lower_expected, "cumsum r={r} [{i},{j}]");
            }
        }
    }
}

#[test]
fn test_triangle_mpo_rank_validation_and_context() {
    for triangle in [TriangleType::Lower, TriangleType::Upper] {
        for r in [0, 1] {
            let error = triangle_mpo(r, triangle).unwrap_err();
            assert_eq!(
                error.to_string(),
                format!("Number of sites must be at least 2, got {r}")
            );
        }
    }
    let error = cumsum_mpo(1).unwrap_err();
    assert_eq!(
        error.to_string(),
        "Number of sites must be at least 2, got 1"
    );

    let cumsum_error = cumsum_mpo(usize::MAX).unwrap_err();
    assert!(
        cumsum_error
            .to_string()
            .contains("cumulative-sum MPO site list"),
        "unexpected error: {cumsum_error}"
    );
    let triangle_error = triangle_mpo(usize::MAX, TriangleType::Upper).unwrap_err();
    assert!(
        triangle_error
            .to_string()
            .contains("triangle MPO site list"),
        "unexpected error: {triangle_error}"
    );
}
