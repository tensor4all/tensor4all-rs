use super::*;
use approx::assert_relative_eq;

#[test]
fn test_chebyshev_grid() {
    let (grid, weights) = chebyshev_grid(4).unwrap();

    // Check endpoints
    assert_relative_eq!(grid[0], 0.0, epsilon = 1e-10);
    assert_relative_eq!(grid[4], 1.0, epsilon = 1e-10);

    // Check symmetry around 0.5
    assert_relative_eq!(grid[1] + grid[3], 1.0, epsilon = 1e-10);
    assert_relative_eq!(grid[2], 0.5, epsilon = 1e-10);

    // Weights should be non-zero
    for w in &weights {
        assert!(w.abs() > 1e-20);
    }
}

#[test]
fn test_lagrange_polynomial_at_grid_points() {
    let (grid, weights) = chebyshev_grid(5).unwrap();
    // P_alpha(grid[alpha]) = 1
    for alpha in 0..=5 {
        let val = lagrange_polynomial(&grid, &weights, alpha, grid[alpha]);
        assert_relative_eq!(val, 1.0, epsilon = 1e-10);
    }

    // P_alpha(grid[beta]) = 0 for alpha != beta
    for alpha in 0..=5 {
        for beta in 0..=5 {
            if alpha != beta {
                let val = lagrange_polynomial(&grid, &weights, alpha, grid[beta]);
                assert_relative_eq!(val, 0.0, epsilon = 1e-10);
            }
        }
    }
}

#[test]
fn test_fourier_mpo_structure() {
    let options = FourierOptions::default();
    assert_eq!(options.max_bond_dim, None);

    let bits = 12;
    let cores = fourier_cores(bits, &options).unwrap();
    assert_eq!(cores.len(), bits);

    // The default is tolerance-limited and reaches beyond the old cap of 12.
    let max_uncapped_bond = cores[..bits - 1]
        .iter()
        .map(|core| core.shape()[2])
        .max()
        .unwrap();
    assert!(max_uncapped_bond > 12);
    assert!(max_uncapped_bond <= options.k + 1);

    // An explicitly requested cap still bounds every per-axis bond.
    let capped_options = FourierOptions {
        max_bond_dim: Some(12),
        ..options
    };
    let capped_cores = fourier_cores(bits, &capped_options).unwrap();
    assert!(capped_cores[..bits - 1]
        .iter()
        .all(|core| core.shape()[2] <= 12));
}

#[test]
fn test_fourier_operator_creation() {
    let options = FourierOptions::default();
    let op = quantics_fourier_operator(4, options);
    assert!(op.is_ok());
}

#[test]
fn test_ftcore_creation() {
    let options = FourierOptions::default();
    let ft = FTCore::new(4, options);
    assert!(ft.is_ok());

    let ft = ft.unwrap();
    assert_eq!(ft.r(), 4);

    let forward = ft.forward();
    assert!(forward.is_ok());

    let backward = ft.backward();
    assert!(backward.is_ok());
}

#[test]
fn test_fourier_inverse_sign() {
    let forward_options = FourierOptions::forward();
    let inverse_options = FourierOptions::inverse();

    assert_eq!(forward_options.sign, -1.0);
    assert_eq!(inverse_options.sign, 1.0);
}

#[test]
fn test_fourier_rejects_invalid_options_before_allocation() {
    for sign in [0.0, 2.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let options = FourierOptions {
            sign,
            ..FourierOptions::default()
        };
        let error = quantics_fourier_operator(usize::MAX, options).unwrap_err();
        assert!(matches!(
            error,
            QuanticsTransformError::InvalidConfiguration { .. }
        ));
    }

    for tolerance in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let options = FourierOptions {
            tolerance,
            ..FourierOptions::default()
        };
        let error = FTCore::new(usize::MAX, options).err().unwrap();
        assert!(matches!(
            error,
            QuanticsTransformError::InvalidConfiguration { .. }
        ));
    }

    for options in [
        FourierOptions {
            max_bond_dim: Some(0),
            ..FourierOptions::default()
        },
        FourierOptions {
            k: 0,
            ..FourierOptions::default()
        },
    ] {
        let error = quantics_fourier_operator(usize::MAX, options).unwrap_err();
        assert!(matches!(
            error,
            QuanticsTransformError::InvalidConfiguration { .. }
        ));
    }
}

#[test]
fn test_fourier_error_zero_sites() {
    let error = quantics_fourier_operator(0, FourierOptions::default()).unwrap_err();
    assert!(matches!(
        error,
        QuanticsTransformError::InvalidConfiguration { .. }
    ));
}

#[test]
fn test_fourier_error_one_site() {
    let options = FourierOptions::default();
    let error = quantics_fourier_operator(1, options).unwrap_err();
    assert!(matches!(
        &error,
        QuanticsTransformError::InvalidConfiguration { .. }
    ));
    let msg = error.to_string();
    assert!(msg.contains("at least 2"), "unexpected error: {msg}");
}

#[test]
fn test_fourier_error_oversized_site_list() {
    let error = quantics_fourier_operator(usize::MAX, FourierOptions::default()).unwrap_err();
    assert!(error.to_string().contains("site list"));
}

#[test]
fn test_ftcore_error_one_site() {
    let options = FourierOptions::default();
    let result = FTCore::new(1, options);
    assert!(result.is_err());
    let msg = result.err().unwrap().to_string();
    assert!(msg.contains("at least 2"), "unexpected error: {msg}");
}

#[test]
fn test_fourier_rejects_zero_chebyshev_order() {
    let options = FourierOptions {
        k: 0,
        ..FourierOptions::default()
    };
    let error = quantics_fourier_operator(2, options).unwrap_err();
    assert!(error.to_string().contains("k must be positive"));
}

#[test]
fn test_fourier_rejects_quadratic_core_element_overflow() {
    let options = FourierOptions {
        k: usize::MAX / 4,
        ..FourierOptions::default()
    };
    let error = quantics_fourier_operator(2, options).unwrap_err();
    assert!(
        error.to_string().contains("Fourier core tensor"),
        "unexpected error: {error}"
    );
}

#[test]
fn test_fourier_grid_reports_actual_capacity_failure() {
    let error = chebyshev_grid(usize::MAX - 1).unwrap_err();
    assert!(
        error.to_string().contains("allocation failed"),
        "unexpected error: {error}"
    );
}

#[test]
fn test_fourier_tensor3_checks_byte_limit_before_wrapper() {
    let count = isize::MAX as usize / (4 * std::mem::size_of::<Complex64>()) + 1;
    let error = checked_tensor3_size(1, 4, count, "Fourier test tensor").unwrap_err();
    assert!(error.to_string().contains("byte length"));
}

#[test]
fn test_fourier_core_size_checks_product() {
    let error = checked_fourier_core_size(usize::MAX / 4).unwrap_err();
    assert!(error.to_string().contains("Fourier core tensor"));
}

#[test]
fn test_fourier_tensor4_checks_byte_limit_before_wrapper() {
    let count = isize::MAX as usize / std::mem::size_of::<Complex64>() + 1;
    let error = checked_tensor4_size([1, 1, 1, count], "Fourier test core").unwrap_err();
    assert!(error.to_string().contains("byte length"));
}
