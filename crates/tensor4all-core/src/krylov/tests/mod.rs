use super::*;
use crate::defaults::idx_tensor::IdxTensor;
use crate::defaults::DynIndex;
use crate::tensor_index::{TensorErrorType, TensorIndex};
use crate::{TensorVectorSpace, TensorVectorSpaceError};
use num_complex::Complex64;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

mod bicgstab;
mod block_orth;
mod cg;
mod expm_accuracy;
mod expm_retries;
mod hermitian_errors;

fn with_gmres_profile<R>(f: impl FnOnce() -> R) -> R {
    crate::diagnostics::with_test_diagnostics(|config| config.gmres_profile = true, f)
}

#[derive(Debug, Clone)]
struct PlainVector {
    data: Vec<f64>,
}

impl TensorErrorType for PlainVector {
    type Error = TensorVectorSpaceError;
}

impl TensorIndex for PlainVector {
    type Index = DynIndex;

    fn external_indices(&self) -> Vec<Self::Index> {
        Vec::new()
    }

    fn replaceind(
        &self,
        _old_index: &Self::Index,
        _new_index: &Self::Index,
    ) -> std::result::Result<Self, Self::Error> {
        Ok(self.clone())
    }

    fn replace_indices(
        &self,
        _old_indices: &[Self::Index],
        _new_indices: &[Self::Index],
    ) -> std::result::Result<Self, Self::Error> {
        Ok(self.clone())
    }
}

impl TensorVectorSpace for PlainVector {
    fn is_single_precision(&self) -> bool {
        false
    }

    fn is_complex(&self) -> bool {
        false
    }

    fn norm_squared(&self) -> std::result::Result<f64, Self::Error> {
        Ok(self.data.iter().map(|x| x * x).sum())
    }

    fn axpby(
        &self,
        a: AnyScalar,
        other: &Self,
        b: AnyScalar,
    ) -> std::result::Result<Self, Self::Error> {
        if self.data.len() != other.data.len() {
            return Err(TensorVectorSpaceError::from(anyhow::anyhow!(
                "vector lengths must match"
            )));
        }
        if !(a.is_real() && b.is_real()) {
            return Err(TensorVectorSpaceError::from(anyhow::anyhow!(
                "PlainVector test helper only supports real coefficients"
            )));
        }
        let data = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(&x, &y)| a.real() * x + b.real() * y)
            .collect();
        Ok(Self { data })
    }

    fn scale(&self, scalar: AnyScalar) -> std::result::Result<Self, Self::Error> {
        if !scalar.is_real() {
            return Err(TensorVectorSpaceError::from(anyhow::anyhow!(
                "PlainVector test helper only supports real coefficients"
            )));
        }
        Ok(Self {
            data: self.data.iter().map(|&x| scalar.real() * x).collect(),
        })
    }

    fn inner_product(&self, other: &Self) -> std::result::Result<AnyScalar, Self::Error> {
        if self.data.len() != other.data.len() {
            return Err(TensorVectorSpaceError::from(anyhow::anyhow!(
                "vector lengths must match"
            )));
        }
        Ok(AnyScalar::new_real(
            self.data
                .iter()
                .zip(other.data.iter())
                .map(|(&x, &y)| x * y)
                .sum(),
        ))
    }

    fn maxabs(&self) -> std::result::Result<f64, Self::Error> {
        Ok(self.data.iter().map(|x| x.abs()).fold(0.0, f64::max))
    }
}

#[test]
fn hermitian_lanczos_lowest_eigenpair_diagonal_plain_vector() {
    let apply = |x: &PlainVector| -> Result<PlainVector> {
        Ok(PlainVector {
            data: vec![2.0 * x.data[0], -x.data[1], 4.0 * x.data[2]],
        })
    };
    let initial = PlainVector {
        data: vec![1.0, 1.0, 1.0],
    };

    let result =
        hermitian_lanczos_lowest_eigenpair(apply, &initial, &HermitianLanczosOptions::default())
            .unwrap();

    assert!(result.converged, "residual={}", result.residual_norm);
    assert!((result.eigenvalue + 1.0).abs() < 1.0e-10);
    assert!(result.residual_norm < 1.0e-8);
    assert!((result.eigenvector.data[1].abs() - 1.0).abs() < 1.0e-8);
}

#[test]
fn hermitian_lanczos_avoids_true_residual_matvec_on_every_iteration() {
    let apply_calls = AtomicUsize::new(0);
    let apply = |x: &PlainVector| -> Result<PlainVector> {
        apply_calls.fetch_add(1, Ordering::Relaxed);
        Ok(PlainVector {
            data: vec![2.0 * x.data[0], -x.data[1], 4.0 * x.data[2]],
        })
    };
    let initial = PlainVector {
        data: vec![1.0, 1.0, 1.0],
    };

    let result = hermitian_lanczos_lowest_eigenpair(
        apply,
        &initial,
        &HermitianLanczosOptions {
            max_iter: 3,
            rtol: 1.0e-12,
            ..HermitianLanczosOptions::default()
        },
    )
    .unwrap();

    assert!(result.converged, "residual={}", result.residual_norm);
    assert_eq!(result.iterations, 3);
    assert_eq!(apply_calls.load(Ordering::Relaxed), result.iterations + 1);
}

#[test]
fn hermitian_lanczos_lowest_eigenpair_rejects_zero_initial_vector() {
    let apply = |x: &PlainVector| -> Result<PlainVector> { Ok(x.clone()) };
    let initial = PlainVector {
        data: vec![0.0, 0.0],
    };

    let err =
        hermitian_lanczos_lowest_eigenpair(apply, &initial, &HermitianLanczosOptions::default())
            .unwrap_err();

    assert!(err.to_string().contains("zero initial vector"));
}

#[test]
fn hermitian_lanczos_lowest_eigenpair_complex_pauli_y() {
    let idx = DynIndex::new_dyn(2);
    let initial = make_vector_c64(
        vec![Complex64::new(1.0, 0.0), Complex64::new(0.25, 0.5)],
        &idx,
    );
    let minus_i = Complex64::new(0.0, -1.0);
    let plus_i = Complex64::new(0.0, 1.0);
    let pauli_y = [
        Complex64::new(0.0, 0.0),
        minus_i,
        plus_i,
        Complex64::new(0.0, 0.0),
    ];

    let result = hermitian_lanczos_lowest_eigenpair(
        |x: &IdxTensor| apply_matrix2_c64(x, &pauli_y),
        &initial,
        &HermitianLanczosOptions {
            max_iter: 4,
            rtol: 1.0e-12,
            ..HermitianLanczosOptions::default()
        },
    )
    .unwrap();

    assert!(result.converged, "residual={}", result.residual_norm);
    assert!((result.eigenvalue + 1.0).abs() < 1.0e-10);
    assert!(result.residual_norm < 1.0e-8);
}

#[test]
fn hermitian_lanczos_lowest_eigenpair_rejects_non_hermitian_projection() {
    let idx = DynIndex::new_dyn(2);
    let initial = make_vector_with_index(vec![1.0, 1.0], &idx);
    let non_hermitian = [0.0, 1.0, 0.0, 0.0];

    let err = hermitian_lanczos_lowest_eigenpair(
        |x: &IdxTensor| apply_matrix2_f64(x, &non_hermitian),
        &initial,
        &HermitianLanczosOptions {
            max_iter: 2,
            rtol: 0.0,
            ..HermitianLanczosOptions::default()
        },
    )
    .unwrap_err();

    assert!(err.to_string().contains("not Hermitian"));
}

#[test]
fn hermitian_krylov_expm_multiply_diagonal_real_time_matches_exact() {
    let idx = DynIndex::new_dyn(2);
    let initial = make_vector_c64(
        vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)],
        &idx,
    );

    let result = hermitian_krylov_expm_multiply(
        |x: &IdxTensor| scale_vector_c64(x, &[1.0, 3.0]),
        Complex64::new(0.0, -0.25),
        &initial,
        &HermitianKrylovExpmOptions {
            max_iter: 8,
            tol: 1.0e-12,
            ..HermitianKrylovExpmOptions::default()
        },
    )
    .unwrap();

    assert!(result.converged, "error={:.3e}", result.error_estimate);
    let actual = result.output.to_vec::<Complex64>().unwrap();
    let expected0 = Complex64::new(0.25_f64.cos(), -0.25_f64.sin());
    let expected1 = Complex64::new(2.0 * 0.75_f64.cos(), -2.0 * 0.75_f64.sin());
    assert!((actual[0] - expected0).norm() < 1.0e-10);
    assert!((actual[1] - expected1).norm() < 1.0e-10);
}

#[test]
fn hermitian_krylov_expm_multiply_first_step_breakdown_reports_finite_error() {
    let idx = DynIndex::new_dyn(2);
    let initial = make_vector_c64(
        vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)],
        &idx,
    );

    let result = hermitian_krylov_expm_multiply(
        |x: &IdxTensor| scale_vector_c64(x, &[2.0, 2.0]),
        Complex64::new(0.0, -0.25),
        &initial,
        &HermitianKrylovExpmOptions::default(),
    )
    .unwrap();

    assert!(result.converged);
    assert_eq!(result.iterations, 1);
    assert!(result.error_estimate.is_finite());
    assert!(result.error_estimate <= 1.0e-15);
    let actual = result.output.to_vec::<Complex64>().unwrap();
    let phase = Complex64::new(0.5_f64.cos(), -0.5_f64.sin());
    assert!((actual[0] - phase).norm() < 1.0e-10);
    assert!((actual[1] - Complex64::new(2.0, 0.0) * phase).norm() < 1.0e-10);
}

#[test]
fn hermitian_krylov_expm_multiply_zero_exponent_returns_input() {
    let idx = DynIndex::new_dyn(2);
    let initial = make_vector_c64(
        vec![Complex64::new(2.0, 1.0), Complex64::new(-3.0, 0.5)],
        &idx,
    );

    let result = hermitian_krylov_expm_multiply(
        |_x: &IdxTensor| panic!("zero exponent must not request a matvec"),
        Complex64::new(0.0, 0.0),
        &initial,
        &HermitianKrylovExpmOptions::default(),
    )
    .unwrap();

    assert!(result.converged);
    assert_eq!(result.matvecs, 0);
    assert_eq!(
        result.output.to_vec::<Complex64>().unwrap(),
        initial.to_vec::<Complex64>().unwrap()
    );
}

#[test]
fn hermitian_krylov_expm_multiply_zero_initial_returns_zero_without_matvecs() {
    let idx = DynIndex::new_dyn(2);
    let initial = make_vector_c64(vec![Complex64::new(0.0, 0.0); 2], &idx);

    let result = hermitian_krylov_expm_multiply(
        |_x: &IdxTensor| panic!("zero input must not request a matvec"),
        Complex64::new(0.0, -0.25),
        &initial,
        &HermitianKrylovExpmOptions::default(),
    )
    .unwrap();

    assert!(result.converged);
    assert_eq!(result.matvecs, 0);
    assert_eq!(
        result.output.to_vec::<Complex64>().unwrap(),
        initial.to_vec::<Complex64>().unwrap()
    );
}

#[test]
fn hermitian_krylov_expm_multiply_real_tensor_promotes_complex_evolution() {
    let idx = DynIndex::new_dyn(2);
    let initial = make_vector_with_index(vec![1.0, 0.0], &idx);

    let result = hermitian_krylov_expm_multiply(
        |x: &IdxTensor| apply_matrix2_f64(x, &[0.0, 1.0, 1.0, 0.0]),
        Complex64::new(0.0, -0.5),
        &initial,
        &HermitianKrylovExpmOptions::default(),
    )
    .unwrap();

    let actual = result.output.to_vec::<Complex64>().unwrap();
    assert!((actual[0] - Complex64::new(0.5_f64.cos(), 0.0)).norm() < 1.0e-10);
    assert!((actual[1] - Complex64::new(0.0, -0.5_f64.sin())).norm() < 1.0e-10);
}

#[test]
fn hermitian_krylov_expm_multiply_preserves_small_imaginary_phase_below_hermitian_tol() {
    let v = IdxTensor::from_dense(vec![DynIndex::new_dyn(1)], vec![1.0_f64]).unwrap();
    let exponent = Complex64::new(0.0, -2e-11);
    let options = HermitianKrylovExpmOptions::default();
    let result = hermitian_krylov_expm_multiply(
        |x| Ok(x.clone()), // A = I
        exponent,
        &v,
        &options,
    )
    .unwrap();
    let actual = Complex64::from(result.output.only().unwrap());
    let expected = exponent.exp();
    let error = (actual - expected).norm();
    assert!(result.converged);
    assert!(result.output.is_complex());
    assert!(
        error <= options.tol,
        "output={actual:?}, expected={expected:?}, error={error:e}, tol={:e}",
        options.tol
    );
    assert!(
        (actual.im - expected.im).abs() <= 1.0e-15,
        "output={actual:?}, expected={expected:?}"
    );

    // Raising hermitian_tol must not collapse valid small complex amplitudes.
    let loose_options = HermitianKrylovExpmOptions {
        hermitian_tol: 1.0e-2,
        ..HermitianKrylovExpmOptions::default()
    };
    let loose_result =
        hermitian_krylov_expm_multiply(|x| Ok(x.clone()), exponent, &v, &loose_options).unwrap();
    let loose_actual = Complex64::from(loose_result.output.only().unwrap());
    assert!(loose_result.output.is_complex());
    assert!((loose_actual - expected).norm() <= loose_options.tol);
}

#[test]
fn hermitian_krylov_expm_multiply_keeps_genuinely_real_output_real_across_scales() {
    let idx = DynIndex::new_dyn(2);
    let initial = make_vector_with_index(vec![1.0, 0.5], &idx);
    let symmetric = [1.0, 0.3, 0.3, 2.0];
    let options = HermitianKrylovExpmOptions::default();

    let result = hermitian_krylov_expm_multiply(
        |x: &IdxTensor| apply_matrix2_f64(x, &symmetric),
        Complex64::new(-0.5, 0.0),
        &initial,
        &options,
    )
    .unwrap();
    assert!(result.converged);
    assert!(
        !result.output.is_complex(),
        "real Hermitian imaginary-time evolution should remain real-typed"
    );

    // Very small and very large real exponential scales must remain real,
    // while small complex phases relative to the scaled magnitude are preserved.
    let unit = IdxTensor::from_dense(vec![DynIndex::new_dyn(1)], vec![1.0_f64]).unwrap();
    for real_exponent in [-80.0_f64, 80.0_f64] {
        let real_result = hermitian_krylov_expm_multiply(
            |x| Ok(x.clone()),
            Complex64::new(real_exponent, 0.0),
            &unit,
            &options,
        )
        .unwrap();
        assert!(real_result.converged);
        assert!(
            !real_result.output.is_complex(),
            "real evolution at exponent={real_exponent} should remain real-typed"
        );
        let actual_real = real_result.output.only().unwrap().real();
        let expected_real = real_exponent.exp();
        assert!(
            (actual_real - expected_real).abs() <= 1.0e-12 * expected_real.abs(),
            "exponent={real_exponent}: actual={actual_real:e}, expected={expected_real:e}"
        );

        let complex_exponent = Complex64::new(real_exponent, -2.0e-11);
        let complex_result =
            hermitian_krylov_expm_multiply(|x| Ok(x.clone()), complex_exponent, &unit, &options)
                .unwrap();
        assert!(complex_result.converged);
        assert!(
            complex_result.output.is_complex(),
            "complex phase at exponent={complex_exponent:?} must be preserved"
        );
        let actual = Complex64::from(complex_result.output.only().unwrap());
        let expected = complex_exponent.exp();
        assert!(
            (actual - expected).norm() <= options.tol * expected.norm(),
            "exponent={complex_exponent:?}: actual={actual:?}, expected={expected:?}"
        );
    }
}

#[test]
fn hermitian_krylov_expm_multiply_respects_hermitian_tol_for_non_hermitian_operators() {
    let idx = DynIndex::new_dyn(2);
    let initial = make_vector_with_index(vec![1.0, 0.5], &idx);
    let strongly_non_hermitian = [0.0, 1.0 + 1.0e-8, 1.0, 0.0];

    let err = hermitian_krylov_expm_multiply(
        |x: &IdxTensor| apply_matrix2_f64(x, &strongly_non_hermitian),
        Complex64::new(0.0, -0.25),
        &initial,
        &HermitianKrylovExpmOptions::default(),
    )
    .unwrap_err();
    assert!(err.to_string().contains("not Hermitian"), "{err}");

    // Asymmetry of 1e-11 is accepted by the default hermitian_tol = 1e-10
    // (confirming the Hermitian check threshold was not lowered) and rejected
    // when the caller tightens hermitian_tol to 1e-12.
    let slightly_non_hermitian = [0.0, 1.0 + 1.0e-11, 1.0, 0.0];
    let accepted = hermitian_krylov_expm_multiply(
        |x: &IdxTensor| apply_matrix2_f64(x, &slightly_non_hermitian),
        Complex64::new(0.0, -0.25),
        &initial,
        &HermitianKrylovExpmOptions::default(),
    )
    .unwrap();
    assert!(accepted.converged);

    let strict_err = hermitian_krylov_expm_multiply(
        |x: &IdxTensor| apply_matrix2_f64(x, &slightly_non_hermitian),
        Complex64::new(0.0, -0.25),
        &initial,
        &HermitianKrylovExpmOptions {
            hermitian_tol: 1.0e-12,
            ..HermitianKrylovExpmOptions::default()
        },
    )
    .unwrap_err();
    assert!(
        strict_err.to_string().contains("not Hermitian"),
        "{strict_err}"
    );
}

#[test]
fn hermitian_lanczos_preserves_small_imaginary_eigenvector_component_below_hermitian_tol() {
    let idx = DynIndex::new_dyn(2);
    let initial = make_vector_c64(
        vec![Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
        &idx,
    );
    let eps = 2.0e-11;
    let apply = |x: &IdxTensor| -> Result<IdxTensor> {
        let data = x.to_vec::<Complex64>()?;
        let y0 = Complex64::new(0.0, -eps) * data[1];
        let y1 = Complex64::new(0.0, eps) * data[0] + data[1];
        IdxTensor::from_dense(vec![idx.clone()], vec![y0, y1]).map_err(anyhow::Error::from)
    };

    let options = HermitianLanczosOptions {
        max_iter: 4,
        rtol: 1.0e-12,
        atol: 1.0e-12,
        ..HermitianLanczosOptions::default()
    };
    let result = hermitian_lanczos_lowest_eigenpair(apply, &initial, &options).unwrap();
    assert!(result.converged, "residual_norm={:e}", result.residual_norm);
    assert!(
        result.residual_norm <= 1.0e-12,
        "residual_norm={:e}",
        result.residual_norm
    );
    let v = result.eigenvector.to_vec::<Complex64>().unwrap();
    let ratio = v[1] / v[0];
    let expected_ratio = Complex64::new(0.0, -eps);
    assert!(
        (ratio - expected_ratio).norm() <= 1.0e-14,
        "ratio={ratio:?}, expected={expected_ratio:?}"
    );
}

#[test]
fn krylov_coefficient_conversion_collapses_rounding_noise_and_preserves_signal() {
    let idx = DynIndex::new_dyn(2);
    let basis = [
        make_vector_with_index(vec![1.0, 0.0], &idx),
        make_vector_with_index(vec![0.0, 1.0], &idx),
    ];

    // Rounding-level imaginary parts (including on a zero-valued component)
    // collapse to real scalars across small and large vector scales.
    for scale in [1.0e-200_f64, 1.0, 1.0e200] {
        let noisy = [
            Complex64::new(scale, 4.0 * f64::EPSILON * scale),
            Complex64::new(0.0, -4.0 * f64::EPSILON * scale),
        ];
        let combined = combine_basis_with_complex_coefficients(
            &basis,
            &noisy,
            "hermitian_krylov_expm_multiply",
        )
        .unwrap();
        assert!(
            !combined.is_complex(),
            "rounding noise at scale={scale:e} should collapse to real"
        );
    }

    // A genuine small imaginary amplitude relative to the vector scale is preserved.
    let signal = [Complex64::new(1.0, 0.0), Complex64::new(0.0, -2.0e-11)];
    let combined = combine_basis_with_coefficients(&basis, &signal).unwrap();
    assert!(combined.is_complex());
    let values = combined.to_vec::<Complex64>().unwrap();
    assert_eq!(values[0], Complex64::new(1.0, 0.0));
    assert_eq!(values[1], Complex64::new(0.0, -2.0e-11));
}

#[test]
fn hermitian_krylov_expm_multiply_errors_when_unconverged() {
    let idx = DynIndex::new_dyn(3);
    let initial = make_vector_c64(
        vec![
            Complex64::new(1.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(1.0, 0.0),
        ],
        &idx,
    );

    let err = hermitian_krylov_expm_multiply(
        |x: &IdxTensor| scale_vector_c64(x, &[1.0, 2.0, 3.0]),
        Complex64::new(0.0, -1.0),
        &initial,
        &HermitianKrylovExpmOptions {
            max_iter: 1,
            max_time_splits: 1,
            tol: 1.0e-14,
            ..HermitianKrylovExpmOptions::default()
        },
    )
    .unwrap_err();

    assert!(err.to_string().contains("did not converge"));
}

#[test]
fn hermitian_krylov_expm_multiply_retries_with_time_splits() {
    // A three-dimensional Krylov space cannot resolve the largest angle of this
    // four-level generator in one split; halving the step brings the residual
    // estimate under the tolerance on the second attempt.
    let idx = DynIndex::new_dyn(4);
    let initial_data = vec![
        Complex64::new(1.0, 0.0),
        Complex64::new(0.5, 0.0),
        Complex64::new(0.25, 0.0),
        Complex64::new(0.1, 0.0),
    ];
    let initial = make_vector_c64(initial_data.clone(), &idx);
    let diagonal = [1.0, 2.0, 3.0, 4.0];
    let exponent = Complex64::new(0.0, -0.1);

    let result = hermitian_krylov_expm_multiply(
        |x: &IdxTensor| scale_vector_c64(x, &diagonal),
        exponent,
        &initial,
        &HermitianKrylovExpmOptions {
            max_iter: 3,
            max_time_splits: 8,
            tol: 2.0e-5,
            verbose: true,
            ..HermitianKrylovExpmOptions::default()
        },
    )
    .unwrap();

    assert!(result.converged, "error={:.3e}", result.error_estimate);
    assert_eq!(result.time_splits, 2);
    assert!(
        result.error_estimate <= 2.0e-5 * initial.norm().unwrap().max(1.0),
        "error={:e}",
        result.error_estimate
    );
    let actual = result.output.to_vec::<Complex64>().unwrap();
    for (i, (value, scale)) in actual.iter().zip(diagonal.iter()).enumerate() {
        let angle = -scale * 0.1;
        let expected = initial_data[i] * Complex64::new(angle.cos(), angle.sin());
        assert!(
            (value - expected).norm() < 1.0e-4,
            "{i}: {value} vs {expected}"
        );
    }
}

#[test]
fn hermitian_krylov_expm_multiply_rejects_zero_max_iter_and_time_splits() {
    let idx = DynIndex::new_dyn(1);
    let initial = make_vector_c64(vec![Complex64::new(1.0, 0.0)], &idx);
    let options = HermitianKrylovExpmOptions {
        max_iter: 0,
        ..HermitianKrylovExpmOptions::default()
    };

    let err = hermitian_krylov_expm_multiply(
        |x: &IdxTensor| Ok(x.clone()),
        Complex64::new(0.0, -0.5),
        &initial,
        &options,
    )
    .unwrap_err();
    assert!(
        err.to_string()
            .contains("max_iter must be greater than zero"),
        "{err}"
    );

    let err = hermitian_krylov_expm_multiply(
        |x: &IdxTensor| Ok(x.clone()),
        Complex64::new(0.0, -0.5),
        &initial,
        &HermitianKrylovExpmOptions {
            max_time_splits: 0,
            ..HermitianKrylovExpmOptions::default()
        },
    )
    .unwrap_err();
    assert!(
        err.to_string()
            .contains("max_time_splits must be greater than zero"),
        "{err}"
    );
}

/// A diagonal 3x3 operator with the lowest eigenvalue `-1` at index 1.
fn diagonal3_lanczos_operator(x: &PlainVector) -> Result<PlainVector> {
    Ok(PlainVector {
        data: vec![2.0 * x.data[0], -x.data[1], 4.0 * x.data[2]],
    })
}

#[test]
fn hermitian_lanczos_reports_the_last_ritz_pair_when_max_iter_is_exhausted() {
    let initial = PlainVector {
        data: vec![1.0, 1.0, 1.0],
    };

    let result = hermitian_lanczos_lowest_eigenpair(
        diagonal3_lanczos_operator,
        &initial,
        &HermitianLanczosOptions {
            max_iter: 2,
            rtol: 0.0,
            ..HermitianLanczosOptions::default()
        },
    )
    .unwrap();

    // `rtol = 0` never accepts the residual estimate, so the solve ends on the
    // exhausted subspace and reports what it found instead of looping or
    // panicking.
    assert!(!result.converged);
    assert_eq!(result.iterations, 2);
    // Two Lanczos steps from `(1, 1, 1)` build the tridiagonal
    // `[[5/3, beta], [beta, 67/171]]` whose lowest Ritz value is this closed
    // form; the unused fourth eigenvalue of `A` stays out of the subspace.
    let expected = (27.0 - 1546.0_f64.sqrt()) / 19.0;
    assert!(
        (result.eigenvalue - expected).abs() < 1.0e-12,
        "{} vs {expected}",
        result.eigenvalue
    );
    // The reported residual is the true residual `||A v - lambda v||`.
    let norm = result.eigenvector.norm().unwrap();
    assert!((norm - 1.0).abs() < 1.0e-12, "norm={norm}");
    let image = diagonal3_lanczos_operator(&result.eigenvector).unwrap();
    let rayleigh = result.eigenvector.inner_product(&image).unwrap().real() / (norm * norm);
    assert!(
        (rayleigh - result.eigenvalue).abs() < 1.0e-12,
        "{rayleigh} vs {}",
        result.eigenvalue
    );
    let expected_residual = image
        .axpby(
            AnyScalar::new_real(1.0),
            &result
                .eigenvector
                .scale(AnyScalar::new_real(result.eigenvalue))
                .unwrap(),
            AnyScalar::new_real(-1.0),
        )
        .unwrap()
        .norm()
        .unwrap();
    assert!(
        (result.residual_norm - expected_residual).abs() < 1.0e-12,
        "{} vs {expected_residual}",
        result.residual_norm
    );
}

#[test]
fn hermitian_lanczos_propagates_an_operator_failure_from_the_true_residual_check() {
    use std::cell::Cell;

    let initial = PlainVector {
        data: vec![1.0, 1.0, 1.0],
    };

    // The first three applications build the basis; the fourth is the
    // true-residual check inside `finalize_hermitian_lanczos_result`.
    let calls = Cell::new(0usize);
    let err = hermitian_lanczos_lowest_eigenpair(
        |x: &PlainVector| -> Result<PlainVector> {
            let call = calls.get();
            calls.set(call + 1);
            if call == 3 {
                return Err(anyhow::anyhow!("lanczos operator failure sentinel"));
            }
            diagonal3_lanczos_operator(x)
        },
        &initial,
        &HermitianLanczosOptions {
            max_iter: 3,
            rtol: 1.0e-12,
            ..HermitianLanczosOptions::default()
        },
    )
    .unwrap_err();

    assert_eq!(calls.get(), 4);
    assert!(matches!(err, KrylovError::Operation { .. }), "{err:?}");
    assert!(
        err.to_string()
            .contains("lanczos operator failure sentinel"),
        "{err}"
    );
}

#[test]
fn hermitian_lanczos_verbose_keeps_the_same_eigenpair() {
    let initial = PlainVector {
        data: vec![1.0, 1.0, 1.0],
    };
    let options = |verbose: bool| HermitianLanczosOptions {
        max_iter: 3,
        rtol: 1.0e-12,
        verbose,
        ..HermitianLanczosOptions::default()
    };

    let quiet =
        hermitian_lanczos_lowest_eigenpair(diagonal3_lanczos_operator, &initial, &options(false))
            .unwrap();
    let verbose =
        hermitian_lanczos_lowest_eigenpair(diagonal3_lanczos_operator, &initial, &options(true))
            .unwrap();

    assert!(quiet.converged && verbose.converged);
    assert_eq!(quiet.iterations, verbose.iterations);
    assert_eq!(quiet.eigenvalue, verbose.eigenvalue);
    assert_eq!(quiet.residual_norm, verbose.residual_norm);
    assert_eq!(quiet.eigenvector.data, verbose.eigenvector.data);
    assert!((quiet.eigenvalue + 1.0).abs() < 1.0e-10);
}

#[test]
fn hermitian_lanczos_rejects_zero_max_iter() {
    let initial = PlainVector {
        data: vec![1.0, 0.0],
    };

    let err = hermitian_lanczos_lowest_eigenpair(
        |x: &PlainVector| Ok(x.clone()),
        &initial,
        &HermitianLanczosOptions {
            max_iter: 0,
            ..HermitianLanczosOptions::default()
        },
    )
    .unwrap_err();

    assert!(
        err.to_string()
            .contains("max_iter must be greater than zero"),
        "{err}"
    );
}

#[test]
fn gmres_accepts_vector_space_without_tensorlike() {
    let b = PlainVector {
        data: vec![1.0, -2.0],
    };
    let x0 = PlainVector {
        data: vec![0.0, 0.0],
    };
    let result = gmres(
        |x: &PlainVector| Ok(x.clone()),
        &b,
        &x0,
        &GmresOptions::default(),
    )
    .expect("GMRES should accept TensorVectorSpace-only values");

    assert!(result.converged);
    assert!(result.solution.sub(&b).unwrap().maxabs().unwrap() < 1e-12);
}

#[test]
fn gmres_absolute_tolerance_and_total_iteration_limit_paths() {
    let idx = DynIndex::new_dyn(2);
    let b = make_vector_with_index(vec![4.0, 9.0], &idx);
    let x0 = make_vector_with_index(vec![0.0, 0.0], &idx);
    let apply_a = |x: &IdxTensor| -> Result<IdxTensor> { scale_vector_f64(x, &[2.0, 3.0]) };
    let options = GmresOptions {
        max_iter: 4,
        rtol: 1e-12,
        max_restarts: 2,
        verbose: false,
        check_true_residual: true,
    };

    let result = gmres_with_absolute_tolerance(apply_a, &b, &x0, &options, 1e-10).unwrap();
    assert!(result.converged);
    let expected = make_vector_with_index(vec![2.0, 3.0], &idx);
    assert!(result.solution.sub(&expected).unwrap().maxabs().unwrap() < 1e-10);

    let limited = gmres_with_total_iteration_limit(
        |x: &IdxTensor| scale_vector_f64(x, &[2.0, 3.0]),
        &b,
        &x0,
        &options,
        0,
    )
    .unwrap();
    assert!(!limited.converged);
    assert_eq!(limited.iterations, 0);
}

#[test]
fn gmres_affine_matches_shifted_system_and_scalar_shortcuts() {
    let idx = DynIndex::new_dyn(2);
    let b = make_vector_with_index(vec![10.0, 28.0], &idx);
    let x0 = make_vector_with_index(vec![0.0, 0.0], &idx);
    let options = GmresOptions {
        max_iter: 4,
        rtol: 1e-12,
        max_restarts: 2,
        verbose: true,
        check_true_residual: true,
    };

    let result = gmres_affine_with_absolute_tolerance(
        |x: &IdxTensor| scale_vector_f64(x, &[2.0, 5.0]),
        &b,
        &x0,
        AnyScalar::new_real(1.0),
        AnyScalar::new_real(2.0),
        &options,
        1e-10,
    )
    .unwrap();
    assert!(result.converged);
    let expected = make_vector_with_index(vec![2.0, 28.0 / 11.0], &idx);
    assert!(result.solution.sub(&expected).unwrap().maxabs().unwrap() < 1e-10);

    let scaled = gmres_affine(
        |x: &IdxTensor| scale_vector_f64(x, &[100.0, 100.0]),
        &b,
        &x0,
        AnyScalar::new_real(2.0),
        AnyScalar::new_real(0.0),
        &options,
    )
    .unwrap();
    assert!(scaled.converged);
    assert_eq!(scaled.iterations, 0);
    assert!(
        scaled
            .solution
            .sub(&make_vector_with_index(vec![5.0, 14.0], &idx))
            .unwrap()
            .maxabs()
            .unwrap()
            < 1e-12
    );

    let err = gmres_affine(
        |x: &IdxTensor| Ok(x.clone()),
        &b,
        &x0,
        AnyScalar::new_real(0.0),
        AnyScalar::new_real(0.0),
        &options,
    )
    .unwrap_err();
    assert!(err.to_string().contains("at least one affine coefficient"));
}

#[test]
fn gmres_affine_closed_form_measures_its_residual() {
    // a1 = 0 solves a0 x = b in closed form. The residual of the returned
    // solution decides convergence: exact for 2^-1000 / (2^73 + 2^73 i),
    // while 2^-1074 / (0.3 + 0.2 i) rounds to zero and leaves the whole rhs.
    let pow2 = |k: i32| 2.0_f64.powi(k / 2) * 2.0_f64.powi(k - k / 2);
    let idx = DynIndex::new_dyn(1);
    let options = GmresOptions {
        max_iter: 1,
        rtol: 1e-10,
        max_restarts: 1,
        verbose: false,
        check_true_residual: false,
    };
    for (rhs, a0, exact) in [
        (pow2(-1000), Complex64::new(pow2(73), pow2(73)), true),
        (f64::from_bits(1), Complex64::new(0.3, 0.2), false),
    ] {
        let b = make_vector_c64(vec![Complex64::new(rhs, 0.0)], &idx);
        let x0 = make_vector_c64(vec![Complex64::new(0.0, 0.0)], &idx);
        let result = gmres_affine(
            |x: &IdxTensor| Ok(x.clone()),
            &b,
            &x0,
            AnyScalar::new_complex(a0.re, a0.im),
            AnyScalar::new_real(0.0),
            &options,
        )
        .unwrap();
        assert_eq!(result.iterations, 0);
        let solution = result.solution.to_vec::<Complex64>().unwrap()[0];
        if exact {
            let expected = Complex64::new(f64::from_bits(1), -f64::from_bits(1));
            assert_eq!(solution, expected);
            assert!(result.converged);
            assert_eq!(result.residual_norm, 0.0);
        } else {
            assert_eq!(solution, Complex64::new(0.0, 0.0));
            assert!(!result.converged);
            assert_eq!(result.residual_norm, 1.0);
        }
    }
}

#[test]
fn gmres_affine_closed_form_rejects_factors_outside_the_single_precision_range() {
    // 2^100 / (2^200 + 2^200 i) = 2^-101 - 2^-101 i is a normal c32 value, but
    // a0 itself is outside the f32 range, so the coefficient check rejects it
    // before the factors are formed. The factor check alone is covered by
    // `gmres_affine_closed_form_rejects_a_subnormal_single_precision_factor`.
    let pow2 = |k: i32| 2.0_f64.powi(k / 2) * 2.0_f64.powi(k - k / 2);
    let idx = DynIndex::new_dyn(1);
    let b = IdxTensor::from_dense(vec![idx.clone()], vec![2.0_f32.powi(100)]).unwrap();
    let x0 = IdxTensor::from_dense(vec![idx], vec![0.0_f32]).unwrap();
    let options = GmresOptions::default();
    let solve = |a0: AnyScalar| {
        gmres_affine(
            |x: &IdxTensor| Ok(x.clone()),
            &b,
            &x0,
            a0,
            AnyScalar::new_real(0.0),
            &options,
        )
    };
    let error = solve(AnyScalar::new_complex(pow2(200), pow2(200))).unwrap_err();
    assert!(
        matches!(
            error,
            KrylovError::InvalidOptions {
                solver: "gmres",
                ..
            }
        ),
        "{error:?}"
    );
    assert!(
        error.to_string().contains("outside the f32 range"),
        "{error}"
    );

    let result = solve(AnyScalar::new_real(4.0)).unwrap();
    assert!(result.converged);
    assert_eq!(
        result.solution.to_vec::<f32>().unwrap(),
        vec![2.0_f32.powi(98)]
    );

    // The factors of 1 / (2^128 + 2^128 i) are in the f32 range, but a0 itself
    // is not, and the residual and the iteration convert it to f32. The same
    // holds for a1 on the iterative path.
    let error = solve(AnyScalar::new_complex(pow2(128), pow2(128))).unwrap_err();
    assert!(
        matches!(
            error,
            KrylovError::InvalidOptions {
                solver: "gmres",
                ..
            }
        ),
        "{error:?}"
    );
    assert!(error.to_string().contains("a0 = "), "{error}");
    let error = gmres_affine(
        |x: &IdxTensor| Ok(x.clone()),
        &b,
        &x0,
        AnyScalar::new_real(1.0),
        AnyScalar::new_real(1e300),
        &options,
    )
    .unwrap_err();
    assert!(
        matches!(
            error,
            KrylovError::InvalidOptions {
                solver: "gmres",
                ..
            }
        ),
        "{error:?}"
    );
    assert!(error.to_string().contains("a1 = "), "{error}");
}

#[test]
fn gmres_affine_closed_form_rejects_a_subnormal_single_precision_factor() {
    // a0 = f32::MAX is a normal f32, so the coefficient check accepts it, and
    // 2^100 / a0 (about 2^-28) is a normal f32. The single factor
    // 1 / a0 (about 2.9e-39) is an f32 subnormal, though, so only the factor
    // check rejects it.
    let a0 = AnyScalar::new_real(f64::from(f32::MAX));
    assert!(a0.is_in_single_precision_range());
    let factors = a0.reciprocal_factors().unwrap();
    assert_eq!(factors.len(), 1);
    assert!(!factors[0].is_in_single_precision_range());

    let idx = DynIndex::new_dyn(1);
    let b = IdxTensor::from_dense(vec![idx.clone()], vec![2.0_f32.powi(100)]).unwrap();
    let x0 = IdxTensor::from_dense(vec![idx], vec![0.0_f32]).unwrap();
    let error = gmres_affine(
        |x: &IdxTensor| Ok(x.clone()),
        &b,
        &x0,
        a0,
        AnyScalar::new_real(0.0),
        &GmresOptions::default(),
    )
    .unwrap_err();
    assert!(
        matches!(
            error,
            KrylovError::InvalidOptions {
                solver: "gmres",
                ..
            }
        ),
        "{error:?}"
    );
    assert!(error.to_string().contains("needs the factor"), "{error}");
}

#[test]
fn gmres_affine_solves_a_tracked_zero_a1_in_closed_form() {
    // Iterating would stop on the absolute near-singular threshold for
    // b = 1e-20, a0 = 1e-20, and form 1 / |r| = inf for b = 2^-1074.
    let idx = DynIndex::new_dyn(1);
    let x0 = make_vector_with_index(vec![0.0], &idx);
    let options = GmresOptions::default();
    for (rhs, a0, expected) in [
        (1e-20, 1e-20, 1.0),
        (f64::from_bits(1), 1.0, f64::from_bits(1)),
    ] {
        let b = make_vector_with_index(vec![rhs], &idx);
        let a1 = AnyScalar::new_real(0.0).enable_grad().unwrap();
        let result = gmres_affine(
            |x: &IdxTensor| Ok(x.clone()),
            &b,
            &x0,
            AnyScalar::new_real(a0),
            a1,
            &options,
        )
        .unwrap();
        assert_eq!(result.iterations, 0);
        assert!(result.converged, "{rhs:e}");
        assert_eq!(result.residual_norm, 0.0);
        assert_eq!(result.solution.to_vec::<f64>().unwrap(), vec![expected]);
    }
}

#[test]
fn gmres_with_truncation_reports_a_vanished_search_direction() {
    let idx = DynIndex::new_dyn(1);
    let b = make_vector_with_index(vec![2.0], &idx);
    let x0 = make_vector_with_index(vec![0.0], &idx);
    let options = GmresOptions {
        max_iter: 2,
        rtol: 1.0e-12,
        max_restarts: 1,
        verbose: false,
        check_true_residual: false,
    };

    // An absolute truncation threshold keeps the residual (norm 2) but
    // annihilates the normalised search direction (norm 1).
    let truncate = |v: &mut IdxTensor| -> Result<()> {
        if v.norm().unwrap() < 1.5 {
            *v = v.scale(AnyScalar::new_real(0.0)).unwrap();
        }
        Ok(())
    };

    let outcome = gmres_with_truncation(|x: &IdxTensor| Ok(x.clone()), &b, &x0, &options, truncate);

    // The solver refuses instead of iterating on a vanished direction: the
    // Arnoldi column is zero, so the upper-triangular solve is singular.
    let err = outcome.unwrap_err();
    assert!(
        err.to_string()
            .contains("Near-singular upper triangular matrix in GMRES"),
        "{err}"
    );
}

#[test]
fn gmres_converges_on_an_exact_initial_guess_with_zero_tolerance() {
    // With `rtol = 0` a zero residual still has to stop the solve: `r / |r|`
    // is undefined for `|r| = 0`.
    let idx = DynIndex::new_dyn(1);
    let b = make_vector_with_index(vec![1.0], &idx);
    let identity = |x: &IdxTensor| Ok(x.clone());
    let truncate = |_x: &mut IdxTensor| -> Result<()> { Ok(()) };
    let options = GmresOptions {
        rtol: 0.0,
        ..Default::default()
    };
    let check =
        |name: &str, solution: &IdxTensor, iterations: usize, residual: f64, converged: bool| {
            assert!(converged, "{name}");
            assert_eq!(iterations, 0, "{name}");
            assert_eq!(residual, 0.0, "{name}");
            assert_eq!(solution.to_vec::<f64>().unwrap(), vec![1.0], "{name}");
        };
    let r = gmres(identity, &b, &b, &options).unwrap();
    check(
        "gmres",
        &r.solution,
        r.iterations,
        r.residual_norm,
        r.converged,
    );
    let r = gmres_affine(
        identity,
        &b,
        &b,
        AnyScalar::new_real(0.0),
        AnyScalar::new_real(1.0),
        &options,
    )
    .unwrap();
    check(
        "gmres_affine",
        &r.solution,
        r.iterations,
        r.residual_norm,
        r.converged,
    );
    let r = gmres_with_truncation(identity, &b, &b, &options, truncate).unwrap();
    check(
        "gmres_with_truncation",
        &r.solution,
        r.iterations,
        r.residual_norm,
        r.converged,
    );
}

#[test]
fn gmres_affine_tracked_zero_a1_keeps_extreme_closed_forms_and_gradients_finite() {
    // `x(a1) = (a0 + a1 c)^-1 b` for `A = c I`, so `dx/da1 = -c b / a0^2` at
    // `a1 = 0`. `A(b / a0)` overflows in the first case, and in the second
    // the product of the reciprocal factors of `a0 = 2^-1074` does.
    let tiny = f64::from_bits(1);
    let idx = DynIndex::new_dyn(1);
    let x0 = make_vector_with_index(vec![0.0], &idx);
    for (rhs, a0, c, solution, gradient) in [
        (
            2.0_f64.powi(1000),
            2.0_f64.powi(600),
            2.0_f64.powi(1000),
            2.0_f64.powi(400),
            -2.0_f64.powi(800),
        ),
        (tiny, tiny, tiny, 1.0, -1.0),
    ] {
        let b = make_vector_with_index(vec![rhs], &idx);
        let a1 = AnyScalar::new_real(0.0).enable_grad().unwrap();
        let result = gmres_affine(
            move |x: &IdxTensor| Ok(x.scale(AnyScalar::new_real(c))?),
            &b,
            &x0,
            AnyScalar::new_real(a0),
            a1.clone(),
            &GmresOptions::default(),
        )
        .unwrap();
        assert!(result.converged, "{rhs:e}");
        assert_eq!(result.solution.to_vec::<f64>().unwrap(), vec![solution]);
        result.solution.sum().unwrap().backward().unwrap();
        let grad = a1.grad().unwrap().expect("a1 has a gradient");
        assert_eq!(grad.real(), gradient, "{rhs:e}");
    }
}

#[test]
fn gmres_affine_tracked_zero_a1_with_a_zero_correction_keeps_a1_in_the_graph() {
    // `A = 0` gives a zero `A(b / a0)`; `b = 2^-1074`, `a0 = 4` gives a
    // closed form that rounds to zero and is reported as not converged.
    let idx = DynIndex::new_dyn(1);
    let x0 = make_vector_with_index(vec![0.0], &idx);
    for (rhs, a0, c, solution, converged) in [
        (1.0, 2.0, 0.0, 0.5, true),
        (f64::from_bits(1), 4.0, 1.0, 0.0, false),
    ] {
        let b = make_vector_with_index(vec![rhs], &idx);
        let a1 = AnyScalar::new_real(0.0).enable_grad().unwrap();
        let result = gmres_affine(
            move |x: &IdxTensor| Ok(x.scale(AnyScalar::new_real(c))?),
            &b,
            &x0,
            AnyScalar::new_real(a0),
            a1.clone(),
            &GmresOptions::default(),
        )
        .unwrap();
        assert_eq!(result.converged, converged, "{rhs:e}");
        assert_eq!(result.solution.to_vec::<f64>().unwrap(), vec![solution]);
        result.solution.sum().unwrap().backward().unwrap();
        let grad = a1.grad().unwrap().expect("a1 has a gradient");
        assert_eq!(grad.real(), 0.0, "{rhs:e}");
    }
}

#[test]
fn divide_by_norm_rejects_a_norm_that_is_not_positive_and_finite() {
    let idx = DynIndex::new_dyn(1);
    let v = make_vector_with_index(vec![1.0], &idx);
    for norm in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let err = vector_ops::divide_by_norm(&v, norm).unwrap_err();
        assert!(
            err.to_string().contains("positive finite norm"),
            "{norm}: {err}"
        );
    }
}

#[test]
fn gmres_affine_tracked_zero_a1_differentiates_an_overflowing_operator_image() {
    // b = 4, a0 = 2 gives x = 2, and A = f64::MAX * I makes A(x) = 2 f64::MAX
    // overflow although dx/da1 = -A(x) / a0 = -f64::MAX is representable.
    // Forming a1 * A(x) would give 0 * inf = NaN.
    let idx = DynIndex::new_dyn(1);
    let b = make_vector_with_index(vec![4.0], &idx);
    let x0 = make_vector_with_index(vec![0.0], &idx);
    let a1 = AnyScalar::new_real(0.0).enable_grad().unwrap();
    let result = gmres_affine(
        |x: &IdxTensor| Ok(x.scale(AnyScalar::new_real(f64::MAX))?),
        &b,
        &x0,
        AnyScalar::new_real(2.0),
        a1.clone(),
        &GmresOptions::default(),
    )
    .unwrap();
    assert!(result.converged);
    assert_eq!(result.residual_norm, 0.0);
    assert_eq!(result.solution.to_vec::<f64>().unwrap(), vec![2.0]);
    result.solution.sum().unwrap().backward().unwrap();
    let grad = a1.grad().unwrap().unwrap();
    assert_eq!(grad.real(), -f64::MAX);
    assert_eq!(grad.imag(), 0.0);

    // With a0 = 1/2, dx/da1 = -A(x) / a0 = -4 f64::MAX is not representable:
    // the solve rejects it as out of range instead of returning a NaN or
    // infinite gradient.
    let b = make_vector_with_index(vec![1.0], &idx);
    let a1 = AnyScalar::new_real(0.0).enable_grad().unwrap();
    let error = gmres_affine(
        |x: &IdxTensor| Ok(x.scale(AnyScalar::new_real(f64::MAX))?),
        &b,
        &x0,
        AnyScalar::new_real(0.5),
        a1,
        &GmresOptions::default(),
    )
    .unwrap_err();
    assert!(
        matches!(
            error,
            KrylovError::OutOfRange {
                solver: "gmres",
                quantity: "a1 derivative A(x) / a0",
            }
        ),
        "{error:?}"
    );

    // A = 4 f64::MAX I: A(x 2^-s) is finite from s = 2, but the derivative
    // dx/da1 = -4 f64::MAX x / a0 = -8 f64::MAX is not representable.
    let b = make_vector_with_index(vec![4.0], &idx);
    let a1 = AnyScalar::new_real(0.0).enable_grad().unwrap();
    let error = gmres_affine(
        |x: &IdxTensor| {
            Ok(x.scale(AnyScalar::new_real(f64::MAX))?
                .scale(AnyScalar::new_real(4.0))?)
        },
        &b,
        &x0,
        AnyScalar::new_real(2.0),
        a1,
        &GmresOptions::default(),
    )
    .unwrap_err();
    assert!(
        matches!(
            error,
            KrylovError::OutOfRange {
                solver: "gmres",
                quantity: "a1 derivative A(x) / a0",
            }
        ),
        "{error:?}"
    );
}

#[test]
fn gmres_affine_tracked_zero_a1_backward_stays_finite_for_a_tiny_a0() {
    // b = a0 = s = 2^-1074 and A = s I give x = 1 and dx/da1 = -A(x) / a0 = -1.
    // Dividing the cotangent by a0 first would form 1 / s = inf in the
    // backward pass and return an infinite gradient.
    let s = f64::from_bits(1);
    let idx = DynIndex::new_dyn(1);
    let b = make_vector_with_index(vec![s], &idx);
    let x0 = make_vector_with_index(vec![0.0], &idx);
    let a1 = AnyScalar::new_real(0.0).enable_grad().unwrap();
    let result = gmres_affine(
        |x: &IdxTensor| Ok(x.scale(AnyScalar::new_real(s))?),
        &b,
        &x0,
        AnyScalar::new_real(s),
        a1.clone(),
        &GmresOptions::default(),
    )
    .unwrap();
    assert!(result.converged);
    assert_eq!(result.residual_norm, 0.0);
    assert_eq!(result.solution.to_vec::<f64>().unwrap(), vec![1.0]);
    result.solution.sum().unwrap().backward().unwrap();
    let grad = a1.grad().unwrap().unwrap();
    assert!(grad.real().is_finite(), "{grad:?}");
    assert_eq!(grad.real(), -1.0);
    assert_eq!(grad.imag(), 0.0);
}

#[test]
fn gmres_affine_tracked_zero_a1_keeps_a_tiny_derivative_component() {
    // b = (2^-1000, 2^-1074), a0 = 2^-1000 and A = diag(1, 2^-1000) give
    // x = (1, 2^-74), A(x) = (1, 2^-1074) and dx/da1 = -A(x) / a0 =
    // -(2^1000, 2^-74). Scaling A(x) toward the size of a0 before dividing
    // flushed the second component to zero.
    let tiny = 2.0_f64.powi(-1000);
    let idx = DynIndex::new_dyn(2);
    let b = make_vector_with_index(vec![tiny, f64::from_bits(1)], &idx);
    let x0 = make_vector_with_index(vec![0.0, 0.0], &idx);
    let expected_grad = [-(2.0_f64.powi(1000)), -(2.0_f64.powi(-74))];
    for (component, expected) in expected_grad.into_iter().enumerate() {
        let a1 = AnyScalar::new_real(0.0).enable_grad().unwrap();
        let result = gmres_affine(
            |x: &IdxTensor| scale_vector_f64(x, &[1.0, tiny]),
            &b,
            &x0,
            AnyScalar::new_real(tiny),
            a1.clone(),
            &GmresOptions::default(),
        )
        .unwrap();
        assert!(result.converged);
        assert_eq!(
            result.solution.to_vec::<f64>().unwrap(),
            vec![1.0, 2.0_f64.powi(-74)]
        );
        let mut weights = vec![0.0; 2];
        weights[component] = 1.0;
        let selector = make_vector_with_index(weights, &idx);
        selector
            .inner_product(&result.solution)
            .unwrap()
            .backward()
            .unwrap();
        let grad = a1.grad().unwrap().unwrap();
        assert_eq!(grad.real(), expected, "component {component}");
    }
}

#[test]
fn gmres_affine_tracked_zero_a1_applies_a_to_a_vector_below_unit_norm() {
    // b = 3, a0 = 2 gives x = 1.5. A floor-based exponent leaves |x| = 1.5,
    // and A = f64::MAX I overflows on it, although dx/da1 = -0.75 f64::MAX
    // is representable.
    let idx = DynIndex::new_dyn(1);
    let b = make_vector_with_index(vec![3.0], &idx);
    let x0 = make_vector_with_index(vec![0.0], &idx);
    let a1 = AnyScalar::new_real(0.0).enable_grad().unwrap();
    let result = gmres_affine(
        |x: &IdxTensor| Ok(x.scale(AnyScalar::new_real(f64::MAX))?),
        &b,
        &x0,
        AnyScalar::new_real(2.0),
        a1.clone(),
        &GmresOptions::default(),
    )
    .unwrap();
    assert!(result.converged);
    assert_eq!(result.solution.to_vec::<f64>().unwrap(), vec![1.5]);
    result.solution.sum().unwrap().backward().unwrap();
    let grad = a1.grad().unwrap().unwrap();
    assert_eq!(grad.real(), -0.75 * f64::MAX);
}

#[test]
fn gmres_affine_closed_form_with_zero_residual_converges_at_zero_rtol() {
    // b = x0 = 1, a0 = 1, a1 = 0: the closed form returns x = 1 with residual
    // 0, which is converged for every rtol, as on the iterative path.
    let idx = DynIndex::new_dyn(1);
    let b = make_vector_with_index(vec![1.0], &idx);
    let x0 = make_vector_with_index(vec![1.0], &idx);
    let result = gmres_affine(
        |x: &IdxTensor| Ok(x.clone()),
        &b,
        &x0,
        AnyScalar::new_real(1.0),
        AnyScalar::new_real(0.0),
        &GmresOptions {
            rtol: 0.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(result.solution.to_vec::<f64>().unwrap(), vec![1.0]);
    assert_eq!(result.residual_norm, 0.0);
    assert!(result.converged);
}

/// `d (selector . x) / d a1` for a tracked `a1 = 0` after `gmres_affine`.
fn tracked_zero_a1_component_gradient(
    apply_a: impl Fn(&IdxTensor) -> Result<IdxTensor>,
    b: &IdxTensor,
    x0: &IdxTensor,
    a0: f64,
    selector: &IdxTensor,
) -> (GmresResult<IdxTensor>, AnyScalar) {
    let a1 = AnyScalar::new_real(0.0).enable_grad().unwrap();
    let result = gmres_affine(
        apply_a,
        b,
        x0,
        AnyScalar::new_real(a0),
        a1.clone(),
        &GmresOptions::default(),
    )
    .unwrap();
    selector
        .inner_product(&result.solution)
        .unwrap()
        .real_part()
        .backward()
        .unwrap();
    let grad = a1.grad().unwrap().unwrap();
    (result, grad)
}

#[test]
fn gmres_affine_tracked_zero_a1_retry_scales_x_no_further_than_needed() {
    // GPT r4 reproduction: x = b / a0 = (2^500, 2^-600) and A = 2^600 I give
    // A(x) = (2^1100, 1), which overflows. The smallest down-scaling that
    // keeps A finite is 2^-77, under which x2 = 2^-677 stays normal; a
    // norm-based 2^-501 flushed x2 to zero. dx2/da1 = -2^-500.
    // Every value here is a normal f64.
    let idx = DynIndex::new_dyn(2);
    let b = make_vector_with_index(vec![2.0_f64.powi(1000), 2.0_f64.powi(-100)], &idx);
    let x0 = make_vector_with_index(vec![0.0, 0.0], &idx);
    let selector = make_vector_with_index(vec![0.0, 1.0], &idx);
    let (result, grad) = tracked_zero_a1_component_gradient(
        |x: &IdxTensor| Ok(x.scale(AnyScalar::new_real(2.0_f64.powi(600)))?),
        &b,
        &x0,
        2.0_f64.powi(500),
        &selector,
    );
    assert!(result.converged);
    assert_eq!(result.residual_norm, 0.0);
    assert_eq!(
        result.solution.to_vec::<f64>().unwrap(),
        vec![2.0_f64.powi(500), 2.0_f64.powi(-600)]
    );
    assert_eq!(grad.real(), -(2.0_f64.powi(-500)));
}

#[test]
fn gmres_affine_tracked_zero_a1_checks_complex_components_separately() {
    // GPT r4 reproduction: A = (0.75 + 0.75 i) f64::MAX I, b = 1, a0 = 1.
    // dx/da1 = -(0.75 + 0.75 i) f64::MAX has finite components, but its
    // modulus (about 1.06 f64::MAX) overflows, so a hypot-based check
    // rejected it.
    let idx = DynIndex::new_dyn(1);
    let b = make_vector_with_index(vec![1.0], &idx);
    let x0 = make_vector_with_index(vec![0.0], &idx);
    let selector = make_vector_with_index(vec![1.0], &idx);
    let c = 0.75 * f64::MAX;
    let (result, grad) = tracked_zero_a1_component_gradient(
        move |x: &IdxTensor| Ok(x.scale(AnyScalar::new_complex(c, c))?),
        &b,
        &x0,
        1.0,
        &selector,
    );
    assert!(result.converged);
    assert_eq!(result.residual_norm, 0.0);
    let solution = result.solution.to_vec::<Complex64>().unwrap();
    assert_eq!(solution.len(), 1);
    assert_eq!(solution[0].re, 1.0);
    assert_eq!(solution[0].im, 0.0);
    // d Re(x) / da1 = -Re(A(x) / a0).
    assert_eq!(grad.real(), -c);
}

#[test]
fn gmres_affine_tracked_zero_a1_retries_when_x_is_already_below_unit_norm() {
    // GPT r4 reproduction: b = (1.5, 1.5, 1.5, 1.5), a0 = 4 give
    // x = (0.375, ...), |x| = 0.75, and A with every entry f64::MAX gives
    // A(x) = 1.5 f64::MAX each. A norm-based exponent was 0, so the retry
    // repeated the overflowing call; halving x suffices.
    // dx_i/da1 = -0.375 f64::MAX.
    let idx = DynIndex::new_dyn(4);
    let b = make_vector_with_index(vec![1.5; 4], &idx);
    let x0 = make_vector_with_index(vec![0.0; 4], &idx);
    let ones = make_vector_with_index(vec![1.0; 4], &idx);
    let selector = make_vector_with_index(vec![1.0, 0.0, 0.0, 0.0], &idx);
    let (result, grad) = tracked_zero_a1_component_gradient(
        |x: &IdxTensor| Ok(ones.scale(x.sum()?)?.scale(AnyScalar::new_real(f64::MAX))?),
        &b,
        &x0,
        4.0,
        &selector,
    );
    assert!(result.converged);
    assert_eq!(result.solution.to_vec::<f64>().unwrap(), vec![0.375; 4]);
    assert_eq!(grad.real(), -0.375 * f64::MAX);
}

#[test]
fn gmres_affine_tracked_zero_a1_keeps_components_that_no_single_scaling_keeps() {
    // GPT r5 reproduction: x = b / a0 = (2^500, 2^-1000) and A = 2^600 I give
    // A(x) = (2^1100, 2^-400). Keeping A finite needs x 2^-s with s >= 77,
    // which takes x2 to 2^-1077 and rounds it to zero; no single power of two
    // keeps both components. dx2/da1 = -2^-900 is a normal f64, as are x,
    // b, a0 and the expected results; only the rounded-away intermediate is
    // below the normal range, and it is lost with or without flush-to-zero.
    let idx = DynIndex::new_dyn(2);
    let b = make_vector_with_index(vec![2.0_f64.powi(1000), 2.0_f64.powi(-500)], &idx);
    let x0 = make_vector_with_index(vec![0.0, 0.0], &idx);
    for (selector, expected) in [
        (vec![0.0, 1.0], -(2.0_f64.powi(-900))),
        (vec![1.0, 0.0], -(2.0_f64.powi(600))),
    ] {
        let selector = make_vector_with_index(selector, &idx);
        let (result, grad) = tracked_zero_a1_component_gradient(
            |x: &IdxTensor| Ok(x.scale(AnyScalar::new_real(2.0_f64.powi(600)))?),
            &b,
            &x0,
            2.0_f64.powi(500),
            &selector,
        );
        assert!(result.converged);
        assert_eq!(result.residual_norm, 0.0);
        assert_eq!(
            result.solution.to_vec::<f64>().unwrap(),
            vec![2.0_f64.powi(500), 2.0_f64.powi(-1000)]
        );
        assert_eq!(grad.real(), expected);
    }
}

#[test]
fn gmres_affine_tracked_zero_a1_retries_a_complex_image_that_overflowed() {
    // GPT r5 reproduction: complex b = 4, a0 = 2, A = f64::MAX I. A(x) = 2
    // f64::MAX overflows; halving the infinite complex entry forms
    // 0 * inf = NaN, and the finiteness check must report that as
    // non-finite (and retry) rather than as an error.
    let idx = DynIndex::new_dyn(1);
    let b = IdxTensor::from_dense(vec![idx.clone()], vec![Complex64::new(4.0, 0.0)]).unwrap();
    let x0 = IdxTensor::from_dense(vec![idx.clone()], vec![Complex64::new(0.0, 0.0)]).unwrap();
    let selector = IdxTensor::from_dense(vec![idx], vec![Complex64::new(1.0, 0.0)]).unwrap();
    let (result, grad) = tracked_zero_a1_component_gradient(
        |x: &IdxTensor| Ok(x.scale(AnyScalar::new_real(f64::MAX))?),
        &b,
        &x0,
        2.0,
        &selector,
    );
    assert!(result.converged);
    assert_eq!(
        result.solution.to_vec::<Complex64>().unwrap(),
        vec![Complex64::new(2.0, 0.0)]
    );
    assert_eq!(grad.real(), -f64::MAX);
}

#[test]
fn gmres_affine_tracked_zero_a1_retries_an_image_with_an_inf_minus_inf_nan() {
    // GPT r5 reproduction: A(x) = t - t / 2 with t = f64::MAX x is
    // (f64::MAX / 2) I, but for x = b / a0 = 2 it evaluates inf - inf = NaN.
    // The NaN is an overflow to retry, not a backend failure.
    // dx/da1 = -(f64::MAX / 2) * 2 / 2 = -f64::MAX / 2.
    let idx = DynIndex::new_dyn(1);
    let b = make_vector_with_index(vec![4.0], &idx);
    let x0 = make_vector_with_index(vec![0.0], &idx);
    let selector = make_vector_with_index(vec![1.0], &idx);
    let (result, grad) = tracked_zero_a1_component_gradient(
        |x: &IdxTensor| {
            let t = x.scale(AnyScalar::new_real(f64::MAX))?;
            Ok(t.axpby(AnyScalar::new_real(1.0), &t, AnyScalar::new_real(-0.5))?)
        },
        &b,
        &x0,
        2.0,
        &selector,
    );
    assert!(result.converged);
    assert_eq!(result.solution.to_vec::<f64>().unwrap(), vec![2.0]);
    assert_eq!(grad.real(), -f64::MAX / 2.0);
}

#[test]
fn gmres_affine_tracked_zero_a1_retry_reaches_the_largest_exponent() {
    // GPT r6 reproduction: A(x) = t - t with t = ((x 2^1000) 2^1000) 2^77 is
    // the zero operator, but for x = 2^1000 it forms inf - inf = NaN until
    // x 2^-s has s >= 2054. Doubling stops at 2048, so the search has to
    // probe the last exponents up to the 2100 limit as well. x 2^-2054 =
    // 2^-1054 is subnormal: the test relies on gradual underflow (the IEEE
    // default, which Rust keeps on every CI target), not on flush-to-zero.
    let idx = DynIndex::new_dyn(1);
    let b = make_vector_with_index(vec![2.0_f64.powi(1000)], &idx);
    let x0 = make_vector_with_index(vec![0.0], &idx);
    let selector = make_vector_with_index(vec![1.0], &idx);
    let (result, grad) = tracked_zero_a1_component_gradient(
        |x: &IdxTensor| {
            let t = x
                .scale(AnyScalar::new_real(2.0_f64.powi(1000)))?
                .scale(AnyScalar::new_real(2.0_f64.powi(1000)))?
                .scale(AnyScalar::new_real(2.0_f64.powi(77)))?;
            Ok(t.axpby(AnyScalar::new_real(1.0), &t, AnyScalar::new_real(-1.0))?)
        },
        &b,
        &x0,
        1.0,
        &selector,
    );
    assert!(result.converged);
    assert_eq!(
        result.solution.to_vec::<f64>().unwrap(),
        vec![2.0_f64.powi(1000)]
    );
    assert_eq!(grad.real(), 0.0);
}

/// `A(x) = t - t` with `t = ((x 2^1000) 2^1000) 2^k`: the zero operator, whose
/// evaluation overflows to `inf - inf = NaN` until `x` is scaled down far
/// enough for `t` to be finite.
fn zero_operator_overflowing_at(k: i32) -> impl Fn(&IdxTensor) -> Result<IdxTensor> {
    move |x: &IdxTensor| {
        let t = x
            .scale(AnyScalar::new_real(2.0_f64.powi(1000)))?
            .scale(AnyScalar::new_real(2.0_f64.powi(1000)))?
            .scale(AnyScalar::new_real(2.0_f64.powi(k)))?;
        Ok(t.axpby(AnyScalar::new_real(1.0), &t, AnyScalar::new_real(-1.0))?)
    }
}

#[test]
fn gmres_affine_tracked_zero_a1_retry_accepts_the_largest_in_range_exponent() {
    // x = b / a0 = 2^1000. The retry may scale x by 2^-s while its largest
    // component stays nonzero, s <= 1000 + 1074 = 2074. With k = 97,
    // t = 2^(2097 - s + 1000) is finite exactly from s = 2074, the last
    // exponent in range: x 2^-2074 = 2^-1074 is the smallest subnormal (the
    // test relies on gradual underflow, the IEEE default on every CI target),
    // and t = 2^1023. The solve must accept it.
    let idx = DynIndex::new_dyn(1);
    let b = make_vector_with_index(vec![2.0_f64.powi(1000)], &idx);
    let x0 = make_vector_with_index(vec![0.0], &idx);
    let selector = make_vector_with_index(vec![1.0], &idx);
    let (result, grad) = tracked_zero_a1_component_gradient(
        zero_operator_overflowing_at(97),
        &b,
        &x0,
        1.0,
        &selector,
    );
    assert!(result.converged);
    assert_eq!(
        result.solution.to_vec::<f64>().unwrap(),
        vec![2.0_f64.powi(1000)]
    );
    assert_eq!(grad.real(), 0.0);
}

#[test]
fn gmres_affine_tracked_zero_a1_retry_rejects_the_first_out_of_range_exponent() {
    // As above with k = 98: t is finite only from s = 2075, where
    // x 2^-2075 = 2^-1075 rounds to zero, so no scaling in range keeps both
    // x and A(x 2^-s) representable. The solve must return the typed
    // out-of-range error naming the operator image, not NaN, not a
    // NumericalBreakdown, and not a silently dropped component.
    let idx = DynIndex::new_dyn(1);
    let b = make_vector_with_index(vec![2.0_f64.powi(1000)], &idx);
    let x0 = make_vector_with_index(vec![0.0], &idx);
    let a1 = AnyScalar::new_real(0.0).enable_grad().unwrap();
    let error = gmres_affine(
        zero_operator_overflowing_at(98),
        &b,
        &x0,
        AnyScalar::new_real(1.0),
        a1,
        &GmresOptions::default(),
    )
    .unwrap_err();
    assert!(
        matches!(
            error,
            KrylovError::OutOfRange {
                solver: "gmres",
                quantity: "operator image A(x 2^-s) for every s that keeps x nonzero",
            }
        ),
        "{error:?}"
    );
}

#[test]
fn gmres_affine_tracked_zero_a1_retry_boundary_follows_the_mantissa_of_x() {
    // GPT r7 reproduction: x = 1.5 * 2^1000. x 2^-2074 = 1.5 * 2^-1074 rounds
    // (to even) to 2^-1073, and x 2^-2075 = 0.75 * 2^-1074 rounds up to the
    // smallest subnormal 2^-1074, so s = 2075 still keeps x nonzero; only
    // s = 2076 (0.375 * 2^-1074) rounds it to zero. Round-to-nearest-even is
    // the IEEE default on every CI target (no flush-to-zero in Rust).
    // In range: with k = 97, t = x 2^(2000 + k) 2^-s is finite only from
    // s = 2075, so the solve must reach that endpoint and succeed.
    let idx = DynIndex::new_dyn(1);
    let x_value = 1.5 * 2.0_f64.powi(1000);
    let b = make_vector_with_index(vec![x_value], &idx);
    let x0 = make_vector_with_index(vec![0.0], &idx);
    let selector = make_vector_with_index(vec![1.0], &idx);
    let (result, grad) = tracked_zero_a1_component_gradient(
        zero_operator_overflowing_at(97),
        &b,
        &x0,
        1.0,
        &selector,
    );
    assert!(result.converged);
    assert_eq!(result.solution.to_vec::<f64>().unwrap(), vec![x_value]);
    assert_eq!(grad.real(), 0.0);

    // Out of range: with k = 98 the image needs s = 2076, where x 2^-s is zero.
    let a1 = AnyScalar::new_real(0.0).enable_grad().unwrap();
    let error = gmres_affine(
        zero_operator_overflowing_at(98),
        &b,
        &x0,
        AnyScalar::new_real(1.0),
        a1,
        &GmresOptions::default(),
    )
    .unwrap_err();
    assert!(
        matches!(
            error,
            KrylovError::OutOfRange {
                solver: "gmres",
                quantity: "operator image A(x 2^-s) for every s that keeps x nonzero",
            }
        ),
        "{error:?}"
    );
}

#[test]
fn gmres_affine_tracked_zero_a1_retries_single_precision_within_its_own_range() {
    // GPT r8 reproduction: f32 b = 4, a0 = 2 give x = 2, and
    // A = f32::MAX I overflows f32 at x but not at x 2^-1. The informative
    // range of an f32 vector ends near 2^-149, not 2^-1074, so a limit taken
    // from the f64 boundary scaled x to zero and refused the solve.
    // dx/da1 = -f32::MAX * 2 / 2 = -f32::MAX. All values are normal f32.
    let idx = DynIndex::new_dyn(1);
    let b = IdxTensor::from_dense(vec![idx.clone()], vec![4.0_f32]).unwrap();
    let x0 = IdxTensor::from_dense(vec![idx.clone()], vec![0.0_f32]).unwrap();
    let selector = IdxTensor::from_dense(vec![idx], vec![1.0_f32]).unwrap();
    let (result, grad) = tracked_zero_a1_component_gradient(
        |x: &IdxTensor| Ok(x.scale(AnyScalar::new_real(f64::from(f32::MAX)))?),
        &b,
        &x0,
        2.0,
        &selector,
    );
    assert!(result.converged);
    assert_eq!(result.solution.to_vec::<f32>().unwrap(), vec![2.0_f32]);
    assert_eq!(grad.real(), -f64::from(f32::MAX));
}

#[test]
fn gmres_affine_normalizes_a_residual_whose_reciprocal_norm_overflows() {
    // (I + I) x = 2^-1073 has x = 2^-1074, but 1 / |r| = 2^1073 is infinite.
    let idx = DynIndex::new_dyn(1);
    let b = make_vector_with_index(vec![f64::from_bits(2)], &idx);
    let x0 = make_vector_with_index(vec![0.0], &idx);
    let result = gmres_affine(
        |x: &IdxTensor| Ok(x.clone()),
        &b,
        &x0,
        AnyScalar::new_real(1.0),
        AnyScalar::new_real(1.0),
        &GmresOptions::default(),
    )
    .unwrap();
    assert!(result.converged);
    assert_eq!(
        result.solution.to_vec::<f64>().unwrap(),
        vec![f64::from_bits(1)]
    );
}

#[test]
fn gmres_rejects_a_right_hand_side_whose_norm_overflows() {
    // |b| = sqrt(2) * f64::MAX is infinite, so every relative residual would
    // be zero and a closed form or an iteration would report convergence.
    let idx = DynIndex::new_dyn(2);
    let b = make_vector_with_index(vec![f64::MAX, f64::MAX], &idx);
    let x0 = make_vector_with_index(vec![0.0, 0.0], &idx);
    let options = GmresOptions {
        rtol: 1e-20,
        ..Default::default()
    };
    let identity = |x: &IdxTensor| Ok(x.clone());
    let errors = [
        gmres_affine(
            identity,
            &b,
            &x0,
            AnyScalar::new_real(3.0),
            AnyScalar::new_real(0.0),
            &options,
        )
        .unwrap_err(),
        gmres_affine(
            identity,
            &b,
            &x0,
            AnyScalar::new_real(3.0),
            AnyScalar::new_real(1.0),
            &options,
        )
        .unwrap_err(),
        gmres(identity, &b, &x0, &options).unwrap_err(),
    ];
    for error in errors {
        assert!(
            matches!(
                error,
                KrylovError::NumericalBreakdown {
                    solver: "gmres",
                    iteration: 0,
                    quantity: "right-hand-side norm",
                }
            ),
            "{error:?}"
        );
    }
}

#[test]
fn gmres_affine_rejects_non_finite_coefficients_before_any_shortcut() {
    // A zero rhs and the a1 = 0 closed form both return before iterating.
    let idx = DynIndex::new_dyn(1);
    let options = GmresOptions::default();
    for rhs in [0.0, 1.0] {
        let b = make_vector_with_index(vec![rhs], &idx);
        let x0 = make_vector_with_index(vec![0.0], &idx);
        for (a0, a1, name) in [
            (f64::NAN, 0.0, "a0"),
            (f64::INFINITY, 0.0, "a0"),
            (1.0, f64::NAN, "a1"),
            (1.0, f64::NEG_INFINITY, "a1"),
        ] {
            let error = gmres_affine(
                |x: &IdxTensor| Ok(x.clone()),
                &b,
                &x0,
                AnyScalar::new_real(a0),
                AnyScalar::new_real(a1),
                &options,
            )
            .unwrap_err();
            assert!(
                matches!(
                    error,
                    KrylovError::InvalidOptions {
                        solver: "gmres",
                        ..
                    }
                ),
                "{error:?}"
            );
            assert!(
                error
                    .to_string()
                    .contains(&format!("{name} must be finite")),
                "{error}"
            );
        }
    }
}

#[test]
fn gmres_affine_profile_and_zero_rhs_paths() {
    let idx = DynIndex::new_dyn(1);
    let b = make_vector_with_index(vec![0.0], &idx);
    let x0 = make_vector_with_index(vec![7.0], &idx);
    let options = GmresOptions {
        max_iter: 1,
        rtol: 1e-12,
        max_restarts: 1,
        verbose: false,
        check_true_residual: false,
    };

    let result = with_gmres_profile(|| {
        gmres_affine(
            |x: &IdxTensor| Ok(x.clone()),
            &b,
            &x0,
            AnyScalar::new_real(1.0),
            AnyScalar::new_real(1.0),
            &options,
        )
        .unwrap()
    });

    assert!(result.converged);
    assert_eq!(result.iterations, 0);
    assert!(result.solution.sub(&b).unwrap().maxabs().unwrap() < 1e-12);
}

#[test]
fn restart_gmres_options_builder_sets_all_fields() {
    let options = RestartGmresOptions::new()
        .with_max_outer_iters(3)
        .with_rtol(1e-7)
        .with_inner_max_iter(5)
        .with_inner_max_restarts(2)
        .with_min_reduction(0.8)
        .with_inner_rtol(0.25)
        .with_verbose(true);

    assert_eq!(options.max_outer_iters, 3);
    assert_eq!(options.rtol, 1e-7);
    assert_eq!(options.inner_max_iter, 5);
    assert_eq!(options.inner_max_restarts, 2);
    assert_eq!(options.min_reduction, Some(0.8));
    assert_eq!(options.inner_rtol, Some(0.25));
    assert!(options.verbose);
}

#[test]
fn gmres_affine_profile_covers_nonconverged_restart_and_final_paths() {
    let idx = DynIndex::new_dyn(2);
    let b = make_vector_with_index(vec![1.0, 1.0], &idx);
    let x0 = make_vector_with_index(vec![0.0, 0.0], &idx);
    let options = GmresOptions {
        max_iter: 1,
        rtol: 1e-30,
        max_restarts: 1,
        verbose: true,
        check_true_residual: false,
    };

    let result = with_gmres_profile(|| {
        gmres_affine(
            |x: &IdxTensor| scale_vector_f64(x, &[2.0, 5.0]),
            &b,
            &x0,
            AnyScalar::new_real(0.5),
            AnyScalar::new_real(1.25),
            &options,
        )
        .unwrap()
    });

    assert!(!result.converged);
    assert_eq!(result.iterations, 1);
    assert!(result.residual_norm.is_finite());
}

#[test]
fn gmres_affine_profile_covers_scalar_shortcut() {
    let idx = DynIndex::new_dyn(2);
    let b = make_vector_with_index(vec![2.0, 4.0], &idx);
    let x0 = make_vector_with_index(vec![0.0, 0.0], &idx);
    let options = GmresOptions::default();

    let result = with_gmres_profile(|| {
        gmres_affine(
            |x: &IdxTensor| Ok(x.clone()),
            &b,
            &x0,
            AnyScalar::new_real(2.0),
            AnyScalar::new_real(0.0),
            &options,
        )
        .unwrap()
    });

    assert!(result.converged);
    assert_eq!(result.iterations, 0);
    assert_eq!(result.solution.to_vec::<f64>().unwrap(), vec![1.0, 2.0]);
    // One factor of 1 / a0, then the residual: a0 x, b - a0 x and its norm.
    let report = super::LAST_GMRES_PROFILE
        .with(|last| last.borrow().clone())
        .unwrap();
    for count in [
        "scale_calls=2 ",
        "axpby_calls=1 ",
        "norm_calls=1 ",
        "apply_calls=0 ",
    ] {
        assert!(report.contains(count), "{count}: {report}");
    }
}

#[test]
fn gmres_lucky_breakdown_paths_are_reachable_with_zero_tolerance() {
    let idx = DynIndex::new_dyn(1);
    let b = make_vector_with_index(vec![3.0], &idx);
    let x0 = make_vector_with_index(vec![0.0], &idx);
    let options = GmresOptions {
        max_iter: 1,
        rtol: 0.0,
        max_restarts: 1,
        verbose: false,
        check_true_residual: false,
    };

    let result = gmres(|x: &IdxTensor| Ok(x.clone()), &b, &x0, &options).unwrap();
    assert!(!result.converged);
    assert_eq!(result.iterations, 1);
    assert!(result.solution.sub(&b).unwrap().maxabs().unwrap() < 1e-12);

    let affine = gmres_affine(
        |x: &IdxTensor| Ok(x.clone()),
        &b,
        &x0,
        AnyScalar::new_real(0.0),
        AnyScalar::new_real(1.0),
        &options,
    )
    .unwrap();
    assert!(!affine.converged);
    assert_eq!(affine.iterations, 1);
    assert!(affine.solution.sub(&b).unwrap().maxabs().unwrap() < 1e-12);

    let truncated = gmres_with_truncation(
        |x: &IdxTensor| Ok(x.clone()),
        &b,
        &x0,
        &options,
        |_: &mut IdxTensor| Ok(()),
    )
    .unwrap();
    assert!(!truncated.converged);
    assert_eq!(truncated.iterations, 1);
    assert!(truncated.solution.sub(&b).unwrap().maxabs().unwrap() < 1e-12);
}

#[test]
fn gmres_convergence_branches_cover_true_residual_and_affine_fast_finish() {
    let idx = DynIndex::new_dyn(1);
    let b = make_vector_with_index(vec![3.0], &idx);
    let x0 = make_vector_with_index(vec![0.0], &idx);
    let options = GmresOptions {
        max_iter: 1,
        rtol: 1e-12,
        max_restarts: 1,
        verbose: true,
        check_true_residual: true,
    };

    let checked = gmres(|x: &IdxTensor| Ok(x.clone()), &b, &x0, &options).unwrap();
    assert!(checked.converged);
    assert!(checked.solution.sub(&b).unwrap().maxabs().unwrap() < 1e-12);

    let truncated = gmres_with_truncation(
        |x: &IdxTensor| Ok(x.clone()),
        &b,
        &x0,
        &options,
        |_: &mut IdxTensor| Ok(()),
    )
    .unwrap();
    assert!(truncated.converged);
    assert!(truncated.solution.sub(&b).unwrap().maxabs().unwrap() < 1e-12);

    let no_true_check = GmresOptions {
        check_true_residual: false,
        ..options
    };
    let affine = gmres_affine(
        |x: &IdxTensor| Ok(x.clone()),
        &b,
        &x0,
        AnyScalar::new_real(0.0),
        AnyScalar::new_real(1.0),
        &no_true_check,
    )
    .unwrap();
    assert!(affine.converged);
    assert!(affine.solution.sub(&b).unwrap().maxabs().unwrap() < 1e-12);
}

#[test]
fn gmres_affine_profile_covers_true_residual_rejection_and_lucky_breakdown() {
    use std::cell::Cell;

    let idx = DynIndex::new_dyn(1);
    let b = make_vector_with_index(vec![1.0], &idx);
    let x0 = make_vector_with_index(vec![0.0], &idx);
    let checked_options = GmresOptions {
        max_iter: 1,
        rtol: 1e-12,
        max_restarts: 1,
        verbose: true,
        check_true_residual: true,
    };

    let calls = Cell::new(0usize);
    let checked = with_gmres_profile(|| {
        gmres_affine(
            |x: &IdxTensor| {
                let call = calls.get();
                calls.set(call + 1);
                if call == 2 {
                    x.scale(AnyScalar::new_real(2.0))
                        .map_err(anyhow::Error::from)
                } else {
                    Ok(x.clone())
                }
            },
            &b,
            &x0,
            AnyScalar::new_real(0.0),
            AnyScalar::new_real(1.0),
            &checked_options,
        )
        .unwrap()
    });
    assert!(checked.converged);
    assert!(checked.solution.sub(&b).unwrap().maxabs().unwrap() < 1e-12);

    let lucky_options = GmresOptions {
        check_true_residual: false,
        rtol: 0.0,
        ..checked_options
    };
    let lucky = with_gmres_profile(|| {
        gmres_affine(
            |x: &IdxTensor| Ok(x.clone()),
            &b,
            &x0,
            AnyScalar::new_real(0.0),
            AnyScalar::new_real(1.0),
            &lucky_options,
        )
        .unwrap()
    });
    assert!(!lucky.converged);
    assert_eq!(lucky.iterations, 1);
    assert!(lucky.solution.sub(&b).unwrap().maxabs().unwrap() < 1e-12);
}

#[test]
fn gmres_zero_cycle_and_restart_nonzero_update_paths() {
    let idx = DynIndex::new_dyn(1);
    let b = make_vector_with_index(vec![2.0], &idx);
    let x0 = make_vector_with_index(vec![0.0], &idx);
    let zero_cycle_options = GmresOptions {
        max_iter: 0,
        rtol: 1e-12,
        max_restarts: 1,
        verbose: false,
        check_true_residual: false,
    };

    let zero_cycle = gmres_with_total_iteration_limit(
        |x: &IdxTensor| Ok(x.clone()),
        &b,
        &x0,
        &zero_cycle_options,
        1,
    )
    .unwrap();
    assert!(!zero_cycle.converged);
    assert_eq!(zero_cycle.iterations, 0);

    let restart_options = RestartGmresOptions {
        max_outer_iters: 2,
        rtol: 0.0,
        inner_max_iter: 1,
        inner_max_restarts: 0,
        min_reduction: None,
        inner_rtol: Some(0.0),
        verbose: true,
    };
    let restarted = restart_gmres_with_truncation(
        |x: &IdxTensor| Ok(x.clone()),
        &b,
        None,
        &restart_options,
        |_: &mut IdxTensor| Ok(()),
    )
    .unwrap();
    assert!(!restarted.converged);
    assert_eq!(restarted.outer_iterations, 2);
    assert!(restarted.solution.sub(&b).unwrap().maxabs().unwrap() < 1e-12);
}

#[test]
fn gmres_private_helpers_cover_edge_paths() {
    let zero = AnyScalar::new_real(0.0);
    let (c, s) = compute_givens_rotation(&zero, &zero);
    assert!(c.is_real());
    assert!(s.is_real());
    assert_eq!(c.real(), 1.0);
    assert_eq!(s.real(), 0.0);

    let empty = solve_upper_triangular(&[], &[], "gmres").unwrap();
    assert!(empty.is_empty());

    let singular = solve_upper_triangular(
        &[vec![AnyScalar::new_real(0.0)]],
        &[AnyScalar::new_real(1.0)],
        "gmres",
    )
    .unwrap_err();
    assert!(singular.to_string().contains("Near-singular"));

    let idx = DynIndex::new_dyn(2);
    let x = make_vector_with_index(vec![1.0, 1.0], &idx);
    let v = make_vector_with_index(vec![2.0, -1.0], &idx);
    let updated = update_solution(&x, &[v], &[AnyScalar::new_real(3.0)]).unwrap();
    assert_eq!(updated.to_vec::<f64>().unwrap(), vec![7.0, -2.0]);
}

#[test]
fn krylov_basis_combinations_reject_an_empty_basis_or_mismatched_coefficients() {
    let idx = DynIndex::new_dyn(2);
    let basis = [make_vector_with_index(vec![1.0, 0.0], &idx)];
    let too_many = [Complex64::new(1.0, 0.0), Complex64::new(0.5, 0.0)];

    let lanczos = combine_basis_with_coefficients(&basis, &too_many).unwrap_err();
    assert!(
        lanczos
            .to_string()
            .contains("coefficient length 2 does not match basis length 1"),
        "{lanczos}"
    );

    let expm = combine_basis_with_complex_coefficients(
        &basis,
        &too_many,
        "hermitian_krylov_expm_multiply",
    )
    .unwrap_err();
    assert!(
        expm.to_string()
            .contains("coefficient length 2 does not match basis length 1"),
        "{expm}"
    );

    let empty: Result<IdxTensor> = combine_basis_with_coefficients::<IdxTensor>(&[], &[]);
    let empty = empty.unwrap_err();
    assert!(empty.to_string().contains("empty Krylov basis"), "{empty}");

    let empty: Result<IdxTensor> = combine_basis_with_complex_coefficients::<IdxTensor>(
        &[],
        &[],
        "hermitian_krylov_expm_multiply",
    );
    let empty = empty.unwrap_err();
    assert!(empty.to_string().contains("empty Krylov basis"), "{empty}");
    assert!(
        empty.to_string().contains("hermitian_krylov_expm_multiply"),
        "{empty}"
    );
}

#[test]
fn restart_gmres_rejects_an_inner_max_restarts_that_overflows() {
    let idx = DynIndex::new_dyn(1);
    let b = make_vector_with_index(vec![1.0], &idx);
    let options = RestartGmresOptions::new().with_inner_max_restarts(usize::MAX);

    let err = restart_gmres_with_truncation(
        |x: &IdxTensor| Ok(x.clone()),
        &b,
        None,
        &options,
        |_: &mut IdxTensor| Ok(()),
    )
    .unwrap_err();

    assert!(
        err.to_string()
            .contains("inner_max_restarts + 1 overflows usize"),
        "{err}"
    );
}

#[test]
fn gmres_affine_profile_covers_the_closed_form() {
    // `a1 = 0` with `b = a0 x` takes the closed form, so the profile has to
    // report the operator, scaling and update calls made there.
    let idx = DynIndex::new_dyn(1);
    let b = make_vector_with_index(vec![1.0], &idx);
    let x0 = make_vector_with_index(vec![0.0], &idx);
    let options = GmresOptions::default();

    let result = with_gmres_profile(|| {
        gmres_affine(
            |x: &IdxTensor| Ok(x.clone()),
            &b,
            &x0,
            AnyScalar::new_real(1.0),
            AnyScalar::new_real(0.0).enable_grad().unwrap(),
            &options,
        )
        .unwrap()
    });

    assert!(result.converged);
    assert_eq!(result.iterations, 0);
    assert_eq!(result.solution.to_vec::<f64>().unwrap(), vec![1.0]);
    let report = super::LAST_GMRES_PROFILE
        .with(|last| last.borrow().clone())
        .unwrap();
    for count in ["apply_calls=1 ", "scale_calls=4 ", "axpby_calls=2 "] {
        assert!(report.contains(count), "{count}: {report}");
    }
}

#[test]
fn gmres_rejects_a_true_residual_that_contradicts_the_hessenberg_estimate() {
    use std::cell::Cell;

    let idx = DynIndex::new_dyn(1);
    let b = make_vector_with_index(vec![1.0], &idx);
    let x0 = make_vector_with_index(vec![0.0], &idx);
    let options = GmresOptions {
        max_iter: 1,
        rtol: 1.0e-12,
        max_restarts: 1,
        verbose: false,
        check_true_residual: true,
    };

    // The third operator call is the true-residual check; answering it with a
    // different operator is how a truncated operator breaks the orthogonality
    // the Hessenberg residual estimate relies on (issue #207).
    let calls = Cell::new(0usize);
    let result = gmres(
        |x: &IdxTensor| {
            let call = calls.get();
            calls.set(call + 1);
            if call == 2 {
                x.scale(AnyScalar::new_real(2.0))
                    .map_err(anyhow::Error::from)
            } else {
                Ok(x.clone())
            }
        },
        &b,
        &x0,
        &options,
    )
    .unwrap();

    // The rejected estimate does not end the solve: the solution is measured
    // again and reported as converged only because the true residual is zero.
    assert_eq!(result.iterations, 1);
    assert!(result.converged);
    assert_eq!(result.solution.to_vec::<f64>().unwrap(), vec![1.0]);
    assert_eq!(result.residual_norm, 0.0);
    assert_eq!(calls.get(), 4);
}

/// Helper to create a 1D tensor (vector) with given data and shared index.
fn make_vector_with_index(data: Vec<f64>, idx: &DynIndex) -> IdxTensor {
    IdxTensor::from_dense(vec![idx.clone()], data).unwrap()
}

fn scale_vector_f64(x: &IdxTensor, diag: &[f64]) -> Result<IdxTensor> {
    let x_data = x.to_vec::<f64>()?;
    let result_data: Vec<f64> = x_data
        .iter()
        .zip(diag.iter())
        .map(|(&xi, &di)| xi * di)
        .collect();
    Ok(IdxTensor::from_dense(x.indices.clone(), result_data).unwrap())
}

fn scale_vector_c64(x: &IdxTensor, diag: &[f64]) -> Result<IdxTensor> {
    let x_data = x.to_vec::<Complex64>()?;
    let result_data: Vec<_> = x_data
        .iter()
        .zip(diag.iter())
        .map(|(&xi, &di)| xi * di)
        .collect();
    Ok(IdxTensor::from_dense(x.indices.clone(), result_data).unwrap())
}

fn apply_matrix2_f64(x: &IdxTensor, a_data: &[f64; 4]) -> Result<IdxTensor> {
    let x_data = x.to_vec::<f64>()?;
    let result_data = vec![
        a_data[0] * x_data[0] + a_data[1] * x_data[1],
        a_data[2] * x_data[0] + a_data[3] * x_data[1],
    ];
    Ok(IdxTensor::from_dense(x.indices.clone(), result_data).unwrap())
}

fn make_vector_c64(data: Vec<Complex64>, idx: &DynIndex) -> IdxTensor {
    IdxTensor::from_dense(vec![idx.clone()], data).unwrap()
}

fn apply_matrix2_c64(x: &IdxTensor, a_data: &[Complex64; 4]) -> Result<IdxTensor> {
    let x_data = x.to_vec::<Complex64>()?;
    let result_data = vec![
        a_data[0] * x_data[0] + a_data[1] * x_data[1],
        a_data[2] * x_data[0] + a_data[3] * x_data[1],
    ];
    Ok(IdxTensor::from_dense(x.indices.clone(), result_data).unwrap())
}

#[test]
fn test_givens_rotation_real() {
    let a = AnyScalar::new_real(3.0);
    let b = AnyScalar::new_real(4.0);
    let (c, s) = compute_givens_rotation(&a, &b);

    // c = 3/5 = 0.6, s = 4/5 = 0.8
    assert!(!c.is_complex());
    assert!(!s.is_complex());
    assert!((c.real() - 0.6).abs() < 1e-10);
    assert!((s.real() - 0.8).abs() < 1e-10);
}

#[test]
fn test_apply_givens_rotation_real() {
    let c = AnyScalar::new_real(0.6);
    let s = AnyScalar::new_real(0.8);
    let x = AnyScalar::new_real(3.0);
    let y = AnyScalar::new_real(4.0);

    let (new_x, new_y) = apply_givens_rotation(&c, &s, &x, &y);

    // new_x = 0.6*3 + 0.8*4 = 1.8 + 3.2 = 5.0
    // new_y = -0.8*3 + 0.6*4 = -2.4 + 2.4 = 0.0
    assert!(!new_x.is_complex());
    assert!(!new_y.is_complex());
    assert!((new_x.real() - 5.0).abs() < 1e-10);
    assert!(new_y.real().abs() < 1e-10);
}

#[test]
fn test_givens_rotation_complex() {
    let a = AnyScalar::new_complex(3.0, 4.0);
    let b = AnyScalar::new_complex(1.0, -2.0);
    let (c, s) = compute_givens_rotation(&a, &b);

    assert!(c.is_real());
    assert!(s.is_complex());

    let (first, second) = apply_givens_rotation(&c, &s, &a, &b);
    let expected_norm = (3.0_f64 * 3.0 + 4.0 * 4.0 + 1.0 * 1.0 + 2.0 * 2.0).sqrt();
    assert!((first.abs() - expected_norm).abs() < 1e-12);
    assert!(second.abs() < 1e-12, "{second:?}");
    assert!(((c.abs() * c.abs() + s.abs() * s.abs()) - 1.0).abs() < 1e-12);
}

#[test]
fn test_apply_givens_rotation_complex() {
    let c = AnyScalar::new_real(0.6);
    let s = AnyScalar::new_complex(0.8, -0.2);
    let x = AnyScalar::new_complex(3.0, 1.0);
    let y = AnyScalar::new_complex(4.0, -2.0);

    let (new_x, new_y) = apply_givens_rotation(&c, &s, &x, &y);

    assert!(new_x.is_complex());
    assert!(new_y.is_complex());
    assert!(new_x.real().is_finite() && new_x.imag().is_finite());
    assert!(new_y.real().is_finite() && new_y.imag().is_finite());
}

#[test]
fn test_complex_givens_rotation_eliminates_second_component() {
    let cases = [
        (
            AnyScalar::new_complex(2.0, -3.0),
            AnyScalar::new_complex(-1.5, 0.75),
        ),
        (
            AnyScalar::new_complex(0.0, 0.0),
            AnyScalar::new_complex(1.0, -2.0),
        ),
        (
            AnyScalar::new_complex(-0.25, 0.5),
            AnyScalar::new_complex(3.0, 4.0),
        ),
    ];

    for (a, b) in cases {
        let (c, s) = compute_givens_rotation(&a, &b);
        let (_first, second) = apply_givens_rotation(&c, &s, &a, &b);
        assert!(second.abs() < 1e-12, "a={a:?}, b={b:?}, second={second:?}");
    }
}

#[test]
fn test_gmres_identity_operator() {
    // Solve A x = b where A = I (identity)
    // Solution: x = b
    let idx = DynIndex::new_dyn(3);
    let b = make_vector_with_index(vec![1.0, 2.0, 3.0], &idx);
    let x0 = make_vector_with_index(vec![0.0, 0.0, 0.0], &idx);

    // Identity operator: A x = x
    let apply_a = |x: &IdxTensor| -> Result<IdxTensor> { Ok(x.clone()) };

    let options = GmresOptions {
        max_iter: 10,
        rtol: 1e-10,
        max_restarts: 1,
        verbose: false,
        check_true_residual: false,
    };

    let result = gmres(apply_a, &b, &x0, &options).unwrap();

    assert!(result.converged, "GMRES should converge for identity");
    assert!(
        result.residual_norm < 1e-10,
        "Residual should be small: {}",
        result.residual_norm
    );

    // Check solution matches b
    let diff = result
        .solution
        .axpby(AnyScalar::new_real(1.0), &b, AnyScalar::new_real(-1.0))
        .unwrap();
    assert!(diff.norm().unwrap() < 1e-10, "Solution should equal b");
}

#[test]
fn test_gmres_diagonal_matrix() {
    // Solve A x = b where A = diag(2, 3, 4)
    // b = [2, 6, 12] → x = [1, 2, 3]
    let idx = DynIndex::new_dyn(3);
    let b = make_vector_with_index(vec![2.0, 6.0, 12.0], &idx);
    let x0 = make_vector_with_index(vec![0.0, 0.0, 0.0], &idx);
    let expected_x = make_vector_with_index(vec![1.0, 2.0, 3.0], &idx);

    // Diagonal scaling operator
    let diag = [2.0, 3.0, 4.0];
    let apply_a = move |x: &IdxTensor| scale_vector_f64(x, &diag);

    let options = GmresOptions {
        max_iter: 10,
        rtol: 1e-10,
        max_restarts: 1,
        verbose: false,
        check_true_residual: false,
    };

    let result = gmres(apply_a, &b, &x0, &options).unwrap();

    assert!(result.converged, "GMRES should converge");
    assert!(
        result.residual_norm < 1e-10,
        "Residual should be small: {}",
        result.residual_norm
    );

    // Check solution
    let diff = result
        .solution
        .axpby(
            AnyScalar::new_real(1.0),
            &expected_x,
            AnyScalar::new_real(-1.0),
        )
        .unwrap();
    assert!(
        diff.norm().unwrap() < 1e-8,
        "Solution error too large: {}",
        diff.norm().unwrap()
    );
}

#[test]
fn test_gmres_complex_nonsymmetric_matrix() {
    let idx = DynIndex::new_dyn(2);
    let expected_x = make_vector_c64(
        vec![Complex64::new(1.0, -0.5), Complex64::new(-2.0, 0.75)],
        &idx,
    );
    let x0 = make_vector_c64(vec![Complex64::new(0.0, 0.0); 2], &idx);
    let a_data = [
        Complex64::new(2.0, 0.5),
        Complex64::new(-1.0, 0.25),
        Complex64::new(0.75, -0.5),
        Complex64::new(1.5, 1.0),
    ];
    let b = apply_matrix2_c64(&expected_x, &a_data).unwrap();
    let apply_a = move |x: &IdxTensor| apply_matrix2_c64(x, &a_data);
    let options = GmresOptions {
        max_iter: 2,
        rtol: 1e-12,
        max_restarts: 1,
        verbose: false,
        check_true_residual: true,
    };

    let result = gmres(apply_a, &b, &x0, &options).unwrap();
    assert!(result.converged, "residual={}", result.residual_norm);
    let diff = result
        .solution
        .axpby(
            AnyScalar::new_real(1.0),
            &expected_x,
            AnyScalar::new_real(-1.0),
        )
        .unwrap();
    assert!(
        diff.norm().unwrap() < 1e-10,
        "solution error={}",
        diff.norm().unwrap()
    );
}

#[test]
fn test_gmres_with_total_iteration_limit_shortens_final_restart() {
    let idx = DynIndex::new_dyn(6);
    let b = make_vector_with_index(vec![1.0; 6], &idx);
    let x0 = make_vector_with_index(vec![0.0; 6], &idx);

    let diag = [1.0, 1.7, 2.3, 3.1, 4.2, 5.6];
    let apply_a = move |x: &IdxTensor| scale_vector_f64(x, &diag);
    let options = GmresOptions {
        max_iter: 3,
        rtol: 0.0,
        max_restarts: 3,
        verbose: false,
        check_true_residual: false,
    };

    let result = gmres_with_total_iteration_limit(apply_a, &b, &x0, &options, 4).unwrap();

    assert_eq!(result.iterations, 4);
    assert!(!result.converged);
}

#[test]
fn test_gmres_with_total_iteration_limit_allows_zero_iterations() {
    let idx = DynIndex::new_dyn(3);
    let b = make_vector_with_index(vec![1.0, 2.0, 3.0], &idx);
    let x0 = make_vector_with_index(vec![0.0, 0.0, 0.0], &idx);

    let apply_a = |x: &IdxTensor| -> Result<IdxTensor> { Ok(x.clone()) };
    let options = GmresOptions {
        max_iter: 3,
        rtol: 1e-10,
        max_restarts: 2,
        verbose: false,
        check_true_residual: false,
    };

    let result = gmres_with_total_iteration_limit(apply_a, &b, &x0, &options, 0).unwrap();

    assert_eq!(result.iterations, 0);
    assert!(!result.converged);
    assert!(result.solution.sub(&x0).unwrap().norm().unwrap() < 1.0e-12);
}

#[test]
fn test_gmres_nonsymmetric_matrix() {
    // Solve A x = b where A is a 2x2 non-symmetric matrix
    // A = [[2, 1], [0, 3]]
    // A x = [2*1 + 1*2, 0*1 + 3*2] = [4, 6]
    // So b = [4, 6] → x = [1, 2]
    let idx = DynIndex::new_dyn(2);
    let b = make_vector_with_index(vec![4.0, 6.0], &idx);
    let x0 = make_vector_with_index(vec![0.0, 0.0], &idx);
    let expected_x = make_vector_with_index(vec![1.0, 2.0], &idx);

    // Matrix A = [[2, 1], [0, 3]]
    let a_data = [2.0, 1.0, 0.0, 3.0];

    let apply_a = move |x: &IdxTensor| apply_matrix2_f64(x, &a_data);

    let options = GmresOptions {
        max_iter: 10,
        rtol: 1e-10,
        max_restarts: 1,
        verbose: false,
        check_true_residual: false,
    };

    let result = gmres(apply_a, &b, &x0, &options).unwrap();

    assert!(result.converged, "GMRES should converge");

    // Check solution
    let diff = result
        .solution
        .axpby(
            AnyScalar::new_real(1.0),
            &expected_x,
            AnyScalar::new_real(-1.0),
        )
        .unwrap();
    assert!(
        diff.norm().unwrap() < 1e-8,
        "Solution error too large: {}",
        diff.norm().unwrap()
    );
}

#[test]
fn test_gmres_with_good_initial_guess() {
    // If initial guess is already the solution, should converge immediately
    let idx = DynIndex::new_dyn(3);
    let b = make_vector_with_index(vec![2.0, 4.0, 6.0], &idx);
    let x0 = make_vector_with_index(vec![1.0, 2.0, 3.0], &idx); // Already the solution for A=diag(2,2,2)

    let apply_a = |x: &IdxTensor| -> Result<IdxTensor> {
        // A = 2*I
        x.scale(AnyScalar::new_real(2.0))
            .map_err(anyhow::Error::from)
    };

    let options = GmresOptions {
        max_iter: 10,
        rtol: 1e-10,
        max_restarts: 1,
        verbose: false,
        check_true_residual: false,
    };

    let result = gmres(apply_a, &b, &x0, &options).unwrap();

    assert!(result.converged);
    assert_eq!(result.iterations, 0, "Should converge with 0 iterations");
}

/// Helper to create a 1D complex tensor (vector) with given data and shared index.
fn make_vector_c64_with_index(data: Vec<num_complex::Complex64>, idx: &DynIndex) -> IdxTensor {
    IdxTensor::from_dense(vec![idx.clone()], data).unwrap()
}

#[test]
fn test_gmres_identity_operator_c64() {
    // Solve A x = b where A = I (identity), b is complex
    // Solution: x = b
    use num_complex::Complex64;

    let idx = DynIndex::new_dyn(4);
    let b = make_vector_c64_with_index(
        vec![
            Complex64::new(1.0, 2.0),
            Complex64::new(-3.0, 0.5),
            Complex64::new(0.0, -1.0),
            Complex64::new(2.5, 3.5),
        ],
        &idx,
    );
    let x0 = make_vector_c64_with_index(vec![Complex64::new(0.0, 0.0); 4], &idx);

    // Identity operator: A x = x
    let apply_a = |x: &IdxTensor| -> Result<IdxTensor> { Ok(x.clone()) };

    let options = GmresOptions {
        max_iter: 20,
        rtol: 1e-10,
        max_restarts: 1,
        verbose: false,
        check_true_residual: false,
    };

    let result = gmres(apply_a, &b, &x0, &options).unwrap();

    // Check solution matches b
    let diff = result
        .solution
        .axpby(AnyScalar::new_real(1.0), &b, AnyScalar::new_real(-1.0))
        .unwrap();
    let err = diff.norm().unwrap();

    assert!(result.converged, "GMRES should converge for identity (c64)");
    assert!(
        result.residual_norm < 1e-10,
        "Residual should be small: {}",
        result.residual_norm
    );
    assert!(err < 1e-8, "Solution should equal b, error: {}", err);
}

#[test]
fn test_gmres_diagonal_c64() {
    // Solve A x = b where A = diag(2+i, 3-i, 1+2i, 4)
    use num_complex::Complex64;

    let idx = DynIndex::new_dyn(4);
    let diag = [
        Complex64::new(2.0, 1.0),
        Complex64::new(3.0, -1.0),
        Complex64::new(1.0, 2.0),
        Complex64::new(4.0, 0.0),
    ];
    let x_true = [
        Complex64::new(1.0, -1.0),
        Complex64::new(0.5, 2.0),
        Complex64::new(-1.0, 0.0),
        Complex64::new(0.0, 1.0),
    ];
    let b_data: Vec<Complex64> = diag.iter().zip(x_true.iter()).map(|(d, x)| d * x).collect();

    let b = make_vector_c64_with_index(b_data, &idx);
    let x0 = make_vector_c64_with_index(vec![Complex64::new(0.0, 0.0); 4], &idx);
    let expected = make_vector_c64_with_index(x_true.to_vec(), &idx);

    let apply_a = move |x: &IdxTensor| -> Result<IdxTensor> {
        let x_data = x.to_vec::<Complex64>()?;
        let result_data: Vec<Complex64> = x_data
            .iter()
            .zip(diag.iter())
            .map(|(&xi, &di)| di * xi)
            .collect();
        Ok(IdxTensor::from_dense(x.indices.clone(), result_data).unwrap())
    };

    let options = GmresOptions {
        max_iter: 20,
        rtol: 1e-10,
        max_restarts: 1,
        verbose: false,
        check_true_residual: false,
    };

    let result = gmres(apply_a, &b, &x0, &options).unwrap();

    let diff = result
        .solution
        .axpby(
            AnyScalar::new_real(1.0),
            &expected,
            AnyScalar::new_real(-1.0),
        )
        .unwrap();
    let err = diff.norm().unwrap();

    assert!(result.converged, "GMRES should converge for diagonal (c64)");
    assert!(err < 1e-8, "Solution error too large: {}", err);
}

#[test]
fn test_gmres_zero_rhs() {
    // Solve A x = 0 → x = 0 (for any invertible A)
    let idx = DynIndex::new_dyn(3);
    let b = make_vector_with_index(vec![0.0, 0.0, 0.0], &idx);
    let x0 = make_vector_with_index(vec![1.0, 2.0, 3.0], &idx);

    let apply_a = |x: &IdxTensor| -> Result<IdxTensor> { Ok(x.clone()) };

    let options = GmresOptions::default();

    let result = gmres(apply_a, &b, &x0, &options).unwrap();

    // The zero vector solves the homogeneous system.
    assert!(result.converged);
}

// ==========================================================================
// Tests for restart_gmres_with_truncation
// ==========================================================================

#[test]
fn test_restart_gmres_identity_operator() {
    // Solve A x = b where A = I (identity)
    let idx = DynIndex::new_dyn(3);
    let b = make_vector_with_index(vec![1.0, 2.0, 3.0], &idx);

    let apply_a = |x: &IdxTensor| -> Result<IdxTensor> { Ok(x.clone()) };

    // No-op truncation
    let truncate = |_x: &mut IdxTensor| -> Result<()> { Ok(()) };

    let options = RestartGmresOptions::default();

    let result = restart_gmres_with_truncation(apply_a, &b, None, &options, truncate).unwrap();

    assert!(
        result.converged,
        "Restart GMRES should converge for identity"
    );
    assert!(
        result.residual_norm < 1e-10,
        "Residual should be small: {}",
        result.residual_norm
    );

    // Check solution matches b
    let diff = result
        .solution
        .axpby(AnyScalar::new_real(1.0), &b, AnyScalar::new_real(-1.0))
        .unwrap();
    assert!(diff.norm().unwrap() < 1e-10, "Solution should equal b");
}

#[test]
fn test_restart_gmres_diagonal_matrix() {
    // Solve A x = b where A = diag(2, 3, 4)
    // b = [2, 6, 12] → x = [1, 2, 3]
    let idx = DynIndex::new_dyn(3);
    let b = make_vector_with_index(vec![2.0, 6.0, 12.0], &idx);
    let expected_x = make_vector_with_index(vec![1.0, 2.0, 3.0], &idx);

    let diag = [2.0, 3.0, 4.0];
    let apply_a = move |x: &IdxTensor| scale_vector_f64(x, &diag);

    // No-op truncation
    let truncate = |_x: &mut IdxTensor| -> Result<()> { Ok(()) };

    let options = RestartGmresOptions {
        max_outer_iters: 10,
        rtol: 1e-10,
        inner_max_iter: 5,
        inner_max_restarts: 0,
        min_reduction: None,
        inner_rtol: None,
        verbose: false,
    };

    let result = restart_gmres_with_truncation(apply_a, &b, None, &options, truncate).unwrap();

    assert!(result.converged, "Restart GMRES should converge");
    assert!(
        result.residual_norm < 1e-10,
        "Residual should be small: {}",
        result.residual_norm
    );

    // Check solution
    let diff = result
        .solution
        .axpby(
            AnyScalar::new_real(1.0),
            &expected_x,
            AnyScalar::new_real(-1.0),
        )
        .unwrap();
    assert!(
        diff.norm().unwrap() < 1e-8,
        "Solution error too large: {}",
        diff.norm().unwrap()
    );
}

#[test]
fn test_restart_gmres_with_initial_guess() {
    // Solve A x = b with a good initial guess
    let idx = DynIndex::new_dyn(3);
    let b = make_vector_with_index(vec![2.0, 6.0, 12.0], &idx);
    let x0 = make_vector_with_index(vec![0.9, 1.9, 2.9], &idx); // Close to [1, 2, 3]
    let expected_x = make_vector_with_index(vec![1.0, 2.0, 3.0], &idx);

    let diag = [2.0, 3.0, 4.0];
    let apply_a = move |x: &IdxTensor| scale_vector_f64(x, &diag);

    let truncate = |_x: &mut IdxTensor| -> Result<()> { Ok(()) };

    let options = RestartGmresOptions::default();

    let result = restart_gmres_with_truncation(apply_a, &b, Some(&x0), &options, truncate).unwrap();

    assert!(result.converged, "Should converge with good initial guess");

    let diff = result
        .solution
        .axpby(
            AnyScalar::new_real(1.0),
            &expected_x,
            AnyScalar::new_real(-1.0),
        )
        .unwrap();
    assert!(
        diff.norm().unwrap() < 1e-8,
        "Solution error too large: {}",
        diff.norm().unwrap()
    );
}

#[test]
fn test_restart_gmres_outer_iterations_tracked() {
    // Verify that outer_iterations is tracked correctly
    let idx = DynIndex::new_dyn(3);
    let b = make_vector_with_index(vec![2.0, 6.0, 12.0], &idx);

    let diag = [2.0, 3.0, 4.0];
    let apply_a = move |x: &IdxTensor| scale_vector_f64(x, &diag);

    let truncate = |_x: &mut IdxTensor| -> Result<()> { Ok(()) };

    // Use small inner_max_iter to encourage multiple outer iterations
    let options = RestartGmresOptions {
        max_outer_iters: 20,
        rtol: 1e-10,
        inner_max_iter: 2,
        inner_max_restarts: 0,
        min_reduction: None,
        inner_rtol: Some(0.1),
        verbose: false,
    };

    let result = restart_gmres_with_truncation(apply_a, &b, None, &options, truncate).unwrap();

    assert!(result.converged, "Should converge");
    // Verify iteration counts are reasonable
    assert!(
        result.iterations >= 1,
        "Should have at least 1 inner iteration"
    );
    // outer_iterations can be 0 if converged at first check
    assert!(
        result.outer_iterations <= options.max_outer_iters,
        "outer_iterations should not exceed max_outer_iters"
    );
}

#[test]
fn test_restart_gmres_zero_rhs() {
    // Solve A x = 0 → x = 0
    let idx = DynIndex::new_dyn(3);
    let b = make_vector_with_index(vec![0.0, 0.0, 0.0], &idx);

    let apply_a = |x: &IdxTensor| -> Result<IdxTensor> { Ok(x.clone()) };
    let truncate = |_x: &mut IdxTensor| -> Result<()> { Ok(()) };

    let options = RestartGmresOptions::default();

    let result = restart_gmres_with_truncation(apply_a, &b, None, &options, truncate).unwrap();

    assert!(result.converged, "Should converge for zero RHS");
    assert_eq!(result.iterations, 0, "Should converge immediately");
    assert_eq!(result.outer_iterations, 0, "Should have 0 outer iterations");
}

#[test]
fn test_restart_gmres_options_builder() {
    let options = RestartGmresOptions::new()
        .with_max_outer_iters(30)
        .with_rtol(1e-12)
        .with_inner_max_iter(15)
        .with_inner_max_restarts(1)
        .with_min_reduction(0.95)
        .with_inner_rtol(0.01)
        .with_verbose(true);

    assert_eq!(options.max_outer_iters, 30);
    assert!((options.rtol - 1e-12).abs() < 1e-15);
    assert_eq!(options.inner_max_iter, 15);
    assert_eq!(options.inner_max_restarts, 1);
    assert_eq!(options.min_reduction, Some(0.95));
    assert_eq!(options.inner_rtol, Some(0.01));
    assert!(options.verbose);
}

#[test]
fn test_gmres_with_truncation_check_true_residual_safe() {
    // When check_true_residual is enabled and convergence is reported,
    // the residual_norm should reflect the checked residual (not the
    // potentially inaccurate Hessenberg estimate).
    let idx = DynIndex::new_dyn(3);
    let b = make_vector_with_index(vec![2.0, 6.0, 12.0], &idx);
    let x0 = make_vector_with_index(vec![0.0, 0.0, 0.0], &idx);

    let diag = [2.0, 3.0, 4.0];
    let apply_a = move |x: &IdxTensor| scale_vector_f64(x, &diag);

    // No-op truncation: convergence should work normally with check enabled
    let truncate = |_x: &mut IdxTensor| -> Result<()> { Ok(()) };

    let options = GmresOptions {
        max_iter: 10,
        rtol: 1e-10,
        max_restarts: 3,
        verbose: false,
        check_true_residual: true,
    };

    let result = gmres_with_truncation(apply_a, &b, &x0, &options, truncate).unwrap();

    assert!(
        result.converged,
        "Should converge with true residual check and no-op truncation"
    );

    // Verify the reported residual is actually the checked residual
    let ax = apply_a(&result.solution).unwrap();
    let r = ax
        .axpby(AnyScalar::new_real(1.0), &b, AnyScalar::new_real(-1.0))
        .unwrap();
    let true_rel_res = r.norm().unwrap() / b.norm().unwrap();
    assert!(
        true_rel_res < 1e-8,
        "True residual should be small: {}",
        true_rel_res
    );
}

#[test]
#[allow(clippy::needless_borrows_for_generic_args)]
fn test_gmres_with_truncation_check_true_residual_consistency() {
    // Test that when check_true_residual is enabled, the reported residual_norm
    // is consistent with the actual checked (truncated) residual.
    let idx = DynIndex::new_dyn(4);
    let b = make_vector_with_index(vec![1.0, 2.0, 3.0, 4.0], &idx);
    let x0 = make_vector_with_index(vec![0.0, 0.0, 0.0, 0.0], &idx);

    // A = diag(1, 2, 3, 4)
    let diag = [1.0, 2.0, 3.0, 4.0];
    let apply_a = move |x: &IdxTensor| scale_vector_f64(x, &diag);

    // No-op truncation: the solver should converge normally
    let truncate = |_x: &mut IdxTensor| -> Result<()> { Ok(()) };

    // Without check: converged with Hessenberg residual
    let options_no_check = GmresOptions {
        max_iter: 10,
        rtol: 1e-10,
        max_restarts: 3,
        verbose: false,
        check_true_residual: false,
    };
    let result_no_check =
        gmres_with_truncation(&apply_a, &b, &x0, &options_no_check, &truncate).unwrap();

    // With check: converged with verified residual
    let options_check = GmresOptions {
        max_iter: 10,
        rtol: 1e-10,
        max_restarts: 3,
        verbose: false,
        check_true_residual: true,
    };
    let result_check = gmres_with_truncation(&apply_a, &b, &x0, &options_check, &truncate).unwrap();

    // Both should converge for this simple problem
    assert!(result_no_check.converged, "No-check should converge");
    assert!(result_check.converged, "With-check should converge");

    // With check, the reported residual should be the true residual
    let ax = apply_a(&result_check.solution).unwrap();
    let r = ax
        .axpby(AnyScalar::new_real(1.0), &b, AnyScalar::new_real(-1.0))
        .unwrap();
    let true_rel_res = r.norm().unwrap() / b.norm().unwrap();

    // The reported residual should match the true residual closely
    assert!(
        (result_check.residual_norm - true_rel_res).abs() < 1e-8,
        "Reported residual ({:.6e}) should match true residual ({:.6e})",
        result_check.residual_norm,
        true_rel_res
    );
}

// ==========================================================================
// Tests for uncovered code paths
// ==========================================================================

#[test]
fn test_gmres_verbose_output() {
    // Exercise verbose code paths in gmres (lines 151, 158-161, 242)
    let idx = DynIndex::new_dyn(2);
    let b = make_vector_with_index(vec![4.0, 6.0], &idx);
    let x0 = make_vector_with_index(vec![0.0, 0.0], &idx);

    let a_data = [2.0, 1.0, 0.0, 3.0];
    let apply_a = move |x: &IdxTensor| apply_matrix2_f64(x, &a_data);

    let options = GmresOptions {
        max_iter: 10,
        rtol: 1e-10,
        max_restarts: 2,
        verbose: true,
        check_true_residual: false,
    };

    let result = gmres(apply_a, &b, &x0, &options).unwrap();
    assert!(result.converged);
}

#[test]
fn test_gmres_no_convergence_exhausts_restarts() {
    // Force gmres to exhaust all restarts without converging.
    // Use max_iter=1 and max_restarts=1 with a harder problem so it can't converge.
    let idx = DynIndex::new_dyn(3);
    let b = make_vector_with_index(vec![1.0, 2.0, 3.0], &idx);
    let x0 = make_vector_with_index(vec![0.0, 0.0, 0.0], &idx);

    let diag = [2.0, 3.0, 4.0];
    let apply_a = move |x: &IdxTensor| scale_vector_f64(x, &diag);

    // Very few iterations and restarts, tight tolerance
    let options = GmresOptions {
        max_iter: 1,
        rtol: 1e-15,
        max_restarts: 1,
        verbose: false,
        check_true_residual: false,
    };

    let result = gmres(apply_a, &b, &x0, &options).unwrap();
    // With max_iter=1 and max_restarts=1, it may or may not converge,
    // but the end-of-restart and final-residual code paths should be hit.
    // The important thing is it runs without error.
    assert!(result.residual_norm >= 0.0);
}

#[test]
fn test_gmres_lucky_breakdown() {
    // For a 1D system, the Krylov subspace is exact after 1 iteration,
    // causing h_{j+1,j} = 0 (lucky breakdown).
    // A = [5], b = [10], x0 = [0] -> solution x = [2]
    let idx = DynIndex::new_dyn(1);
    let b = make_vector_with_index(vec![10.0], &idx);
    let x0 = make_vector_with_index(vec![0.0], &idx);

    let apply_a = |x: &IdxTensor| -> Result<IdxTensor> { scale_vector_f64(x, &[5.0]) };

    let options = GmresOptions {
        max_iter: 10,
        rtol: 1e-10,
        max_restarts: 1,
        verbose: false,
        check_true_residual: false,
    };

    let result = gmres(apply_a, &b, &x0, &options).unwrap();
    assert!(result.converged, "Should converge via lucky breakdown");

    let expected = make_vector_with_index(vec![2.0], &idx);
    let diff = result
        .solution
        .axpby(
            AnyScalar::new_real(1.0),
            &expected,
            AnyScalar::new_real(-1.0),
        )
        .unwrap();
    assert!(diff.norm().unwrap() < 1e-10, "Solution should be [2.0]");
}

#[test]
fn test_gmres_with_truncation_zero_rhs() {
    // Exercise the zero-b early return in gmres_with_truncation (lines 345-350)
    let idx = DynIndex::new_dyn(3);
    let b = make_vector_with_index(vec![0.0, 0.0, 0.0], &idx);
    let x0 = make_vector_with_index(vec![1.0, 2.0, 3.0], &idx);

    let apply_a = |x: &IdxTensor| -> Result<IdxTensor> { Ok(x.clone()) };
    let truncate = |_x: &mut IdxTensor| -> Result<()> { Ok(()) };

    let options = GmresOptions {
        max_iter: 10,
        rtol: 1e-10,
        max_restarts: 1,
        verbose: false,
        check_true_residual: false,
    };

    let result = gmres_with_truncation(apply_a, &b, &x0, &options, truncate).unwrap();
    assert!(result.converged);
    assert_eq!(result.iterations, 0);
}

#[test]
fn test_gmres_with_truncation_already_converged() {
    // Initial guess already satisfies the equation, triggering early return (lines 375-380)
    let idx = DynIndex::new_dyn(3);
    let b = make_vector_with_index(vec![2.0, 6.0, 12.0], &idx);
    let x0 = make_vector_with_index(vec![1.0, 2.0, 3.0], &idx); // Exact solution for diag(2,3,4)

    let diag = [2.0, 3.0, 4.0];
    let apply_a = move |x: &IdxTensor| scale_vector_f64(x, &diag);
    let truncate = |_x: &mut IdxTensor| -> Result<()> { Ok(()) };

    let options = GmresOptions {
        max_iter: 10,
        rtol: 1e-10,
        max_restarts: 1,
        verbose: false,
        check_true_residual: false,
    };

    let result = gmres_with_truncation(apply_a, &b, &x0, &options, truncate).unwrap();
    assert!(result.converged);
    assert_eq!(result.iterations, 0);
}

#[test]
fn test_gmres_with_truncation_verbose() {
    // Exercise verbose output paths in gmres_with_truncation
    // (lines 361, 368-371, 446-457, 463, 467, 503, 517, 522-525)
    let idx = DynIndex::new_dyn(3);
    let b = make_vector_with_index(vec![2.0, 6.0, 12.0], &idx);
    let x0 = make_vector_with_index(vec![0.0, 0.0, 0.0], &idx);

    let diag = [2.0, 3.0, 4.0];
    let apply_a = move |x: &IdxTensor| scale_vector_f64(x, &diag);
    let truncate = |_x: &mut IdxTensor| -> Result<()> { Ok(()) };

    let options = GmresOptions {
        max_iter: 10,
        rtol: 1e-10,
        max_restarts: 2,
        verbose: true,
        check_true_residual: true,
    };

    let result = gmres_with_truncation(apply_a, &b, &x0, &options, truncate).unwrap();
    assert!(result.converged);
}

#[test]
fn test_restart_gmres_stagnation_detection() {
    // Test stagnation detection in restart_gmres_with_truncation.
    // Use a system where the exact solution has irrational-like components
    // that can't be represented after rounding, causing stagnation.
    let idx = DynIndex::new_dyn(3);
    // A = diag(3, 7, 11), b = [1, 1, 1] -> x = [1/3, 1/7, 1/11]
    // These solutions can't be exactly represented after rounding to 1 decimal place.
    let b = make_vector_with_index(vec![1.0, 1.0, 1.0], &idx);

    let diag = [3.0, 7.0, 11.0];
    let apply_a = move |x: &IdxTensor| scale_vector_f64(x, &diag);

    // Truncation that rounds to 1 decimal place - the exact solution [1/3, 1/7, 1/11]
    // gets rounded to [0.3, 0.1, 0.1], preventing convergence below the rounding error.
    let truncate = |x: &mut IdxTensor| -> Result<()> {
        let data = x.to_vec::<f64>()?;
        let new_data: Vec<f64> = data.iter().map(|&v| (v * 10.0).round() / 10.0).collect();
        *x = IdxTensor::from_dense(x.indices.clone(), new_data).unwrap();
        Ok(())
    };

    let options = RestartGmresOptions {
        max_outer_iters: 30,
        rtol: 1e-12,
        inner_max_iter: 5,
        inner_max_restarts: 0,
        min_reduction: Some(0.999),
        inner_rtol: Some(0.1),
        verbose: false,
    };

    let result = restart_gmres_with_truncation(apply_a, &b, None, &options, truncate).unwrap();
    // Stagnation should be detected and converged should be false
    assert!(!result.converged, "Should detect stagnation");
}

#[test]
fn test_restart_gmres_exhausts_outer_iters() {
    // Test the path where restart_gmres exhausts all outer iterations without converging.
    let idx = DynIndex::new_dyn(3);
    let b = make_vector_with_index(vec![2.0, 6.0, 12.0], &idx);

    let diag = [2.0, 3.0, 4.0];
    let apply_a = move |x: &IdxTensor| scale_vector_f64(x, &diag);
    let truncate = |_x: &mut IdxTensor| -> Result<()> { Ok(()) };

    // Very few iterations and extremely tight tolerance to prevent convergence
    let options = RestartGmresOptions {
        max_outer_iters: 1,
        rtol: 1e-100, // impossibly tight
        inner_max_iter: 1,
        inner_max_restarts: 0,
        min_reduction: None,
        inner_rtol: Some(0.5),
        verbose: false,
    };

    let result = restart_gmres_with_truncation(apply_a, &b, None, &options, truncate).unwrap();
    assert!(!result.converged);
    assert_eq!(result.outer_iterations, options.max_outer_iters);
}

#[test]
fn test_restart_gmres_verbose() {
    // Exercise verbose output paths in restart_gmres_with_truncation
    let idx = DynIndex::new_dyn(3);
    let b = make_vector_with_index(vec![2.0, 6.0, 12.0], &idx);

    let diag = [2.0, 3.0, 4.0];
    let apply_a = move |x: &IdxTensor| scale_vector_f64(x, &diag);
    let truncate = |_x: &mut IdxTensor| -> Result<()> { Ok(()) };

    let options = RestartGmresOptions {
        max_outer_iters: 10,
        rtol: 1e-10,
        inner_max_iter: 5,
        inner_max_restarts: 0,
        min_reduction: None,
        inner_rtol: Some(0.1),
        verbose: true,
    };

    let result = restart_gmres_with_truncation(apply_a, &b, None, &options, truncate).unwrap();
    assert!(result.converged);
}

#[test]
fn test_restart_gmres_zero_rhs_with_x0() {
    // Cover the zero-b-with-x0 path in restart_gmres_with_truncation (line 779)
    let idx = DynIndex::new_dyn(3);
    let b = make_vector_with_index(vec![0.0, 0.0, 0.0], &idx);
    let x0 = make_vector_with_index(vec![1.0, 2.0, 3.0], &idx);

    let diag = [2.0, 3.0, 4.0];
    let apply_a = move |x: &IdxTensor| scale_vector_f64(x, &diag);
    let truncate = |_x: &mut IdxTensor| -> Result<()> { Ok(()) };

    let options = RestartGmresOptions {
        max_outer_iters: 5,
        rtol: 1e-10,
        inner_max_iter: 3,
        inner_max_restarts: 0,
        min_reduction: None,
        inner_rtol: None,
        verbose: false,
    };

    let result = restart_gmres_with_truncation(apply_a, &b, Some(&x0), &options, truncate).unwrap();
    assert!(result.converged);
    assert_eq!(result.iterations, 0);
    // The initial guess must not survive a homogeneous solve.
    assert!(result.solution.distance(&b).unwrap() < 1e-12);
}

#[test]
fn test_restart_gmres_stagnation_verbose() {
    // Cover the stagnation verbose output path (lines 847-851)
    let n = 10;
    let idx = DynIndex::new_dyn(n);
    let b_data: Vec<f64> = (1..=n).map(|i| i as f64).collect();
    let b = make_vector_with_index(b_data, &idx);

    let diag: Vec<f64> = (0..n)
        .map(|i| 10.0_f64.powf(i as f64 * 3.0 / (n as f64 - 1.0)))
        .collect();
    let apply_a = move |x: &IdxTensor| scale_vector_f64(x, &diag);

    let truncate = |x: &mut IdxTensor| -> Result<()> {
        let data = x.to_vec::<f64>()?;
        let new_data: Vec<f64> = data.iter().map(|&v| (v * 100.0).round() / 100.0).collect();
        *x = IdxTensor::from_dense(x.indices.clone(), new_data).unwrap();
        Ok(())
    };

    let options = RestartGmresOptions {
        max_outer_iters: 10,
        rtol: 1e-12,
        inner_max_iter: 3,
        inner_max_restarts: 0,
        min_reduction: Some(0.999),
        inner_rtol: Some(0.1),
        verbose: true, // Cover verbose stagnation output
    };

    let result = restart_gmres_with_truncation(apply_a, &b, None, &options, truncate).unwrap();
    assert!(!result.converged);
}

#[test]
fn krylov_capacity_overflow_is_reported_before_allocation() {
    let error = checked_krylov_capacity(usize::MAX, "test").unwrap_err();
    assert!(matches!(
        error.downcast_ref::<KrylovError>(),
        Some(KrylovError::InvalidOptions { solver: "test", .. })
    ));

    let error = projected_matrix_from_columns(&[], usize::MAX, "test").unwrap_err();
    assert!(error.to_string().contains("overflows usize"));

    // 2^62 complex entries fit in usize but not in memory.
    let error = projected_matrix_from_columns(&[], 1 << 31, "test").unwrap_err();
    assert!(matches!(
        error.downcast_ref::<KrylovError>(),
        Some(KrylovError::InvalidOptions { solver: "test", .. })
    ));
}

#[test]
fn gmres_rejects_maximum_iteration_capacity_without_invoking_operator() {
    let vector = PlainVector { data: vec![1.0] };
    let options = GmresOptions {
        max_iter: usize::MAX,
        max_restarts: 1,
        ..GmresOptions::default()
    };
    let called = AtomicUsize::new(0);
    let result = gmres(
        |x: &PlainVector| {
            called.fetch_add(1, Ordering::Relaxed);
            Ok(x.clone())
        },
        &vector,
        &vector,
        &options,
    );
    assert!(matches!(
        result,
        Err(KrylovError::InvalidOptions {
            solver: "gmres",
            ..
        })
    ));
    assert_eq!(called.load(Ordering::Relaxed), 0);
}

#[test]
fn krylov_workspace_too_large_to_allocate_is_an_invalid_options_error() {
    // `max_iter + 1` fits in usize, but no allocator can provide that many
    // entries; every iteration-sized workspace must fail with a typed error.
    let max_iter = usize::MAX - 1;
    let b = PlainVector {
        data: vec![1.0, 2.0],
    };
    let x0 = PlainVector {
        data: vec![0.0, 0.0],
    };
    let apply = |x: &PlainVector| -> Result<PlainVector> {
        Ok(PlainVector {
            data: x.data.iter().map(|v| 2.0 * v).collect(),
        })
    };
    let gmres_options = GmresOptions {
        max_iter,
        max_restarts: 1,
        ..GmresOptions::default()
    };
    let is_invalid_options = |error: &KrylovError, expected: &str| matches!(error, KrylovError::InvalidOptions { solver, .. } if *solver == expected);
    let error = gmres(apply, &b, &x0, &gmres_options).err().unwrap();
    assert!(is_invalid_options(&error, "gmres"), "{error:?}");
    let error = gmres_affine(
        apply,
        &b,
        &x0,
        AnyScalar::new_real(0.5),
        AnyScalar::new_real(1.0),
        &gmres_options,
    )
    .err()
    .unwrap();
    assert!(is_invalid_options(&error, "gmres"), "{error:?}");
    let error = gmres_with_truncation(apply, &b, &x0, &gmres_options, |_| Ok(()))
        .err()
        .unwrap();
    assert!(
        is_invalid_options(&error, "gmres_with_truncation"),
        "{error:?}"
    );
    let error = hermitian_lanczos_lowest_eigenpair(
        apply,
        &b,
        &HermitianLanczosOptions {
            max_iter,
            ..HermitianLanczosOptions::default()
        },
    )
    .err()
    .unwrap();
    assert!(
        is_invalid_options(&error, "hermitian_lanczos_lowest_eigenpair"),
        "{error:?}"
    );
    let error = hermitian_krylov_expm_multiply(
        apply,
        Complex64::new(0.0, -0.1),
        &b,
        &HermitianKrylovExpmOptions {
            max_iter,
            ..HermitianKrylovExpmOptions::default()
        },
    )
    .err()
    .unwrap();
    assert!(
        is_invalid_options(&error, "hermitian_krylov_expm_multiply"),
        "{error:?}"
    );
}

mod gmres_observed;
mod gmres_zero_rhs;
