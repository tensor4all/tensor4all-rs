//! Accuracy of `hermitian_krylov_expm_multiply` against exact or dense results,
//! for steps whose Krylov residual is large only in the interior of the step.
use super::block_orth::{dense_reference_expm_c64, random_hermitian_c64, random_symmetric_f64};
use super::*;
use crate::index_like::IndexLike;
use crate::TensorContractionLike;

/// A dense Hermitian operator on one index, applied by contraction.
struct DenseOperator {
    matrix: IdxTensor,
    input: DynIndex,
    output: DynIndex,
    reference: Vec<Complex64>,
}

impl DenseOperator {
    fn new_f64(n: usize, data: Vec<f64>) -> Self {
        let (input, output) = (DynIndex::new_dyn(n), DynIndex::new_dyn(n));
        let reference = data.iter().map(|&x| Complex64::new(x, 0.0)).collect();
        let matrix = IdxTensor::from_dense(vec![output.clone(), input.clone()], data).unwrap();
        Self {
            matrix,
            input,
            output,
            reference,
        }
    }

    fn new_c64(n: usize, data: Vec<Complex64>) -> Self {
        let (input, output) = (DynIndex::new_dyn(n), DynIndex::new_dyn(n));
        let matrix =
            IdxTensor::from_dense(vec![output.clone(), input.clone()], data.clone()).unwrap();
        Self {
            matrix,
            input,
            output,
            reference: data,
        }
    }

    fn evolve(
        &self,
        exponent: Complex64,
        initial: &IdxTensor,
        options: &HermitianKrylovExpmOptions,
    ) -> std::result::Result<HermitianKrylovExpmResult<IdxTensor>, KrylovError> {
        hermitian_krylov_expm_multiply(
            |x: &IdxTensor| {
                Ok(self
                    .matrix
                    .contract_pair(x)?
                    .replaceind(&self.output, &self.input)?)
            },
            exponent,
            initial,
            options,
        )
    }

    /// L2 error of `actual` against the dense exponential, and the dense norm.
    fn l2_error(&self, exponent: Complex64, initial: &IdxTensor, actual: &IdxTensor) -> (f64, f64) {
        let expected = dense_reference_expm_c64(
            &self.reference,
            self.input.dim(),
            exponent,
            &to_c64(initial),
        );
        let expected = make_vector_c64(expected, &self.input);
        let actual = make_vector_c64(to_c64(actual), &self.input);
        (
            actual.sub(&expected).unwrap().norm().unwrap(),
            expected.norm().unwrap(),
        )
    }
}

fn to_c64(x: &IdxTensor) -> Vec<Complex64> {
    if x.is_complex() {
        x.to_vec::<Complex64>().unwrap()
    } else {
        let data = x.to_vec::<f64>().unwrap();
        data.into_iter().map(|v| Complex64::new(v, 0.0)).collect()
    }
}

/// First column of `exp([[-d, b], [b, 0]])`, with every exponential evaluated
/// at a non-positive or small argument so that a large `d` does not overflow.
fn damped_two_level_first_column(d: f64, b: f64) -> [f64; 2] {
    let s = (0.25 * d * d + b * b).sqrt();
    // The eigenvalues are upper = b^2 / (d/2 + s) and lower = -(d/2 + s).
    let upper = (b * b / (0.5 * d + s)).exp();
    let lower = (-(0.5 * d + s)).exp();
    [
        0.5 * (upper + lower) - 0.25 * d / s * (upper - lower),
        0.5 * b / s * (upper - lower),
    ]
}

#[test]
fn strongly_damped_first_vector_is_not_reported_converged_early() {
    // The first Krylov vector decays as exp(-d s), so the residual at the end
    // of the step underflows although weight b/d has moved to the other level.
    for (d, b) in [(40.0, 1.0), (400.0, 1.0), (4.0e5, 1.0), (4.0e5, 1.0e2)] {
        let operator = DenseOperator::new_f64(2, vec![-d, b, b, 0.0]);
        let expected = damped_two_level_first_column(d, b);
        for complex in [false, true] {
            let initial = if complex {
                make_vector_c64(
                    vec![Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
                    &operator.input,
                )
            } else {
                make_vector_with_index(vec![1.0, 0.0], &operator.input)
            };
            let result = operator
                .evolve(Complex64::new(1.0, 0.0), &initial, &Default::default())
                .unwrap();
            let actual = to_c64(&result.output);
            let error = actual
                .iter()
                .zip(expected)
                .map(|(a, e)| (a - e).norm())
                .fold(0.0, f64::max);
            assert!(
                error <= 1.0e-12,
                "d={d:e} b={b:e} complex={complex}: output={actual:?}, expected={expected:?}, \
                 matvecs={}, estimate={:e}",
                result.matvecs,
                result.error_estimate
            );
        }
    }
}

#[test]
fn diffusion_of_a_point_source_matches_the_separable_solution() {
    // Dirichlet Laplacian on an n x n grid; exp(t L) factorizes over the axes.
    let n = 16usize;
    let time = 20.0;
    let source = 5usize;
    let indices = vec![DynIndex::new_dyn(n), DynIndex::new_dyn(n)];
    let mut data = vec![0.0; n * n];
    data[source + n * source] = 1.0;
    let initial = IdxTensor::from_dense(indices.clone(), data).unwrap();
    let laplacian = |x: &IdxTensor| -> Result<IdxTensor> {
        let x = x.to_vec::<f64>()?;
        let at = |i: usize, j: usize| if i < n && j < n { x[i + n * j] } else { 0.0 };
        let data = (0..n * n)
            .map(|p| {
                let (i, j) = (p % n, p / n);
                at(i.wrapping_sub(1), j) + at(i + 1, j) + at(i, j.wrapping_sub(1)) + at(i, j + 1)
                    - 4.0 * at(i, j)
            })
            .collect();
        Ok(IdxTensor::from_dense(indices.clone(), data)?)
    };
    let axis: Vec<f64> = (0..n)
        .map(|i| {
            let step = std::f64::consts::PI / (n + 1) as f64;
            (1..=n)
                .map(|m| {
                    let q = step * m as f64;
                    2.0 / (n + 1) as f64
                        * (q * (i + 1) as f64).sin()
                        * (q * (source + 1) as f64).sin()
                        * (time * (2.0 * q.cos() - 2.0)).exp()
                })
                .sum()
        })
        .collect();
    let expected = (0..n * n).map(|p| axis[p % n] * axis[p / n]).collect();
    let expected = IdxTensor::from_dense(indices.clone(), expected).unwrap();

    for tol in [1.0e-4, 1.0e-8, 1.0e-12] {
        let result = hermitian_krylov_expm_multiply(
            laplacian,
            Complex64::new(time, 0.0),
            &initial,
            &HermitianKrylovExpmOptions {
                tol,
                ..Default::default()
            },
        )
        .unwrap();
        let error = result.output.sub(&expected).unwrap().norm().unwrap();
        let bound = result.time_splits as f64 * tol + 1.0e-13;
        assert!(
            error <= bound,
            "tol={tol:e}: L2 error {error:e} exceeds {bound:e} (exact norm {:e}, matvecs={}, \
             splits={}, estimate={:e})",
            expected.norm().unwrap(),
            result.matvecs,
            result.time_splits,
            result.error_estimate
        );
    }
}

#[test]
fn error_estimate_is_a_tight_bound_for_every_kind_of_exponent() {
    let n = 24usize;
    let real = DenseOperator::new_f64(n, random_symmetric_f64(n, 311));
    let complex = DenseOperator::new_c64(n, random_hermitian_c64(n, 312));
    let real_initial = make_vector_with_index(
        (0..n).map(|i| (1.0 + i as f64).sin()).collect(),
        &real.input,
    );
    let complex_initial = make_vector_c64(
        (0..n)
            .map(|i| Complex64::new((1.0 + i as f64).sin(), (2.0 * i as f64).cos()))
            .collect(),
        &complex.input,
    );
    for (operator, initial) in [(&real, &real_initial), (&complex, &complex_initial)] {
        for exponent in [
            Complex64::new(1.0, 0.0),
            Complex64::new(-1.0, 0.0),
            Complex64::new(0.0, 1.5),
            Complex64::new(0.0, -1.5),
            Complex64::new(0.8, -1.1),
            Complex64::new(-0.8, 1.1),
        ] {
            for tol in [1.0e-2, 1.0e-5, 1.0e-8] {
                let options = HermitianKrylovExpmOptions {
                    tol,
                    max_time_splits: 1,
                    ..Default::default()
                };
                let result = operator.evolve(exponent, initial, &options).unwrap();
                let (error, scale) = operator.l2_error(exponent, initial, &result.output);
                assert!(result.iterations < n, "the basis must not span the space");
                assert!(
                    error <= result.error_estimate + 1.0e-13 * scale.max(1.0),
                    "exponent={exponent} tol={tol:e} complex={}: error {error:e} exceeds \
                     estimate {:e}",
                    initial.is_complex(),
                    result.error_estimate
                );
                assert!(
                    result.error_estimate <= 4.0 * error + 1.0e-13 * scale.max(1.0),
                    "exponent={exponent} tol={tol:e} complex={}: estimate {:e} is far above \
                     the error {error:e} and wastes operator applications",
                    initial.is_complex(),
                    result.error_estimate
                );
            }
        }
    }
}

#[test]
fn huge_steps_are_accurate_or_refused() {
    let vector = |operator: &DenseOperator| make_vector_with_index(vec![1.0, 0.0], &operator.input);
    // Strong damping: exp(A)e_1 is still O(b/d) and must be resolved.
    let damped = DenseOperator::new_f64(2, vec![-1.0, 1.0e-3, 1.0e-3, 0.0]);
    let result = damped
        .evolve(
            Complex64::new(1.0e4, 0.0),
            &vector(&damped),
            &Default::default(),
        )
        .unwrap();
    let expected = damped_two_level_first_column(1.0e4, 10.0);
    let actual = result.output.to_vec::<f64>().unwrap();
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() <= 1.0e-12, "{actual:?} vs {expected:?}");
    }

    // Growth, coupling or a step beyond the f64 range must end in an error.
    for (matrix, exponent) in [
        (vec![1.0, 0.0, 0.0, 1.0], Complex64::new(1.0e4, 0.0)),
        (vec![1.0, 1.0, 1.0, 0.0], Complex64::new(1.0e4, 0.0)),
        (
            vec![0.0, 1.0e200, 1.0e200, 0.0],
            Complex64::new(0.0, 1.0e200),
        ),
        (vec![-1.0, 1.0, 1.0, 0.0], Complex64::new(1.0e308, 1.0e308)),
    ] {
        let operator = DenseOperator::new_f64(2, matrix.clone());
        let outcome = operator.evolve(exponent, &vector(&operator), &Default::default());
        match outcome {
            Err(KrylovError::Operation { source, .. }) => {
                assert!(source.to_string().contains("did not converge"), "{source}")
            }
            other => {
                panic!("matrix={matrix:?} exponent={exponent}: expected an error, got {other:?}")
            }
        }
    }
}
