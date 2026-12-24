use tensor4all_core::krylov::{
    hermitian_krylov_expm_multiply, hermitian_lanczos_lowest_eigenpair, HermitianKrylovExpmOptions,
    HermitianLanczosOptions, KrylovError,
};
use tensor4all_core::{
    AnyScalar, DynIndex, TensorErrorType, TensorIndex, TensorVectorSpace, TensorVectorSpaceError,
};
use tensor4all_tensorbackend::{ExecutionContextEntryError, HermitianEigenError};

// A scalar vector keeps vector arithmetic independent of any execution
// context, so only an eigensolve by the backend can reach the refusal path.
#[derive(Clone, Debug)]
struct ScalarVector(f64);

impl TensorErrorType for ScalarVector {
    type Error = TensorVectorSpaceError;
}

impl TensorIndex for ScalarVector {
    type Index = DynIndex;

    fn external_indices(&self) -> Vec<Self::Index> {
        Vec::new()
    }

    fn replaceind(&self, _: &Self::Index, _: &Self::Index) -> Result<Self, Self::Error> {
        Ok(self.clone())
    }

    fn replace_indices(&self, _: &[Self::Index], _: &[Self::Index]) -> Result<Self, Self::Error> {
        Ok(self.clone())
    }
}

impl TensorVectorSpace for ScalarVector {
    fn is_single_precision(&self) -> bool {
        false
    }

    fn is_complex(&self) -> bool {
        false
    }

    fn norm_squared(&self) -> Result<f64, Self::Error> {
        Ok(self.0 * self.0)
    }

    fn axpby(&self, a: AnyScalar, other: &Self, b: AnyScalar) -> Result<Self, Self::Error> {
        Ok(Self(a.real() * self.0 + b.real() * other.0))
    }

    fn scale(&self, scalar: AnyScalar) -> Result<Self, Self::Error> {
        Ok(Self(scalar.real() * self.0))
    }

    fn inner_product(&self, other: &Self) -> Result<AnyScalar, Self::Error> {
        Ok(AnyScalar::new_real(self.0 * other.0))
    }

    fn maxabs(&self) -> Result<f64, Self::Error> {
        Ok(self.0.abs())
    }
}

fn assert_no_context(error: KrylovError, expected_solver: &str) {
    match error {
        KrylovError::Operation { solver, source } => {
            assert_eq!(solver, expected_solver);
            assert!(matches!(
                source.downcast_ref::<HermitianEigenError>(),
                Some(HermitianEigenError::Backend { .. })
            ));
            assert!(source.chain().any(|cause| matches!(
                cause.downcast_ref::<ExecutionContextEntryError>(),
                Some(ExecutionContextEntryError::NoContext)
            )));
        }
        other => panic!("expected a missing-context operation error, got {other:?}"),
    }
}

#[test]
fn hermitian_lanczos_preserves_missing_context_as_an_operation_error() {
    let initial = ScalarVector(1.0);
    let apply = |x: &ScalarVector| Ok(x.clone());
    let lanczos =
        hermitian_lanczos_lowest_eigenpair(apply, &initial, &HermitianLanczosOptions::default())
            .unwrap_err();
    assert_no_context(lanczos, "hermitian_lanczos_lowest_eigenpair");
}

#[test]
fn hermitian_krylov_expm_needs_no_context_for_its_projected_eigenproblem() {
    // The tridiagonal eigensolver is plain host arithmetic. The backend, and
    // with it a context, is needed only if that solver does not converge.
    let result = hermitian_krylov_expm_multiply(
        |x: &ScalarVector| Ok(x.clone()),
        1.0_f64.into(),
        &ScalarVector(1.0),
        &HermitianKrylovExpmOptions::default(),
    )
    .unwrap();
    assert!(result.converged);
    assert!((result.output.0 - std::f64::consts::E).abs() < 1.0e-14);
}
