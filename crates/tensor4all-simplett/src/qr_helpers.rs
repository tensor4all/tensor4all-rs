//! Private numerical helpers shared by the canonical and Vidal modules.

use crate::error::{Result, SimpleTensorTrainError};
use crate::traits::TTScalar;
use crate::types::{Tensor3, Tensor3Ops};
use tensor4all_core::Scalar;
use tensor4all_core::{rrlu, RrLUOptions};
use tensor4all_tensorbackend::Matrix;

/// Compute QR decomposition using rank-revealing LU with left-orthogonal output
pub(crate) fn qr_decomp<T: TTScalar + Scalar>(
    matrix: &Matrix<T>,
) -> Result<(Matrix<T>, Matrix<T>)> {
    let options = RrLUOptions {
        max_bond_dim: matrix.ncols().min(matrix.nrows()),
        rel_tol: 0.0, // No truncation
        abs_tol: 0.0,
        left_orthogonal: true,
    };
    let lu =
        rrlu(matrix, Some(options)).map_err(|err| SimpleTensorTrainError::InvalidOperation {
            message: format!("QR decomposition failed: {err}"),
        })?;
    Ok((lu.left(true), lu.right(true)))
}

/// Convert Tensor3 to Matrix with left dimensions flattened
pub(crate) fn tensor3_to_left_matrix<T: TTScalar + Scalar + Default>(
    tensor: &Tensor3<T>,
) -> Matrix<T> {
    let left_dim = tensor.left_dim();
    let site_dim = tensor.site_dim();
    let right_dim = tensor.right_dim();
    let rows = left_dim * site_dim;
    let cols = right_dim;

    let mut mat = Matrix::zeros(rows, cols);
    for l in 0..left_dim {
        for s in 0..site_dim {
            for r in 0..right_dim {
                mat[[l * site_dim + s, r]] = *tensor.get3(l, s, r);
            }
        }
    }
    mat
}

/// Convert Tensor3 to Matrix with right dimensions flattened
pub(crate) fn tensor3_to_right_matrix<T: TTScalar + Scalar + Default>(
    tensor: &Tensor3<T>,
) -> Matrix<T> {
    let left_dim = tensor.left_dim();
    let site_dim = tensor.site_dim();
    let right_dim = tensor.right_dim();
    let rows = left_dim;
    let cols = site_dim * right_dim;

    let mut mat = Matrix::zeros(rows, cols);
    for l in 0..left_dim {
        for s in 0..site_dim {
            for r in 0..right_dim {
                mat[[l, s * right_dim + r]] = *tensor.get3(l, s, r);
            }
        }
    }
    mat
}
