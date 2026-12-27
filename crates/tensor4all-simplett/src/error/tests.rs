use std::error::Error;

use tensor4all_core::MatrixCIError;

use super::{checked_link_right_site, checked_site_index, SimpleTensorTrainError};
use crate::CompressionMethod;

#[test]
fn variant_displays_are_stable() {
    let cases = [
        (
            SimpleTensorTrainError::DimensionMismatch { site: 2 },
            "Dimension mismatch: tensor at site 2 has incompatible dimensions",
        ),
        (
            SimpleTensorTrainError::IndexOutOfBounds {
                site: 3,
                index: 5,
                max: 4,
            },
            "Index out of bounds: index 5 at site 3 (max: 4)",
        ),
        (
            SimpleTensorTrainError::IndexLengthMismatch {
                expected: 4,
                got: 2,
            },
            "Index set length mismatch: expected 4, got 2",
        ),
        (SimpleTensorTrainError::Empty, "Tensor train is empty"),
        (
            SimpleTensorTrainError::DataLengthMismatch {
                expected: 12,
                got: 8,
            },
            "Tensor data length mismatch: expected 12 elements, got 8",
        ),
        (
            SimpleTensorTrainError::InvalidOperation {
                message: "bad step".to_string(),
            },
            "Invalid operation: bad step",
        ),
        (
            SimpleTensorTrainError::UnsupportedCompressionMethod {
                method: CompressionMethod::LU,
            },
            "session compression does not support LU; use CompressionMethod::SVD",
        ),
        (
            SimpleTensorTrainError::UnsupportedCompressionMethod {
                method: CompressionMethod::CI,
            },
            "session compression does not support CI; use CompressionMethod::SVD",
        ),
    ];

    for (err, expected) in cases {
        assert_eq!(err.to_string(), expected);
        assert!(err.source().is_none());
    }
}

#[test]
fn matrix_ci_error_preserves_message_and_source() {
    let inner = MatrixCIError::DuplicatePivotRow { row: 1 };
    let err = SimpleTensorTrainError::from(inner);
    assert_eq!(
        err.to_string(),
        "Matrix CI error: Cannot add pivot: row 1 already has a pivot"
    );

    let source = err.source().expect("MatrixCI variant should expose source");
    assert!(source.downcast_ref::<MatrixCIError>().is_some());
    assert_eq!(
        source.to_string(),
        "Cannot add pivot: row 1 already has a pivot"
    );
}

#[test]
fn checked_site_index_accepts_valid_and_rejects_out_of_bounds() {
    assert_eq!(checked_site_index(0, 1).unwrap(), 0);
    assert_eq!(checked_site_index(0, 3).unwrap(), 0);
    assert_eq!(checked_site_index(2, 3).unwrap(), 2);

    let cases = [(0, 0), (2, 2), (5, 2), (usize::MAX, 2)];
    for (i, len) in cases {
        let err = checked_site_index(i, len).unwrap_err();
        assert!(matches!(
            err,
            SimpleTensorTrainError::IndexOutOfBounds {
                site,
                index,
                max,
            } if site == i && index == i && max == len
        ));
        assert_eq!(
            err.to_string(),
            format!("Index out of bounds: index {i} at site {i} (max: {len})")
        );
    }
}

#[test]
fn checked_link_right_site_accepts_valid_and_rejects_out_of_bounds() {
    assert_eq!(checked_link_right_site(0, 2).unwrap(), 1);
    assert_eq!(checked_link_right_site(1, 3).unwrap(), 2);

    let cases = [(0, 0), (0, 1), (1, 2), (4, 2), (usize::MAX, 2)];
    for (i, len) in cases {
        let err = checked_link_right_site(i, len).unwrap_err();
        assert!(matches!(
            err,
            SimpleTensorTrainError::IndexOutOfBounds {
                site,
                index,
                max,
            } if site == i && index == i && max == len
        ));
        assert_eq!(
            err.to_string(),
            format!("Index out of bounds: index {i} at site {i} (max: {len})")
        );
    }
}
