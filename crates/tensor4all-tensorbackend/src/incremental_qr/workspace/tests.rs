use super::GrowthMatrix;
use crate::matrix::Matrix;

#[test]
fn growth_matrix_adopts_a_compact_matrix_without_padding() {
    let matrix = Matrix::from_col_major_vec(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]);
    let growth = GrowthMatrix::from_matrix(matrix);
    assert_eq!((growth.nrows(), growth.ncols(), growth.ld()), (2, 2, 2));
    assert_eq!(growth.as_padded_slice(), &[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(
        growth.to_matrix().as_col_major_slice(),
        &[1.0, 2.0, 3.0, 4.0]
    );
}

#[test]
fn growth_matrix_relayouts_geometrically_and_reads_new_rows_as_zero() {
    let mut growth = GrowthMatrix::from_matrix(Matrix::from_col_major_vec(
        2,
        2,
        vec![1.0_f64, 2.0, 3.0, 4.0],
    ));

    // Outgrowing ld=2 by one row doubles the leading dimension.
    growth.grow_rows(3).unwrap();
    assert_eq!((growth.nrows(), growth.ncols(), growth.ld()), (3, 2, 4));
    assert_eq!(
        growth.to_matrix().as_col_major_slice(),
        &[1.0, 2.0, 0.0, 3.0, 4.0, 0.0]
    );

    let column = growth.push_zero_columns(1).unwrap();
    assert_eq!(column, 2);
    for row in 0..3 {
        growth.set(row, column, 10.0 + row as f64);
    }

    // Growing within the spare rows does not relayout; old columns gain zeros.
    growth.grow_rows(4).unwrap();
    assert_eq!(growth.ld(), 4);
    assert_eq!(growth.get(3, 0), 0.0);
    assert_eq!(growth.get(3, 2), 0.0);
    growth.set(3, 2, 13.0);
    assert_eq!(
        growth.to_matrix().as_col_major_slice(),
        &[1.0, 2.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0, 10.0, 11.0, 12.0, 13.0]
    );

    // A jump beyond twice the leading dimension sizes ld to the request.
    growth.grow_rows(9).unwrap();
    assert_eq!((growth.nrows(), growth.ld()), (9, 9));
    let compact = growth.to_matrix();
    assert_eq!((compact.nrows(), compact.ncols()), (9, 3));
    assert_eq!(compact[[3, 2]], 13.0);
    assert_eq!(compact[[8, 1]], 0.0);
}

#[test]
fn growth_matrix_rejects_overflowing_shapes() {
    let mut growth = GrowthMatrix::from_matrix(Matrix::from_col_major_vec(1, 1, vec![1.0_f64]));
    let error = growth.push_zero_columns(usize::MAX).unwrap_err();
    assert!(
        error.to_string().contains("column count overflows"),
        "{error}"
    );
    let error = growth.grow_rows(usize::MAX).unwrap_err();
    assert!(error.to_string().contains("allocation failed"), "{error}");
    growth.push_zero_columns(1).unwrap();
    let error = growth.grow_rows(usize::MAX / 2 + 1).unwrap_err();
    assert!(error.to_string().contains("size overflows"), "{error}");
    let error = growth.push_zero_columns(usize::MAX / 2).unwrap_err();
    assert!(error.to_string().contains("allocation failed"), "{error}");
}
