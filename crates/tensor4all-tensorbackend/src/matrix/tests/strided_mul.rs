//! `mat_mul_strided_rhs_in` must reproduce `mat_mul` on the compacted operand
//! bit for bit: the incremental-QR inverse-adjoint update relies on it to keep
//! SRC results identical while reading `R^{-†}` in place (#696).

use super::*;

fn mat_mul_strided_rhs<T: TensorScalar>(
    a: &Matrix<T>,
    b: &[T],
    b_rows: usize,
    b_cols: usize,
    b_ld: usize,
) -> Result<Matrix<T>> {
    crate::context::with_default_session(|session| {
        Ok(mat_mul_strided_rhs_in(session, a, b, b_rows, b_cols, b_ld))
    })
    .unwrap()
}
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

trait SampleScalar: TensorScalar + Copy + PartialEq + std::fmt::Debug + BlasMul {
    fn sample(rng: &mut StdRng) -> Self;
    fn bits(self) -> (u64, u64);
}

impl SampleScalar for f64 {
    fn sample(rng: &mut StdRng) -> Self {
        rng.random_range(-1.0..1.0)
    }

    fn bits(self) -> (u64, u64) {
        (self.to_bits(), 0)
    }
}

impl SampleScalar for Complex64 {
    fn sample(rng: &mut StdRng) -> Self {
        Complex64::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0))
    }

    fn bits(self) -> (u64, u64) {
        (self.re.to_bits(), self.im.to_bits())
    }
}

fn assert_strided_matches_compact<T: SampleScalar>() {
    let mut rng = StdRng::seed_from_u64(696);
    for &(m, k, n, pad) in &[
        (1, 1, 1, 1),
        (3, 2, 2, 5),
        (3, 17, 17, 1),
        (6, 64, 64, 64),
        (3, 130, 130, 126),
        (9, 257, 257, 255),
        (4, 31, 7, 2),
    ] {
        let a = Matrix::from_col_major_vec(m, k, (0..m * k).map(|_| T::sample(&mut rng)).collect());
        let ld = k + pad;
        // Garbage in the padding rows must never be read.
        let padded = (0..ld * n).map(|_| T::sample(&mut rng)).collect::<Vec<_>>();
        let compact = Matrix::from_col_major_vec(
            k,
            n,
            padded
                .chunks_exact(ld)
                .flat_map(|column| column[..k].iter().copied())
                .collect(),
        );
        let expected = mat_mul(&a, &compact).unwrap();
        let actual = mat_mul_strided_rhs(&a, &padded, k, n, ld).unwrap();
        assert_eq!((actual.nrows(), actual.ncols()), (m, n));
        let expected_bits = expected
            .as_col_major_slice()
            .iter()
            .map(|value| value.bits())
            .collect::<Vec<_>>();
        let actual_bits = actual
            .as_col_major_slice()
            .iter()
            .map(|value| value.bits())
            .collect::<Vec<_>>();
        assert_eq!(
            actual_bits, expected_bits,
            "strided product differs from compact product for m={m} k={k} n={n} ld={ld}"
        );
    }
}

#[test]
fn mat_mul_strided_rhs_matches_compact_product_bitwise_f64() {
    assert_strided_matches_compact::<f64>();
}

#[test]
fn mat_mul_strided_rhs_matches_compact_product_bitwise_c64() {
    assert_strided_matches_compact::<Complex64>();
}

#[test]
fn mat_mul_strided_rhs_rejects_inconsistent_operands() {
    let a = Matrix::from_col_major_vec(2, 2, vec![1.0_f64, 0.0, 0.0, 1.0]);
    let b = vec![1.0_f64; 8];
    let mismatch = mat_mul_strided_rhs(&a, &b, 3, 2, 4).unwrap_err();
    assert!(
        mismatch.to_string().contains("dimensions must agree"),
        "{mismatch}"
    );
    let short_ld = mat_mul_strided_rhs(&a, &b, 2, 2, 1).unwrap_err();
    assert!(
        short_ld.to_string().contains("leading dimension"),
        "{short_ld}"
    );
    let short_buffer = mat_mul_strided_rhs(&a, &b, 2, 3, 4).unwrap_err();
    assert!(
        short_buffer.to_string().contains("buffer holds 8"),
        "{short_buffer}"
    );
    let empty = mat_mul_strided_rhs(&a, &[], 2, 0, 2).unwrap();
    assert_eq!((empty.nrows(), empty.ncols()), (2, 0));
}
