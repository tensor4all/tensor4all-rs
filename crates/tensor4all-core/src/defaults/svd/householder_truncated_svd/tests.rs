use super::*;

use tensor4all_tensorbackend::{CpuBackend, CpuExecutionContext};

/// A scalar the parity tests build matrices of; every check runs in `Complex64`.
trait TestScalar: TensorScalar + ComplexFloat + Into<Complex64> {
    fn sample(re: f64, im: f64) -> Self;
}

impl TestScalar for f64 {
    fn sample(re: f64, _im: f64) -> Self {
        re
    }
}

impl TestScalar for Complex64 {
    fn sample(re: f64, im: f64) -> Self {
        Complex64::new(re, im)
    }
}

/// Deterministic entries in `[-1, 1)` (splitmix64), so a failure reproduces.
fn sample_matrix<T: TestScalar>(m: usize, n: usize, seed: u64) -> Vec<T> {
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    };
    (0..m * n).map(|_| T::sample(next(), next())).collect()
}

fn context() -> CpuExecutionContext {
    CpuExecutionContext::from_backend(CpuBackend::with_threads(1).expect("1T CPU backend"))
}

fn complex_values<T: TestScalar>(tensor: &Tensor) -> Vec<Complex64> {
    tensor
        .as_slice::<T>()
        .expect("host factor")
        .iter()
        .map(|&value| value.into())
        .collect()
}

/// `U diag(s) V^H` of column-major `u: [m, r]` and `vh: [r, n]`.
fn product(u: &[Complex64], s: &[f64], vh: &[Complex64], m: usize, n: usize) -> Vec<Complex64> {
    let r = s.len();
    let mut out = vec![Complex64::new(0.0, 0.0); m * n];
    for col in 0..n {
        for row in 0..m {
            out[row + m * col] = (0..r)
                .map(|p| u[row + m * p] * s[p] * vh[p + r * col])
                .sum();
        }
    }
    out
}

fn frobenius_distance(a: &[Complex64], b: &[Complex64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).norm_sqr())
        .sum::<f64>()
        .sqrt()
}

/// `‖X^H X - I‖_F` for the column-major `[rows, columns]` matrix `x`.
fn column_isometry_defect(x: &[Complex64], rows: usize, columns: usize) -> f64 {
    let mut defect = 0.0;
    for a in 0..columns {
        for b in 0..columns {
            let gram: Complex64 = (0..rows)
                .map(|i| x[i + rows * a].conj() * x[i + rows * b])
                .sum();
            let identity = if a == b { 1.0 } else { 0.0 };
            defect += (gram - identity).norm_sqr();
        }
    }
    defect.sqrt()
}

/// `‖X X^H - I‖_F` for the column-major `[rows, columns]` matrix `x`.
fn row_isometry_defect(x: &[Complex64], rows: usize, columns: usize) -> f64 {
    let adjoint = adjoint_col_major(x, rows, columns);
    column_isometry_defect(&adjoint, columns, rows)
}

/// The leading `rank` directions of the thin SVD of `matrix`, sorted: the reference the
/// Householder route must reproduce. Returns `(U[:, :rank], s, V^H[:rank, :])`.
fn thin_svd_reference<T: TestScalar>(
    matrix: &Tensor,
    rank: usize,
    engine: &mut dyn Engine,
) -> (Vec<Complex64>, Vec<f64>, Vec<Complex64>)
where
    <T as TensorScalar>::Real: Into<f64>,
{
    let (m, n) = (matrix.shape()[0], matrix.shape()[1]);
    let k = m.min(n);
    let Svd { u, s, vh } = matrix.svd(engine).expect("thin SVD");
    let s: Vec<f64> = s
        .as_slice::<<T as TensorScalar>::Real>()
        .expect("singular values")
        .iter()
        .map(|&value| value.into())
        .collect();
    let sorted = descending_order(&s).unwrap_or_else(|| (0..k).collect());
    let kept = &sorted[..rank];
    let u = gather_columns(&complex_values::<T>(&u), m, kept).expect("U columns");
    let vh = gather_rows(&complex_values::<T>(&vh), k, kept).expect("V^H rows");
    (u, kept.iter().map(|&i| s[i]).collect(), vh)
}

/// The acceptance check of #1830: against the thin SVD and the slice of its leading `rank`
/// directions, the Householder route keeps the same singular values, returns isometric factors,
/// and reproduces the same rank-`rank` approximation; at full rank it reconstructs the operand.
fn assert_parity<T: TestScalar>(m: usize, n: usize, rank: usize)
where
    <T as TensorScalar>::Real: TensorScalar + Into<f64>,
{
    let data = sample_matrix::<T>(m, n, (m * 1000 + n * 10 + rank) as u64);
    let dense: Vec<Complex64> = data.iter().map(|&value| value.into()).collect();
    let norm = frobenius_distance(&dense, &vec![Complex64::new(0.0, 0.0); m * n]);
    let matrix = Tensor::from_vec_col_major(vec![m, n], data).expect("operand");
    let k = m.min(n);
    let case = format!("{m}x{n} {:?} rank {rank}", matrix.dtype());

    let (result, (u_ref, s_ref, vh_ref)) = context()
        .with_concrete_session(|session| {
            let result = householder_truncated_svd(
                TensorRead::from_tensor(&matrix),
                session.engine(),
                |s, width| {
                    assert_eq!(width, k);
                    assert!(s.windows(2).all(|pair| pair[0] >= pair[1]), "unsorted");
                    Ok(rank)
                },
            )
            .expect("Householder truncated SVD");
            let reference = thin_svd_reference::<T>(&matrix, rank, session.engine());
            (result, reference)
        })
        .expect("session");

    // The saving of #1830: the QR is that of the tall side, and no discarded column is multiplied.
    assert_eq!(REFLECTOR_WORK.get(), [m.max(n), k, rank], "{case}");
    assert_eq!(result.u.shape(), &[m, rank], "{case}");
    assert_eq!(result.s.shape(), &[rank], "{case}");
    assert_eq!(result.vh.shape(), &[rank, n], "{case}");
    let s_factor: Vec<f64> = result
        .s
        .as_slice::<<T as TensorScalar>::Real>()
        .expect("S")
        .iter()
        .map(|&value| value.into())
        .collect();
    assert_eq!(s_factor, result.singular_values, "{case}");

    let tolerance = 1e-12 * s_ref[0];
    for (value, reference) in result.singular_values.iter().zip(&s_ref) {
        assert!(
            (value - reference).abs() <= tolerance,
            "{case}: singular value {value} vs {reference}"
        );
    }
    let u = complex_values::<T>(&result.u);
    let vh = complex_values::<T>(&result.vh);
    let u_defect = column_isometry_defect(&u, m, rank);
    let vh_defect = row_isometry_defect(&vh, rank, n);
    assert!(u_defect <= 1e-12, "{case}: ‖UᴴU − I‖_F = {u_defect:e}");
    assert!(vh_defect <= 1e-12, "{case}: ‖V^H V − I‖_F = {vh_defect:e}");

    let approximation = product(&u, &result.singular_values, &vh, m, n);
    let reference = product(&u_ref, &s_ref, &vh_ref, m, n);
    let gap = frobenius_distance(&approximation, &reference);
    assert!(
        gap <= 1e-10 * norm,
        "{case}: rank-{rank} approximations differ by {gap:e}"
    );
    if rank == k {
        let error = frobenius_distance(&approximation, &dense);
        assert!(
            error <= 1e-12 * norm,
            "{case}: reconstruction error {error:e}"
        );
    }
}

/// Tall `m/n` and wide `n/m` in `{2, 4, 8}`, kept fraction `r/k` in `{1/4, 1/2, 1}`.
fn assert_parity_grid<T: TestScalar>()
where
    <T as TensorScalar>::Real: TensorScalar + Into<f64>,
{
    let k = 16;
    for ratio in [2, 4, 8] {
        for rank in [k / 4, k / 2, k] {
            assert_parity::<T>(ratio * k, k, rank);
            assert_parity::<T>(k, ratio * k, rank);
        }
    }
}

#[test]
fn householder_truncated_svd_matches_the_thin_svd_slice_f64() {
    assert_parity_grid::<f64>();
}

#[test]
fn householder_truncated_svd_matches_the_thin_svd_slice_c64() {
    assert_parity_grid::<Complex64>();
}

#[test]
fn householder_truncated_svd_applies_past_the_aspect_ratio_for_f64_and_c64_only() {
    for dtype in [DType::F64, DType::C64] {
        // Short-side floor: min(m, n) < 64 stays on thin SVD even past 11/6.
        for short in [0, 6, 32, 63] {
            assert!(!householder_truncated_svd_applies(2 * short, short, dtype));
            assert!(!householder_truncated_svd_applies(short, 2 * short, dtype));
        }
        assert!(!householder_truncated_svd_applies(0, 128, dtype));
        assert!(!householder_truncated_svd_applies(128, 0, dtype));

        // At min(m, n) = 64: 117/64 <= 11/6 is off, 118/64 > 11/6 and 128/64 = 2 are on.
        assert!(!householder_truncated_svd_applies(117, 64, dtype));
        assert!(!householder_truncated_svd_applies(64, 117, dtype));
        assert!(householder_truncated_svd_applies(118, 64, dtype));
        assert!(householder_truncated_svd_applies(64, 118, dtype));
        assert!(householder_truncated_svd_applies(128, 64, dtype));
        assert!(householder_truncated_svd_applies(64, 128, dtype));
        assert!(!householder_truncated_svd_applies(64, 64, dtype));

        // Exact integer 11/6 boundary above 64: 121/66 == 11/6 is off, 122/66 > 11/6 is on.
        assert!(!householder_truncated_svd_applies(121, 66, dtype));
        assert!(!householder_truncated_svd_applies(66, 121, dtype));
        assert!(householder_truncated_svd_applies(122, 66, dtype));
        assert!(householder_truncated_svd_applies(66, 122, dtype));
    }
    for dtype in [DType::F32, DType::C32] {
        assert!(!householder_truncated_svd_applies(256, 64, dtype));
        assert!(!householder_truncated_svd_applies(64, 256, dtype));
    }
}

#[test]
fn householder_truncated_svd_refuses_a_rank_outside_the_width() {
    let matrix =
        Tensor::from_vec_col_major(vec![12, 4], sample_matrix::<f64>(12, 4, 7)).expect("operand");
    for bad in [0, 5] {
        let error = context()
            .with_concrete_session(|session| {
                householder_truncated_svd(
                    TensorRead::from_tensor(&matrix),
                    session.engine(),
                    |_, _| Ok(bad),
                )
            })
            .expect("session")
            .err()
            .expect("an out-of-range rank is refused");
        assert!(matches!(error, SvdError::ComputationError(_)), "{bad}");
    }
}

#[test]
fn householder_truncated_svd_forwards_the_rank_error() {
    let matrix =
        Tensor::from_vec_col_major(vec![12, 4], sample_matrix::<f64>(12, 4, 8)).expect("operand");
    let error = context()
        .with_concrete_session(|session| {
            householder_truncated_svd(
                TensorRead::from_tensor(&matrix),
                session.engine(),
                |_, _| Err(SvdError::InvalidMaxBondDim),
            )
        })
        .expect("session")
        .err()
        .expect("the rank error is returned");
    assert!(matches!(error, SvdError::InvalidMaxBondDim));
}

#[test]
fn householder_truncated_svd_refuses_other_dtypes_and_ranks() {
    let narrow = Tensor::from_vec_col_major(vec![12, 4], vec![1.0_f32; 48]).expect("operand");
    let vector = Tensor::from_vec_col_major(vec![12], vec![1.0_f64; 12]).expect("operand");
    for operand in [&narrow, &vector] {
        let error = context()
            .with_concrete_session(|session| {
                householder_truncated_svd(
                    TensorRead::from_tensor(operand),
                    session.engine(),
                    |_, k| Ok(k),
                )
            })
            .expect("session")
            .err()
            .expect("the operand is refused");
        assert!(matches!(error, SvdError::ComputationError(_)));
    }
}

#[test]
fn checked_retained_rank_accepts_one_through_k() {
    assert_eq!(checked_retained_rank(1, 3).unwrap(), 1);
    assert_eq!(checked_retained_rank(3, 3).unwrap(), 3);
    assert!(checked_retained_rank(0, 3).is_err());
    assert!(checked_retained_rank(4, 3).is_err());
    assert_eq!(checked_retained_rank(0, 0).unwrap(), 0);
}

/// #1028 without a backend: the SVD of a `3 x 2` matrix with its directions in increasing order. The
/// larger value and its own vectors come first, at full rank and truncated.
#[test]
fn keep_leading_directions_sorts_an_unsorted_svd() {
    let i = Complex64::new(0.0, 1.0);
    let one = Complex64::new(1.0, 0.0);
    let zero = Complex64::new(0.0, 0.0);
    // Column-major: `U = [e_1, i e_0]`, `S = (2, 5)`, `V^H = [e_1; -i e_0]`.
    let u = || Tensor::from_vec_col_major([3, 2], vec![zero, one, zero, i, zero, zero]).unwrap();
    let s = || Tensor::from_vec_col_major([2], vec![2.0_f64, 5.0]).unwrap();
    let vh = || Tensor::from_vec_col_major([2, 2], vec![zero, -i, one, zero]).unwrap();

    let seen = std::cell::RefCell::new(Vec::new());
    let keep = |rank| {
        keep_leading_directions::<Complex64>(u(), s(), vh(), |values, width| {
            seen.borrow_mut().push((values.to_vec(), width));
            Ok(rank)
        })
        .unwrap()
    };
    let full = keep(2);
    assert_eq!(full.u, [i, zero, zero, zero, one, zero]);
    assert_eq!(full.s, [5.0, 2.0]);
    assert_eq!(full.singular_values, [5.0, 2.0]);
    assert_eq!(full.vh, [-i, zero, zero, one]);

    let truncated = keep(1);
    assert_eq!(truncated.u, [i, zero, zero]);
    assert_eq!(truncated.s, [5.0]);
    assert_eq!(truncated.singular_values, [5.0]);
    assert_eq!(truncated.vh, [-i, zero]);
    assert_eq!(seen.into_inner(), vec![(vec![5.0, 2.0], 2); 2]);
}

/// The reorder of an unsorted spectrum reaches the factors through these two gathers.
#[test]
fn gathers_follow_a_permutation_and_refuse_out_of_bounds_indices() {
    // Column-major [3, 2]: rows (0, 1, 2) = (1 4), (2 5), (3 6).
    let values = [1, 2, 3, 4, 5, 6];
    assert_eq!(
        gather_columns(&values, 3, &[1, 0]).unwrap(),
        [4, 5, 6, 1, 2, 3]
    );
    assert_eq!(gather_columns(&values, 3, &[1]).unwrap(), [4, 5, 6]);
    assert!(gather_columns(&values, 3, &[2]).is_err());
    assert_eq!(gather_rows(&values, 3, &[2, 0]).unwrap(), [3, 1, 6, 4]);
    assert_eq!(gather_rows(&values, 3, &[1]).unwrap(), [2, 5]);
    assert!(gather_rows(&values, 3, &[3]).is_err());
    assert!(gather_rows(&values[..5], 3, &[0]).is_err());
}

#[test]
fn keep_leading_directions_refuses_non_matrix_or_mismatched_factor_shapes() {
    let u_vec = Tensor::from_vec_col_major([6], vec![1.0_f64; 6]).unwrap();
    let u_ok = || Tensor::from_vec_col_major([3, 2], vec![1.0_f64; 6]).unwrap();
    let s_mat = Tensor::from_vec_col_major([2, 1], vec![2.0_f64, 1.0]).unwrap();
    let s_ok = || Tensor::from_vec_col_major([2], vec![2.0_f64, 1.0]).unwrap();
    let vh_vec = Tensor::from_vec_col_major([4], vec![1.0_f64; 4]).unwrap();
    let vh_mismatch = Tensor::from_vec_col_major([3, 2], vec![1.0_f64; 6]).unwrap();
    let vh_ok = || Tensor::from_vec_col_major([2, 2], vec![1.0_f64; 4]).unwrap();

    for (u, s, vh) in [
        (u_vec, s_ok(), vh_ok()),
        (u_ok(), s_mat, vh_ok()),
        (u_ok(), s_ok(), vh_vec),
        (u_ok(), s_ok(), vh_mismatch),
    ] {
        let copy_err = copy_leading_directions::<f64>(&u, &s, &vh, |_, k| Ok(k))
            .err()
            .expect("invalid factor shapes must fail on borrowed route");
        assert!(
            matches!(copy_err, SvdError::ComputationError(_)),
            "{copy_err:?}"
        );
        let err = keep_leading_directions::<f64>(u, s, vh, |_, k| Ok(k))
            .err()
            .expect("invalid factor shapes must fail");
        assert!(matches!(err, SvdError::ComputationError(_)), "{err:?}");
    }
}

#[test]
fn copy_leading_directions_matches_owned_on_ordered_and_unsorted_spectra() {
    let u_ord =
        || Tensor::from_vec_col_major([3, 2], vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let s_ord = || Tensor::from_vec_col_major([2], vec![5.0_f64, 2.0]).unwrap();
    let vh_ord =
        || Tensor::from_vec_col_major([2, 3], vec![7.0_f64, 8.0, 9.0, 10.0, 11.0, 12.0]).unwrap();

    for rank in [1, 2] {
        let (u, s, vh) = (u_ord(), s_ord(), vh_ord());
        let copied = copy_leading_directions::<f64>(&u, &s, &vh, |_, _| Ok(rank)).unwrap();
        let owned = keep_leading_directions::<f64>(u, s, vh, |_, _| Ok(rank)).unwrap();
        assert_eq!(copied.u, owned.u);
        assert_eq!(copied.vh, owned.vh);
        assert_eq!(copied.singular_values, owned.singular_values);
    }

    let u_unsorted =
        || Tensor::from_vec_col_major([3, 2], vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let s_unsorted = || Tensor::from_vec_col_major([2], vec![2.0_f64, 5.0]).unwrap();
    let vh_unsorted =
        || Tensor::from_vec_col_major([2, 3], vec![7.0_f64, 8.0, 9.0, 10.0, 11.0, 12.0]).unwrap();
    for rank in [1, 2] {
        let (u, s, vh) = (u_unsorted(), s_unsorted(), vh_unsorted());
        let copied = copy_leading_directions::<f64>(&u, &s, &vh, |_, _| Ok(rank)).unwrap();
        let owned = keep_leading_directions::<f64>(u, s, vh, |_, _| Ok(rank)).unwrap();
        assert_eq!(copied.u, owned.u);
        assert_eq!(copied.vh, owned.vh);
        assert_eq!(copied.singular_values, owned.singular_values);
    }
}

#[test]
fn adjoint_col_major_conjugates_and_transposes() {
    // Cover rectangular, row/column vector, and larger shapes.
    for (rows, cols) in [(2, 3), (1, 5), (5, 1), (67, 71)] {
        let values: Vec<Complex64> = (0..rows * cols)
            .map(|i| Complex64::new(i as f64, -(i as f64) - 1.0))
            .collect();
        let adjoint = adjoint_col_major(&values, rows, cols);
        for row in 0..rows {
            for col in 0..cols {
                assert_eq!(adjoint[col + cols * row], values[row + rows * col].conj());
            }
        }
    }
}
