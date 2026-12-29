use super::*;
use crate::index::DefaultIndex as Index;
use crate::unfold_split;
use crate::TensorContractionLike;
use num_complex::Complex64;
use tensor4all_tensorbackend::native_tensor_primal_to_dense_col_major;

#[test]
fn compute_retained_rows_qr_from_dense_truncates_and_keeps_one() {
    let retained =
        compute_retained_rows_qr_from_dense(&[3.0, 0.0, 1.0, 1.0e-14], 2, 2, 1.0e-10).unwrap();
    assert_eq!(retained, vec![0]);

    let retained_zero =
        compute_retained_rows_qr_from_dense(&[0.0, 0.0, 0.0, 0.0], 2, 2, 1.0).unwrap();
    assert_eq!(retained_zero, vec![0]);
}

#[test]
fn compute_retained_rows_qr_from_dense_handles_empty_and_complex_dense() {
    assert_eq!(
        compute_retained_rows_qr_from_dense::<Complex64>(&[], 0, 2, 1.0e-12).unwrap(),
        vec![0]
    );

    assert_eq!(
        compute_retained_rows_qr_from_dense(
            &[
                Complex64::new(2.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(1.0e-14, 0.0),
            ],
            2,
            2,
            1.0e-10,
        )
        .unwrap(),
        vec![0]
    );
}

#[test]
fn unfold_split_preserves_column_major_linearization_with_unit_dims() {
    let i1 = Index::new_dyn(1);
    let i2 = Index::new_dyn(2);
    let i3 = Index::new_dyn(2);
    let tensor = IdxTensor::from_dense(
        vec![i1.clone(), i2.clone(), i3.clone()],
        vec![1.0, 2.0, 3.0, 4.0],
    )
    .unwrap();

    let (matrix, _, m, n, _, _) = unfold_split(&tensor, &[i2, i3]).unwrap();
    assert_eq!((m, n), (4, 1));
    assert_eq!(
        native_tensor_primal_to_dense_col_major::<f64>(&matrix).unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
}

#[test]
fn set_default_qr_rtol_rejects_invalid_values() {
    let original = default_qr_rtol();
    assert!(set_default_qr_rtol(f64::NAN).is_err());
    assert!(set_default_qr_rtol(-1.0).is_err());
    set_default_qr_rtol(original).unwrap();
}

#[test]
fn qr_options_report_rtol_and_default_roundtrips() {
    let original = default_qr_rtol();
    let options = QrOptions::new().with_rtol(1.0e-7);
    assert_eq!(options.rtol, Some(1.0e-7));
    assert_eq!(QrOptions::new().rtol, None);

    set_default_qr_rtol(1.0e-9).unwrap();
    assert_eq!(default_qr_rtol(), 1.0e-9);
    set_default_qr_rtol(original).unwrap();
}

#[test]
fn qr_with_invalid_rtol_is_rejected_before_linalg() {
    let i = Index::new_dyn(2);
    let j = Index::new_dyn(2);
    let tensor = IdxTensor::from_dense(vec![i.clone(), j.clone()], vec![0.0; 4]).unwrap();

    let nan = qr_with::<f64>(
        &tensor,
        std::slice::from_ref(&i),
        &QrOptions::new().with_rtol(f64::NAN),
    );
    assert!(matches!(nan, Err(QrError::InvalidRtol(v)) if v.is_nan()));

    let negative = qr_with::<f64>(
        &tensor,
        std::slice::from_ref(&i),
        &QrOptions::new().with_rtol(-1.0),
    );
    assert!(matches!(negative, Err(QrError::InvalidRtol(v)) if v == -1.0));
}

#[test]
fn qr_with_native_truncation_reduces_bond_dimension() {
    let i = Index::new_dyn(2);
    let j = Index::new_dyn(2);
    let mut data = vec![0.0; 4];
    data[0] = 1.0;
    data[3] = 1.0e-14;
    let tensor = IdxTensor::from_dense(vec![i.clone(), j.clone()], data).unwrap();

    let (q, r) = qr_with::<f64>(
        &tensor,
        std::slice::from_ref(&i),
        &QrOptions::new().with_rtol(1.0e-10),
    )
    .unwrap();
    assert_eq!(q.dims(), vec![2, 1]);
    assert_eq!(r.dims(), vec![1, 2]);
}

#[test]
fn qr_with_complex_fallback_truncation_reduces_bond_dimension() {
    let i = Index::new_dyn(2);
    let j = Index::new_dyn(2);
    let mut data = vec![Complex64::new(0.0, 0.0); 4];
    data[0] = Complex64::new(1.0, 0.0);
    data[3] = Complex64::new(1.0e-14, 0.0);
    let tensor = IdxTensor::from_dense(vec![i.clone(), j.clone()], data).unwrap();

    let (q, r) = qr_with::<Complex64>(
        &tensor,
        std::slice::from_ref(&i),
        &QrOptions::new().with_rtol(1.0e-10),
    )
    .unwrap();
    assert_eq!(q.dims(), vec![2, 1]);
    assert_eq!(r.dims(), vec![1, 2]);
}

/// Helper: build an upper-triangular dense buffer for low-level QR tests.
fn make_upper_triangular(nrows: usize, ncols: usize, entries: &[(usize, usize, f64)]) -> Vec<f64> {
    let mut data = vec![0.0; nrows * ncols];
    for &(i, j, value) in entries {
        data[i + j * nrows] = value;
    }
    data
}

fn retained_rank_from_f64(data: Vec<f64>, k: usize, n: usize, rtol: f64) -> usize {
    compute_retained_rows_qr_from_dense(&data, k, n, rtol)
        .expect("row-norm retained-rank helper should accept dense column-major f64 buffers")
        .len()
}

fn retained_rank_from_c64(data: Vec<Complex64>, k: usize, n: usize, rtol: f64) -> usize {
    compute_retained_rows_qr_from_dense(&data, k, n, rtol)
        .expect("row-norm retained-rank helper should accept dense column-major c64 buffers")
        .len()
}

#[test]
fn test_retained_rank_zero_diagonal_nonzero_offdiag() {
    // 3×4 R with zero diagonal at row 1 but nonzero off-diag
    // R = [[10, 1, 1, 1],
    //      [ 0, 0, 5, 5],   ← diagonal=0, but row norm = sqrt(50) ≈ 7.07
    //      [ 0, 0, 0, 1]]
    let r = make_upper_triangular(
        3,
        4,
        &[
            (0, 0, 10.0),
            (0, 1, 1.0),
            (0, 2, 1.0),
            (0, 3, 1.0),
            (1, 2, 5.0),
            (1, 3, 5.0),
            (2, 3, 1.0),
        ],
    );
    // rtol=1e-15: all rows should be retained
    assert_eq!(retained_rank_from_f64(r, 3, 4, 1e-15), 3);
}

#[test]
fn test_retained_rank_all_zero_rows() {
    // R with only row 0 non-zero
    let r = make_upper_triangular(3, 3, &[(0, 0, 5.0), (0, 1, 3.0), (0, 2, 1.0)]);
    assert_eq!(retained_rank_from_f64(r, 3, 3, 1e-15), 1);
}

#[test]
fn test_retained_rank_full_rank() {
    // Fully non-degenerate upper triangular
    let r = make_upper_triangular(
        3,
        3,
        &[
            (0, 0, 10.0),
            (0, 1, 1.0),
            (0, 2, 1.0),
            (1, 1, 8.0),
            (1, 2, 1.0),
            (2, 2, 6.0),
        ],
    );
    assert_eq!(retained_rank_from_f64(r, 3, 3, 1e-15), 3);
}

#[test]
fn test_retained_rank_rtol_truncation() {
    let r = make_upper_triangular(
        3,
        3,
        &[
            (0, 0, 10.0),
            (0, 1, 0.5),
            (0, 2, 0.1),
            (1, 1, 0.01),
            (2, 2, 0.001),
        ],
    );
    assert_eq!(retained_rank_from_f64(r.clone(), 3, 3, 0.01), 1);
    assert_eq!(retained_rank_from_f64(r, 3, 3, 1e-4), 2);
}

#[test]
fn test_retained_rank_zero_matrix() {
    let r = vec![0.0; 9];
    assert_eq!(retained_rank_from_f64(r, 3, 3, 1e-15), 1);
}

#[test]
fn test_retained_rank_complex() {
    use num_complex::Complex64;
    let r = vec![
        Complex64::new(5.0, 3.0),
        Complex64::new(1.0, 0.0),
        Complex64::new(0.0, 1.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(3.0, 4.0),
    ];
    // Row 1 has zero diagonal but norm = 5.0, should NOT be truncated
    assert_eq!(retained_rank_from_c64(r, 2, 3, 1e-15), 2);
}

#[test]
fn retained_rows_skip_a_negligible_row_between_large_ones() {
    // Row norms of the #995 fixture's untruncated R: row 3 is negligible, row 4 is not.
    let norms = [13.88, 0.672, 2.633, 1.17e-15, 2.449, 5.1e-16, 0.0, 0.0];
    assert_eq!(
        retained_rows_from_row_norms(&norms, 1.0e-15).unwrap(),
        vec![0, 1, 2, 4]
    );
    assert_eq!(
        retained_rows_from_row_norms(&[0.0, 0.0], 1.0e-15).unwrap(),
        vec![0]
    );
}

#[test]
fn retained_rows_keep_the_maximum_norm_row_when_rtol_exceeds_one() {
    // `rtol = 2.0` puts the threshold above every row norm; the documented
    // contract still keeps at least one row.
    let norms = [1.0, 4.0, 2.0];
    assert_eq!(retained_rows_from_row_norms(&norms, 2.0).unwrap(), vec![1]);
    // A tie keeps the first maximum-norm row.
    assert_eq!(
        retained_rows_from_row_norms(&[0.5, 3.0, 3.0], 1.5).unwrap(),
        vec![1]
    );
    // The behaviour for `rtol <= 1` is unchanged.
    assert_eq!(retained_rows_from_row_norms(&norms, 1.0).unwrap(), vec![1]);
}

#[test]
fn qr_with_rtol_above_one_keeps_at_least_one_row() {
    let i = Index::new_dyn(2);
    let j = Index::new_dyn(2);
    let mut data = vec![0.0; 4];
    data[0] = 1.0;
    data[3] = 4.0;
    let tensor = IdxTensor::from_dense(vec![i.clone(), j.clone()], data).unwrap();

    let (q, r) = qr_with::<f64>(
        &tensor,
        std::slice::from_ref(&i),
        &QrOptions::new().with_rtol(2.0),
    )
    .unwrap();
    assert_eq!(q.dims(), vec![2, 1]);
    assert_eq!(r.dims(), vec![1, 2]);
}

#[test]
fn retained_rows_refuse_a_non_finite_row_norm() {
    // The device path hands its row norms to this function directly.
    for norms in [
        [1.0, f64::NAN],
        [f64::NAN, 1.0],
        [f64::NAN, f64::NAN],
        [1.0, f64::INFINITY],
    ] {
        let error = retained_rows_from_row_norms(&norms, 1.0e-15).unwrap_err();
        assert!(
            matches!(error, QrError::ComputationError(_)),
            "{norms:?}: {error:?}"
        );
        assert!(
            error.to_string().contains("non-finite norm"),
            "{norms:?}: {error}"
        );
    }
}

/// Upper-triangular `k x n` payloads, column-major, that hold one non-finite entry.
fn upper_payloads_with_one_non_finite_entry() -> Vec<(&'static str, Vec<f64>)> {
    vec![
        ("NaN on the diagonal", vec![1.0, 0.0, 0.0, f64::NAN]),
        ("NaN above the diagonal", vec![1.0, 0.0, f64::NAN, 1.0]),
        ("NaN in the first row", vec![f64::NAN, 0.0, 0.0, 1.0]),
        (
            "infinity on the diagonal",
            vec![1.0, 0.0, 0.0, f64::INFINITY],
        ),
        ("negative infinity", vec![1.0, 0.0, f64::NEG_INFINITY, 1.0]),
    ]
}

#[test]
fn compute_retained_rows_qr_from_dense_refuses_a_non_finite_entry() {
    for (what, r) in upper_payloads_with_one_non_finite_entry() {
        let error = compute_retained_rows_qr_from_dense(&r, 2, 2, 1.0e-15).unwrap_err();
        assert!(
            matches!(error, QrError::ComputationError(_)),
            "{what}: {error:?}"
        );
        // The entry itself is refused, before any row norm is formed.
        assert!(
            error.to_string().contains("non-finite entry"),
            "{what}: {error}"
        );
    }
    let r = [
        Complex64::new(1.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(1.0, f64::NAN),
    ];
    let error = compute_retained_rows_qr_from_dense(&r, 2, 2, 1.0e-15).unwrap_err();
    assert!(matches!(error, QrError::ComputationError(_)), "{error:?}");
}

#[test]
fn compute_retained_rows_qr_from_dense_ranks_rows_whose_squared_norm_overflows() {
    // `1e155^2` overflows, but the row norms 1e155 and 1e150 are finite, and
    // their ratio 1e-5 is above `rtol`: both rows stay.
    let r = [1.0e155, 0.0, 0.0, 1.0e150];
    assert_eq!(
        compute_retained_rows_qr_from_dense(&r, 2, 2, 1.0e-15).unwrap(),
        vec![0, 1]
    );
    // The threshold stays relative: 1e180 is below 1e-15 * 1e200.
    let r = [1.0e200, 0.0, 0.0, 1.0e180];
    assert_eq!(
        compute_retained_rows_qr_from_dense(&r, 2, 2, 1.0e-15).unwrap(),
        vec![0]
    );
    // Wide dynamic range: squaring after a global scale would underflow
    // `(1e-100 / 1e100)^2` to zero, whereas per-row scaling keeps `1e-100 >= 1e-201 * 1e100`.
    let r = [1.0e100, 0.0, 0.0, 1.0e-100];
    assert_eq!(
        compute_retained_rows_qr_from_dense(&r, 2, 2, 1.0e-201).unwrap(),
        vec![0, 1]
    );
    assert_eq!(
        compute_retained_rows_qr_from_dense(&r, 2, 2, 1.0e-199).unwrap(),
        vec![0]
    );
    // Complex entry with finite components whose `hypot(re, im)` overflows `f64::MAX`:
    // both components are finite, so the entry is accepted and ranked accurately.
    let huge = Complex64::new(1.3e308, 1.3e308);
    let zero = Complex64::new(0.0, 0.0);
    let r_keep = [huge, zero, zero, Complex64::new(1.3e300, 0.0)];
    assert_eq!(
        compute_retained_rows_qr_from_dense(&r_keep, 2, 2, 1.0e-15).unwrap(),
        vec![0, 1]
    );
    let r_drop = [huge, zero, zero, Complex64::new(1.3e290, 0.0)];
    assert_eq!(
        compute_retained_rows_qr_from_dense(&r_drop, 2, 2, 1.0e-15).unwrap(),
        vec![0]
    );
}

#[test]
fn resident_row_norms_scales_per_row_and_rejects_non_finite_entries() {
    let cpu = std::sync::Arc::new(tensor4all_tensorbackend::CpuExecutionContext::from_backend(
        tensor4all_tensorbackend::CpuBackend::new(),
    ));
    let context = ExecutionContext::Cpu(cpu.clone());
    let runtime = cpu.eager_runtime().unwrap();

    let eager_f64 = |k: usize, n: usize, values: Vec<f64>| {
        runtime
            .constant_from(tenferro::Tensor::from_vec_col_major(vec![k, n], values).unwrap())
            .unwrap()
    };
    let eager_c64 = |k: usize, n: usize, values: Vec<Complex64>| {
        runtime
            .constant_from(tenferro::Tensor::from_vec_col_major(vec![k, n], values).unwrap())
            .unwrap()
    };
    let resident_select = |t: &EagerTensor, k: usize, rtol: f64| {
        let parts = resident_row_norms(t, k, &context)?;
        retained_rows_from_scaled_parts(&parts, rtol)
    };

    // Overflowing unscaled squares: `diag(1e155, 1e150)`.
    assert_eq!(
        resident_select(
            &eager_f64(2, 2, vec![1.0e155, 0.0, 0.0, 1.0e150]),
            2,
            1.0e-15
        )
        .unwrap(),
        vec![0, 1]
    );

    // Wide dynamic range: `diag(1e100, 1e-100)` at `rtol = 1e-201` vs `1e-199`.
    let wide = eager_f64(2, 2, vec![1.0e100, 0.0, 0.0, 1.0e-100]);
    assert_eq!(resident_select(&wide, 2, 1.0e-201).unwrap(), vec![0, 1]);
    assert_eq!(resident_select(&wide, 2, 1.0e-199).unwrap(), vec![0]);

    // Finite complex components whose `hypot` overflows `f64::MAX`.
    let huge = Complex64::new(1.3e308, 1.3e308);
    let zero = Complex64::new(0.0, 0.0);
    assert_eq!(
        resident_select(
            &eager_c64(2, 2, vec![huge, zero, zero, Complex64::new(1.3e300, 0.0)]),
            2,
            1.0e-15,
        )
        .unwrap(),
        vec![0, 1]
    );
    assert_eq!(
        resident_select(
            &eager_c64(2, 2, vec![huge, zero, zero, Complex64::new(1.3e290, 0.0)]),
            2,
            1.0e-15,
        )
        .unwrap(),
        vec![0]
    );

    // All-zero matrix keeps row 0.
    assert_eq!(
        resident_select(&eager_f64(2, 2, vec![0.0; 4]), 2, 1.0e-15).unwrap(),
        vec![0]
    );

    // Non-finite entries (real and complex) are refused.
    for bad in [
        eager_f64(2, 2, vec![1.0, 0.0, f64::NAN, 1.0]),
        eager_f64(2, 2, vec![1.0, 0.0, 0.0, f64::INFINITY]),
        eager_c64(
            2,
            2,
            vec![
                Complex64::new(1.0, 0.0),
                zero,
                Complex64::new(1.0, f64::NAN),
                Complex64::new(1.0, 0.0),
            ],
        ),
        eager_c64(
            2,
            2,
            vec![
                Complex64::new(1.0, 0.0),
                zero,
                zero,
                Complex64::new(1.0, f64::INFINITY),
            ],
        ),
    ] {
        let err = resident_select(&bad, 2, 1.0e-15).unwrap_err();
        assert!(matches!(err, QrError::ComputationError(_)), "{err:?}");
    }
}

/// The name of a QR route and its result.
type RouteResult = (&'static str, Result<(IdxTensor, IdxTensor), QrError>);

/// Truncated QR of `tensor` on the eager, context-scoped and explicit-session routes.
fn truncated_qr_on_every_route_with<T>(
    tensor: &IdxTensor,
    left: &[DynIndex],
    options: &QrOptions,
) -> Vec<RouteResult>
where
    T: TensorElement + ComplexFloat + tensor4all_tensorbackend::StorageScalar,
    <T as ComplexFloat>::Real: Into<f64>,
{
    let context = ExecutionContext::Cpu(std::sync::Arc::new(
        tensor4all_tensorbackend::CpuExecutionContext::from_backend(
            tensor4all_tensorbackend::CpuBackend::new(),
        ),
    ));
    let in_context = IdxTensor::from_dense_in(
        &context,
        tensor.indices().to_vec(),
        tensor.to_vec::<T>().unwrap(),
    )
    .unwrap();
    let mut backend = tensor4all_tensorbackend::CpuBackend::with_threads(1).unwrap();
    let mut session = tensor4all_tensorbackend::explicit::Session::new(backend.engine_mut());
    vec![
        ("qr_with", qr_with::<T>(tensor, left, options)),
        (
            "qr_with_in",
            qr_with_in::<T>(&in_context, left, options, &context),
        ),
        (
            "qr_with_on_session",
            qr_with_on_session::<T>(&mut session, tensor, left, options),
        ),
    ]
}

fn truncated_qr_on_every_route(tensor: &IdxTensor, left: &[DynIndex]) -> Vec<RouteResult> {
    truncated_qr_on_every_route_with::<f64>(tensor, left, &QrOptions::default())
}

#[test]
fn truncated_qr_refuses_a_non_finite_entry_on_every_route() {
    // Column-major [[1, 0], [0, value]]: before, the second row was dropped and
    // the finite first row came back as an `Ok` rank-1 factorization.
    for value in [f64::NAN, f64::INFINITY] {
        let i = Index::new_dyn(2);
        let j = Index::new_dyn(2);
        let tensor = IdxTensor::from_dense(vec![i.clone(), j], vec![1.0, 0.0, 0.0, value]).unwrap();
        for (route, result) in truncated_qr_on_every_route(&tensor, std::slice::from_ref(&i)) {
            match result {
                Err(QrError::ComputationError(_)) => {}
                Err(error) => panic!("{route}, {value}: expected ComputationError, got {error:?}"),
                Ok((q, r)) => panic!(
                    "{route}, {value}: expected an error, got Q {:?} and R {:?}",
                    q.to_vec::<f64>().unwrap(),
                    r.to_vec::<f64>().unwrap()
                ),
            }
        }
    }
}

#[test]
fn truncated_qr_keeps_a_row_whose_squared_norm_overflows_on_every_route() {
    // Column-major [[1e155, 0], [0, 1e150]]: rank 2, and Q R reproduces it.
    let i = Index::new_dyn(2);
    let j = Index::new_dyn(2);
    let data = vec![1.0e155, 0.0, 0.0, 1.0e150];
    let tensor = IdxTensor::from_dense(vec![i.clone(), j], data.clone()).unwrap();
    for (route, result) in truncated_qr_on_every_route(&tensor, std::slice::from_ref(&i)) {
        let (q, r) = result.unwrap_or_else(|error| panic!("{route}: {error:?}"));
        assert_eq!(q.dims(), vec![2, 2], "{route}");
        let product = q.contract_pair(&r).unwrap();
        let recovered = product.to_vec::<f64>().unwrap();
        assert!(
            recovered.iter().all(|value| value.is_finite()),
            "{route}: non-finite entry in {recovered:?}"
        );
        // The relative error of each entry, measured against the largest one.
        let error = recovered
            .iter()
            .zip(&data)
            .map(|(recovered, expected)| (recovered - expected).abs() / 1.0e155)
            .fold(0.0_f64, f64::max);
        assert!(error < 1.0e-15, "{route}: {recovered:?}");
        // The small diagonal entry keeps its own relative accuracy.
        assert!(
            (recovered[3] / 1.0e150 - 1.0).abs() < 1.0e-12,
            "{route}: {recovered:?}"
        );
    }
}

#[test]
fn truncated_qr_retains_wide_dynamic_range_and_overflowing_complex_magnitude_on_every_route() {
    // Finding 1: `diag(1e100, 1e-100)` at `rtol = 1e-201` keeps both rows on every route.
    let i = Index::new_dyn(2);
    let j = Index::new_dyn(2);
    let diag_data = vec![1.0e100, 0.0, 0.0, 1.0e-100];
    let diag = IdxTensor::from_dense(vec![i.clone(), j], diag_data).unwrap();
    let opts = QrOptions::new().with_rtol(1.0e-201);
    for (route, result) in
        truncated_qr_on_every_route_with::<f64>(&diag, std::slice::from_ref(&i), &opts)
    {
        let (q, r) = result.unwrap_or_else(|error| panic!("{route}: {error:?}"));
        assert_eq!(q.dims(), vec![2, 2], "{route}");
        let recovered = q.contract_pair(&r).unwrap().to_vec::<f64>().unwrap();
        assert!(
            recovered.iter().all(|value| value.is_finite()),
            "{route}: non-finite entry in {recovered:?}"
        );
        assert!((recovered[0] / 1.0e100 - 1.0).abs() < 1.0e-12, "{route}");
        assert!((recovered[3] / 1.0e-100 - 1.0).abs() < 1.0e-12, "{route}");
    }

    // Finding 2: upper-triangular `[[1, 1.3e308 + 1.3e308i], [0, 1.3e300]]` has finite
    // components while `hypot(1.3e308, 1.3e308)` overflows `f64::MAX`.
    let i = Index::new_dyn(2);
    let j = Index::new_dyn(2);
    let c_data = vec![
        Complex64::new(1.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(1.3e308, 1.3e308),
        Complex64::new(1.3e300, 0.0),
    ];
    let c_tensor = IdxTensor::from_dense(vec![i.clone(), j], c_data.clone()).unwrap();
    for (route, result) in truncated_qr_on_every_route_with::<Complex64>(
        &c_tensor,
        std::slice::from_ref(&i),
        &QrOptions::default(),
    ) {
        let (q, r) = result.unwrap_or_else(|error| panic!("{route}: {error:?}"));
        assert_eq!(q.dims(), vec![2, 2], "{route}");
        let recovered = q.contract_pair(&r).unwrap().to_vec::<Complex64>().unwrap();
        assert!(
            recovered
                .iter()
                .all(|z| z.re.is_finite() && z.im.is_finite()),
            "{route}: non-finite entry in {recovered:?}"
        );
        assert!(
            (recovered[2].re / 1.3e308 - 1.0).abs() < 1.0e-12
                && (recovered[2].im / 1.3e308 - 1.0).abs() < 1.0e-12,
            "{route}: {recovered:?}"
        );
        assert!(
            (recovered[3].re / 1.3e300 - 1.0).abs() < 1.0e-12,
            "{route}: {recovered:?}"
        );
    }
}

#[test]
fn retained_rows_range_table_matches_across_host_and_resident_paths() {
    let cpu = std::sync::Arc::new(tensor4all_tensorbackend::CpuExecutionContext::from_backend(
        tensor4all_tensorbackend::CpuBackend::new(),
    ));
    let context = ExecutionContext::Cpu(cpu.clone());
    let runtime = cpu.eager_runtime().unwrap();

    let min_sub = f64::from_bits(1);
    let zero_c = Complex64::new(0.0, 0.0);

    struct RealCase {
        name: &'static str,
        r_col_major: [f64; 4],
        rtol: f64,
        expected: &'static [usize],
    }

    let real_cases = [
        RealCase {
            name: "subnormal_1e_310_and_zero_at_default_rtol",
            r_col_major: [1.0e-310, 0.0, 0.0, 0.0],
            rtol: 1.0e-15,
            expected: &[0],
        },
        RealCase {
            name: "subnormal_1e_310_and_zero_at_zero_rtol",
            r_col_major: [1.0e-310, 0.0, 0.0, 0.0],
            rtol: 0.0,
            expected: &[0, 1],
        },
        RealCase {
            name: "min_subnormal_and_zero_at_default_rtol",
            r_col_major: [min_sub, 0.0, 0.0, 0.0],
            rtol: 1.0e-15,
            expected: &[0],
        },
        RealCase {
            name: "min_subnormal_below_subnormal_threshold_dropped",
            r_col_major: [1.0e-309, 0.0, 0.0, min_sub],
            rtol: 1.0e-14,
            expected: &[0],
        },
        RealCase {
            name: "min_subnormal_above_subnormal_threshold_kept",
            r_col_major: [1.0e-309, 0.0, 0.0, min_sub],
            rtol: 1.0e-15,
            expected: &[0, 1],
        },
        RealCase {
            name: "subnormal_second_row_kept_at_rtol_1e_201",
            r_col_major: [1.0e-120, 0.0, 0.0, 1.0e-320],
            rtol: 1.0e-201,
            expected: &[0, 1],
        },
        RealCase {
            name: "min_subnormal_kept_at_rtol_1e_201",
            r_col_major: [1.0e-123, 0.0, 0.0, min_sub],
            rtol: 1.0e-201,
            expected: &[0, 1],
        },
        RealCase {
            name: "min_subnormal_dropped_at_rtol_1e_200",
            r_col_major: [1.0e-123, 0.0, 0.0, min_sub],
            rtol: 1.0e-200,
            expected: &[0],
        },
        RealCase {
            name: "wide_normal_range_kept_at_rtol_1e_201",
            r_col_major: [1.0e100, 0.0, 0.0, 1.0e-100],
            rtol: 1.0e-201,
            expected: &[0, 1],
        },
        RealCase {
            name: "wide_normal_range_dropped_at_rtol_1e_199",
            r_col_major: [1.0e100, 0.0, 0.0, 1.0e-100],
            rtol: 1.0e-199,
            expected: &[0],
        },
        RealCase {
            name: "ratio_1e_600_dropped_at_rtol_1e_201",
            r_col_major: [1.0e300, 0.0, 0.0, 1.0e-300],
            rtol: 1.0e-201,
            expected: &[0],
        },
        RealCase {
            name: "ratio_1e_600_kept_at_zero_rtol",
            r_col_major: [1.0e300, 0.0, 0.0, 1.0e-300],
            rtol: 0.0,
            expected: &[0, 1],
        },
        RealCase {
            name: "1e308_to_min_subnormal_dropped_at_rtol_1e_201",
            r_col_major: [1.0e308, 0.0, 0.0, min_sub],
            rtol: 1.0e-201,
            expected: &[0],
        },
        RealCase {
            name: "1e308_to_min_subnormal_kept_at_zero_rtol",
            r_col_major: [1.0e308, 0.0, 0.0, min_sub],
            rtol: 0.0,
            expected: &[0, 1],
        },
        RealCase {
            name: "near_f64_max_two_entry_row_kept_at_default_rtol",
            r_col_major: [1.0e308, 0.0, 1.0e308, 1.0e294],
            rtol: 1.0e-15,
            expected: &[0, 1],
        },
        RealCase {
            name: "near_f64_max_two_entry_row_dropped_at_default_rtol",
            r_col_major: [1.0e308, 0.0, 1.0e308, 1.0e292],
            rtol: 1.0e-15,
            expected: &[0],
        },
        RealCase {
            name: "all_zero_matrix_at_zero_rtol",
            r_col_major: [0.0; 4],
            rtol: 0.0,
            expected: &[0],
        },
        RealCase {
            name: "all_zero_matrix_at_default_rtol",
            r_col_major: [0.0; 4],
            rtol: 1.0e-15,
            expected: &[0],
        },
        RealCase {
            name: "all_zero_matrix_at_rtol_1e_201",
            r_col_major: [0.0; 4],
            rtol: 1.0e-201,
            expected: &[0],
        },
    ];

    for case in &real_cases {
        let host_f64 =
            compute_retained_rows_qr_from_dense(&case.r_col_major, 2, 2, case.rtol).unwrap();
        assert_eq!(host_f64, case.expected, "host f64: {}", case.name);

        let eager_f64 = runtime
            .constant_from(
                tenferro::Tensor::from_vec_col_major(vec![2, 2], case.r_col_major.to_vec())
                    .unwrap(),
            )
            .unwrap();
        let res_parts_f64 = resident_row_norms(&eager_f64, 2, &context).unwrap();
        let res_f64 = retained_rows_from_scaled_parts(&res_parts_f64, case.rtol).unwrap();
        assert_eq!(res_f64, case.expected, "resident f64: {}", case.name);

        let c64_data: Vec<Complex64> = case
            .r_col_major
            .iter()
            .map(|&re| Complex64::new(re, 0.0))
            .collect();
        let host_c64 = compute_retained_rows_qr_from_dense(&c64_data, 2, 2, case.rtol).unwrap();
        assert_eq!(host_c64, case.expected, "host c64(real): {}", case.name);

        let eager_c64 = runtime
            .constant_from(tenferro::Tensor::from_vec_col_major(vec![2, 2], c64_data).unwrap())
            .unwrap();
        let res_parts_c64 = resident_row_norms(&eager_c64, 2, &context).unwrap();
        let res_c64 = retained_rows_from_scaled_parts(&res_parts_c64, case.rtol).unwrap();
        assert_eq!(res_c64, case.expected, "resident c64(real): {}", case.name);
    }

    struct ComplexCase {
        name: &'static str,
        r_col_major: [Complex64; 4],
        rtol: f64,
        expected: &'static [usize],
    }

    let complex_cases = [
        ComplexCase {
            name: "imaginary_subnormal_and_zero_at_default_rtol",
            r_col_major: [Complex64::new(0.0, 1.0e-310), zero_c, zero_c, zero_c],
            rtol: 1.0e-15,
            expected: &[0],
        },
        ComplexCase {
            name: "imaginary_subnormal_and_zero_at_zero_rtol",
            r_col_major: [Complex64::new(0.0, 1.0e-310), zero_c, zero_c, zero_c],
            rtol: 0.0,
            expected: &[0, 1],
        },
        ComplexCase {
            name: "imaginary_min_subnormal_dropped_at_rtol_1e_14",
            r_col_major: [
                Complex64::new(0.0, 1.0e-309),
                zero_c,
                zero_c,
                Complex64::new(0.0, min_sub),
            ],
            rtol: 1.0e-14,
            expected: &[0],
        },
        ComplexCase {
            name: "imaginary_min_subnormal_kept_at_default_rtol",
            r_col_major: [
                Complex64::new(0.0, 1.0e-309),
                zero_c,
                zero_c,
                Complex64::new(0.0, min_sub),
            ],
            rtol: 1.0e-15,
            expected: &[0, 1],
        },
        ComplexCase {
            name: "complex_subnormal_pythagorean_kept_at_default_rtol",
            r_col_major: [
                Complex64::new(3.0e-315, 4.0e-315),
                zero_c,
                zero_c,
                Complex64::new(0.0, 1.0e-322),
            ],
            rtol: 1.0e-15,
            expected: &[0, 1],
        },
        ComplexCase {
            name: "complex_subnormal_pythagorean_dropped_at_rtol_1e_7",
            r_col_major: [
                Complex64::new(3.0e-315, 4.0e-315),
                zero_c,
                zero_c,
                Complex64::new(0.0, 1.0e-322),
            ],
            rtol: 1.0e-7,
            expected: &[0],
        },
        ComplexCase {
            name: "complex_hypot_overflow_kept_at_default_rtol",
            r_col_major: [
                Complex64::new(1.3e308, 1.3e308),
                zero_c,
                zero_c,
                Complex64::new(0.0, 1.3e300),
            ],
            rtol: 1.0e-15,
            expected: &[0, 1],
        },
        ComplexCase {
            name: "complex_hypot_overflow_kept_at_rtol_1e_201",
            r_col_major: [
                Complex64::new(1.3e308, 1.3e308),
                zero_c,
                zero_c,
                Complex64::new(1.3e108, -1.3e108),
            ],
            rtol: 1.0e-201,
            expected: &[0, 1],
        },
        ComplexCase {
            name: "complex_hypot_overflow_dropped_at_rtol_1e_199",
            r_col_major: [
                Complex64::new(1.3e308, 1.3e308),
                zero_c,
                zero_c,
                Complex64::new(1.3e108, -1.3e108),
            ],
            rtol: 1.0e-199,
            expected: &[0],
        },
        ComplexCase {
            name: "complex_hypot_overflow_to_min_subnormal_dropped_at_rtol_1e_201",
            r_col_major: [
                Complex64::new(1.3e308, 1.3e308),
                zero_c,
                zero_c,
                Complex64::new(0.0, min_sub),
            ],
            rtol: 1.0e-201,
            expected: &[0],
        },
        ComplexCase {
            name: "complex_hypot_overflow_to_min_subnormal_kept_at_zero_rtol",
            r_col_major: [
                Complex64::new(1.3e308, 1.3e308),
                zero_c,
                zero_c,
                Complex64::new(0.0, min_sub),
            ],
            rtol: 0.0,
            expected: &[0, 1],
        },
    ];

    for case in &complex_cases {
        let host_c64 =
            compute_retained_rows_qr_from_dense(&case.r_col_major, 2, 2, case.rtol).unwrap();
        assert_eq!(host_c64, case.expected, "host c64: {}", case.name);

        let eager_c64 = runtime
            .constant_from(
                tenferro::Tensor::from_vec_col_major(vec![2, 2], case.r_col_major.to_vec())
                    .unwrap(),
            )
            .unwrap();
        let res_parts_c64 = resident_row_norms(&eager_c64, 2, &context).unwrap();
        let res_c64 = retained_rows_from_scaled_parts(&res_parts_c64, case.rtol).unwrap();
        assert_eq!(res_c64, case.expected, "resident c64: {}", case.name);
    }
}

#[test]
fn truncated_qr_drops_zero_row_below_subnormal_leading_row_on_every_route() {
    let i = Index::new_dyn(2);
    let j = Index::new_dyn(2);
    let tensor = IdxTensor::from_dense(vec![i.clone(), j], vec![1.0e-310, 0.0, 0.0, 0.0]).unwrap();
    for (route, result) in truncated_qr_on_every_route(&tensor, std::slice::from_ref(&i)) {
        let (q, r) = result.unwrap_or_else(|error| panic!("{route}: {error:?}"));
        assert_eq!(q.dims(), vec![2, 1], "{route}");
        assert_eq!(r.dims(), vec![1, 2], "{route}");
        let recovered = q.contract_pair(&r).unwrap().to_vec::<f64>().unwrap();
        assert!(
            recovered.iter().all(|value| value.is_finite()),
            "{route}: non-finite entry in {recovered:?}"
        );
        assert!(
            (recovered[0] / 1.0e-310 - 1.0).abs() < 1.0e-12,
            "{route}: {recovered:?}"
        );
        assert_eq!(recovered[1], 0.0, "{route}: {recovered:?}");
        assert_eq!(recovered[2], 0.0, "{route}: {recovered:?}");
        assert_eq!(recovered[3], 0.0, "{route}: {recovered:?}");
    }
}
