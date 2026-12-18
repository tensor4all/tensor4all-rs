use super::*;
use crate::defaults::idx_tensor::with_forced_scalar_block_ops;
use crate::index_like::IndexLike;
use crate::TagSet;
use crate::TensorContractionLike;
use num_complex::{Complex32, Complex64};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Build a deterministic dense Hermitian matrix `H` of size `n x n` (column-major).
fn random_hermitian_c64(n: usize, seed: u64) -> Vec<Complex64> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut mat = vec![Complex64::new(0.0, 0.0); n * n];
    for c in 0..n {
        let diag: f64 = rng.random_range(-2.0..2.0);
        mat[c + n * c] = Complex64::new(diag, 0.0);
        for r in (c + 1)..n {
            let re: f64 = rng.random_range(-1.0..1.0);
            let im: f64 = rng.random_range(-1.0..1.0);
            let entry = Complex64::new(re, im);
            mat[r + n * c] = entry;
            mat[c + n * r] = entry.conj();
        }
    }
    mat
}

/// Build a deterministic dense real symmetric matrix `H` of size `n x n` (column-major).
fn random_symmetric_f64(n: usize, seed: u64) -> Vec<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut mat = vec![0.0_f64; n * n];
    for c in 0..n {
        mat[c + n * c] = rng.random_range(-2.0..2.0);
        for r in (c + 1)..n {
            let entry: f64 = rng.random_range(-1.0..1.0);
            mat[r + n * c] = entry;
            mat[c + n * r] = entry;
        }
    }
    mat
}

/// Dense reference for `exp(exponent * H) * v` computed once via eigendecomposition
/// of `H` (column-major `n x n` Hermitian matrix).
fn dense_reference_expm_c64(
    h_col_major: &[Complex64],
    n: usize,
    exponent: Complex64,
    v: &[Complex64],
) -> Vec<Complex64> {
    let row = DynIndex::new_dyn(n);
    let col = DynIndex::new_dyn(n);
    let h_tensor = IdxTensor::from_dense(vec![row, col], h_col_major.to_vec()).unwrap();
    let decomp = h_tensor.hermitian_eigendecomposition(1.0e-12).unwrap();
    let u = decomp.eigenvectors.to_vec::<Complex64>().unwrap();
    // U^H v
    let mut proj = vec![Complex64::new(0.0, 0.0); n];
    for k in 0..n {
        let mut s = Complex64::new(0.0, 0.0);
        for r in 0..n {
            s += u[r + n * k].conj() * v[r];
        }
        proj[k] = s * (exponent * decomp.eigenvalues[k]).exp();
    }
    // U * (exp(exponent * D) * U^H v)
    let mut out = vec![Complex64::new(0.0, 0.0); n];
    for k in 0..n {
        let coeff = proj[k];
        for r in 0..n {
            out[r] += u[r + n * k] * coeff;
        }
    }
    out
}

/// Assert that every pair of vectors in `basis` is orthonormal to within `tol`.
fn assert_basis_orthonormal(basis: &[IdxTensor], tol: f64) {
    assert!(!basis.is_empty());
    let refs: Vec<&IdxTensor> = basis.iter().collect();
    for (j, v_j) in basis.iter().enumerate() {
        let dots = IdxTensor::inner_products(&refs, v_j).unwrap();
        assert_eq!(dots.len(), basis.len());
        for (i, dot) in dots.iter().enumerate() {
            let actual = Complex64::new(dot.real(), dot.imag());
            let expected = if i == j {
                Complex64::new(1.0, 0.0)
            } else {
                Complex64::new(0.0, 0.0)
            };
            let err = (actual - expected).norm();
            assert!(
                err < tol,
                "basis orthogonality violated at ({i}, {j}): <v_{i}, v_{j}> = {actual:?}, err = {err:e}"
            );
        }
    }
}

#[test]
fn krylov_expm_basis_is_orthonormal_for_complex_and_real_rank2_operators() {
    // 1D periodic Laplacian acting on first axis of a (41 x 37) = 1517-element tensor
    // (crosses the 1024-element tile boundary and has an odd length).
    let d1 = 41usize;
    let d2 = 37usize;
    let i = DynIndex::new_dyn(d1);
    let j = DynIndex::new_dyn(d2);
    let ip = DynIndex::new_dyn(d1);

    let mut lap_c64 = vec![Complex64::new(0.0, 0.0); d1 * d1];
    let mut lap_f64 = vec![0.0_f64; d1 * d1];
    for r in 0..d1 {
        lap_c64[r + d1 * r] = Complex64::new(-2.0, 0.0);
        lap_c64[r + d1 * ((r + 1) % d1)] = Complex64::new(1.0, 0.25);
        lap_c64[r + d1 * ((r + d1 - 1) % d1)] = Complex64::new(1.0, -0.25);
        lap_f64[r + d1 * r] = -2.0;
        lap_f64[r + d1 * ((r + 1) % d1)] = 1.0;
        lap_f64[r + d1 * ((r + d1 - 1) % d1)] = 1.0;
    }

    let op_c64 = IdxTensor::from_dense(vec![ip.clone(), i.clone()], lap_c64).unwrap();
    let op_f64 = IdxTensor::from_dense(vec![ip.clone(), i.clone()], lap_f64).unwrap();

    let mut rng = ChaCha8Rng::seed_from_u64(1849);
    let v_c64_data: Vec<Complex64> = (0..d1 * d2)
        .map(|_| Complex64::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0)))
        .collect();
    let v_f64_data: Vec<f64> = (0..d1 * d2).map(|_| rng.random_range(-1.0..1.0)).collect();
    let v_c64 = IdxTensor::from_dense(vec![i.clone(), j.clone()], v_c64_data).unwrap();
    let v_f64 = IdxTensor::from_dense(vec![i.clone(), j.clone()], v_f64_data).unwrap();

    let options = HermitianKrylovExpmOptions {
        max_iter: 16,
        tol: 0.0,
        max_time_splits: 1,
        ..Default::default()
    };

    let mut ws_c64 = None;
    let mut apply_c64 = |x: &IdxTensor| Ok(op_c64.contract_pair(x)?.replaceind(&ip, &i)?);
    let _ = hermitian_krylov_expm_multiply_once(
        &mut apply_c64,
        Complex64::new(0.0, -2.0),
        &v_c64,
        &options,
        &mut ws_c64,
    )
    .unwrap();
    let basis_c64 = &ws_c64.as_ref().unwrap().basis;
    assert_eq!(basis_c64.len(), options.max_iter);
    assert_basis_orthonormal(basis_c64, 1.0e-13);

    let mut ws_f64 = None;
    let mut apply_f64 = |x: &IdxTensor| Ok(op_f64.contract_pair(x)?.replaceind(&ip, &i)?);
    let _ = hermitian_krylov_expm_multiply_once(
        &mut apply_f64,
        Complex64::new(-1.5, 0.0),
        &v_f64,
        &options,
        &mut ws_f64,
    )
    .unwrap();
    let basis_f64 = &ws_f64.as_ref().unwrap().basis;
    assert_eq!(basis_f64.len(), options.max_iter);
    assert_basis_orthonormal(basis_f64, 1.0e-13);
}

#[test]
fn krylov_expm_matches_dense_reference_for_real_complex_retries_and_breakdown() {
    let n = 24usize;
    let i = DynIndex::new_dyn(n);
    let ip = DynIndex::new_dyn(n);

    // 1. Complex Hermitian dense operator: real, purely imaginary, and general complex exponents,
    //    plus a forced retry/time-split case.
    let h_c64 = random_hermitian_c64(n, 2026);
    let op_c64 = IdxTensor::from_dense(vec![ip.clone(), i.clone()], h_c64.clone()).unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(4242);
    let v_data: Vec<Complex64> = (0..n)
        .map(|_| Complex64::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0)))
        .collect();
    let v = IdxTensor::from_dense(vec![i.clone()], v_data.clone()).unwrap();

    for (label, exponent, max_iter, expect_splits) in [
        ("real negative", Complex64::new(-0.75, 0.0), 24, false),
        ("real positive", Complex64::new(0.85, 0.0), 24, false),
        ("pure imaginary", Complex64::new(0.0, -1.75), 24, false),
        ("general complex", Complex64::new(-0.4, -1.3), 24, false),
        ("time splits", Complex64::new(0.0, -4.0), 12, true),
    ] {
        let options = HermitianKrylovExpmOptions {
            max_iter,
            tol: 1.0e-11,
            max_time_splits: 32,
            ..Default::default()
        };
        let result = hermitian_krylov_expm_multiply(
            |x: &IdxTensor| Ok(op_c64.contract_pair(x)?.replaceind(&ip, &i)?),
            exponent,
            &v,
            &options,
        )
        .unwrap();
        assert!(result.converged, "{label}");
        if expect_splits {
            assert!(
                result.time_splits > 1,
                "{label}: expected time splits > 1, got {}",
                result.time_splits
            );
        }
        let expected_vec = dense_reference_expm_c64(&h_c64, n, exponent, &v_data);
        let expected = IdxTensor::from_dense(vec![i.clone()], expected_vec).unwrap();
        let diff = result.output.sub(&expected).unwrap().maxabs().unwrap();
        let scale = expected.maxabs().unwrap().max(1.0);
        assert!(
            diff <= 1.0e-9 * scale,
            "{label}: dense maxabs error {diff:e} (scale {scale:e})"
        );
    }

    // 2. Real symmetric dense operator: real exponent keeps output real; complex exponent promotes.
    let h_f64 = random_symmetric_f64(n, 7777);
    let h_f64_as_c64: Vec<Complex64> = h_f64.iter().map(|&x| Complex64::new(x, 0.0)).collect();
    let op_f64 = IdxTensor::from_dense(vec![ip.clone(), i.clone()], h_f64).unwrap();
    let v_real_data: Vec<f64> = (0..n).map(|_| rng.random_range(-1.0..1.0)).collect();
    let v_real_c64: Vec<Complex64> = v_real_data
        .iter()
        .map(|&x| Complex64::new(x, 0.0))
        .collect();
    let v_real = IdxTensor::from_dense(vec![i.clone()], v_real_data).unwrap();

    let real_exp = Complex64::new(-0.6, 0.0);
    let real_res = hermitian_krylov_expm_multiply(
        |x: &IdxTensor| Ok(op_f64.contract_pair(x)?.replaceind(&ip, &i)?),
        real_exp,
        &v_real,
        &HermitianKrylovExpmOptions {
            max_iter: 24,
            tol: 1.0e-11,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(real_res.converged);
    assert!(!real_res.output.is_complex());
    let expected_real = dense_reference_expm_c64(&h_f64_as_c64, n, real_exp, &v_real_c64);
    let expected_real_f64: Vec<f64> = expected_real.iter().map(|z| z.re).collect();
    let expected_real_tensor = IdxTensor::from_dense(vec![i.clone()], expected_real_f64).unwrap();
    assert!(
        real_res
            .output
            .sub(&expected_real_tensor)
            .unwrap()
            .maxabs()
            .unwrap()
            < 1.0e-10
    );

    let complex_exp = Complex64::new(-0.3, -1.2);
    let complex_res = hermitian_krylov_expm_multiply(
        |x: &IdxTensor| Ok(op_f64.contract_pair(x)?.replaceind(&ip, &i)?),
        complex_exp,
        &v_real,
        &HermitianKrylovExpmOptions {
            max_iter: 10,
            tol: 1.0e-10,
            max_time_splits: 16,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(complex_res.converged);
    assert!(complex_res.output.is_complex());
    let expected_complex = IdxTensor::from_dense(
        vec![i.clone()],
        dense_reference_expm_c64(&h_f64_as_c64, n, complex_exp, &v_real_c64),
    )
    .unwrap();
    assert!(
        complex_res
            .output
            .sub(&expected_complex)
            .unwrap()
            .maxabs()
            .unwrap()
            < 1.0e-9
    );

    // 3. Invariant-subspace breakdown: block-diagonal Hermitian matrix where `initial`
    //    lies purely inside a 3-dimensional invariant block of a 12-dimensional space.
    let m = 12usize;
    let im = DynIndex::new_dyn(m);
    let imp = DynIndex::new_dyn(m);
    let block3 = random_hermitian_c64(3, 999);
    let mut h_block = vec![Complex64::new(0.0, 0.0); m * m];
    for c in 0..3 {
        for r in 0..3 {
            h_block[r + m * c] = block3[r + 3 * c];
        }
    }
    for d in 3..m {
        h_block[d + m * d] = Complex64::new(10.0 + d as f64, 0.0);
    }
    let op_block = IdxTensor::from_dense(vec![imp.clone(), im.clone()], h_block.clone()).unwrap();
    let mut v_block_data = vec![Complex64::new(0.0, 0.0); m];
    v_block_data[0] = Complex64::new(1.0, 0.2);
    v_block_data[1] = Complex64::new(-0.5, 0.7);
    v_block_data[2] = Complex64::new(0.3, -0.4);
    let v_block = IdxTensor::from_dense(vec![im.clone()], v_block_data.clone()).unwrap();

    let bd_exp = Complex64::new(0.0, -2.5);
    let bd_res = hermitian_krylov_expm_multiply(
        |x: &IdxTensor| Ok(op_block.contract_pair(x)?.replaceind(&imp, &im)?),
        bd_exp,
        &v_block,
        &HermitianKrylovExpmOptions {
            max_iter: 10,
            tol: 1.0e-13,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(bd_res.converged);
    assert!(
        bd_res.iterations <= 3,
        "invariant 3D subspace should hit breakdown within 3 iterations, got {}",
        bd_res.iterations
    );
    assert_eq!(bd_res.error_estimate, 0.0);
    let expected_bd = IdxTensor::from_dense(
        vec![im],
        dense_reference_expm_c64(&h_block, m, bd_exp, &v_block_data),
    )
    .unwrap();
    assert!(bd_res.output.sub(&expected_bd).unwrap().maxabs().unwrap() < 1.0e-12);
}

#[test]
fn hermitian_lanczos_with_block_cgs2_matches_dense_lowest_eigenpair() {
    let n = 20usize;
    let i = DynIndex::new_dyn(n);
    let ip = DynIndex::new_dyn(n);
    let h_c64 = random_hermitian_c64(n, 31415);
    let op = IdxTensor::from_dense(vec![ip.clone(), i.clone()], h_c64).unwrap();
    let decomp = op.hermitian_eigendecomposition(1.0e-12).unwrap();
    let expected_min = decomp
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);

    let mut rng = ChaCha8Rng::seed_from_u64(27182);
    let v_data: Vec<Complex64> = (0..n)
        .map(|_| Complex64::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0)))
        .collect();
    let v0 = IdxTensor::from_dense(vec![i.clone()], v_data).unwrap();

    let result = hermitian_lanczos_lowest_eigenpair(
        |x: &IdxTensor| Ok(op.contract_pair(x)?.replaceind(&ip, &i)?),
        &v0,
        &HermitianLanczosOptions {
            max_iter: 20,
            rtol: 1.0e-10,
            atol: 1.0e-10,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(result.converged);
    assert!(
        (result.eigenvalue - expected_min).abs() < 1.0e-10,
        "eigenvalue={} expected={expected_min}",
        result.eigenvalue
    );
    assert!(result.residual_norm < 1.0e-9);
}

#[test]
fn block_ops_simd_and_scalar_dispatch_agree_across_shapes_and_dtypes() {
    // Exercise odd, pair, quad, tile-boundary, and multi-tile lengths
    // and basis counts spanning <4, ==4, and >4 (remainder path).
    for len in [1usize, 2, 3, 4, 5, 7, 1023, 1024, 1025, 2051] {
        for m in [1usize, 3, 4, 5, 9] {
            let idx = DynIndex::new_dyn(len);
            let mut rng = ChaCha8Rng::seed_from_u64((len as u64) * 100 + m as u64);

            // Complex64
            let mut basis_c64 = Vec::with_capacity(m);
            for _ in 0..m {
                let raw: Vec<Complex64> = (0..len)
                    .map(|_| {
                        Complex64::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0))
                    })
                    .collect();
                let mut v = IdxTensor::from_dense(vec![idx.clone()], raw).unwrap();
                if !basis_c64.is_empty() {
                    let refs: Vec<&IdxTensor> = basis_c64.iter().collect();
                    v = v.orthogonalize_cgs2(&refs).unwrap().0;
                }
                let nrm = v.norm().unwrap();
                if nrm > 1.0e-12 {
                    v = v.scale(AnyScalar::new_real(1.0 / nrm)).unwrap();
                }
                basis_c64.push(v);
            }
            let w_data: Vec<Complex64> = (0..len)
                .map(|_| Complex64::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0)))
                .collect();
            let w = IdxTensor::from_dense(vec![idx.clone()], w_data).unwrap();
            let coeffs: Vec<AnyScalar> = (0..m)
                .map(|_| {
                    AnyScalar::new_complex(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0))
                })
                .collect();
            let refs: Vec<&IdxTensor> = basis_c64.iter().collect();

            let dots_simd = IdxTensor::inner_products(&refs, &w).unwrap();
            let dots_scalar =
                with_forced_scalar_block_ops(|| IdxTensor::inner_products(&refs, &w).unwrap());
            for (a, b) in dots_simd.iter().zip(&dots_scalar) {
                let diff = (Complex64::new(a.real(), a.imag())
                    - Complex64::new(b.real(), b.imag()))
                .norm();
                assert!(diff < 1.0e-11, "len={len} m={m} dot diff={diff:e}");
            }

            let lc_simd = IdxTensor::linear_combination(&refs, &coeffs).unwrap();
            let lc_scalar = with_forced_scalar_block_ops(|| {
                IdxTensor::linear_combination(&refs, &coeffs).unwrap()
            });
            assert!(
                lc_simd.sub(&lc_scalar).unwrap().maxabs().unwrap() < 1.0e-11,
                "len={len} m={m} linear_combination mismatch"
            );

            let sub_simd = w.subtract_linear_combination(&refs, &coeffs).unwrap();
            let sub_scalar = with_forced_scalar_block_ops(|| {
                w.subtract_linear_combination(&refs, &coeffs).unwrap()
            });
            assert!(
                sub_simd.sub(&sub_scalar).unwrap().maxabs().unwrap() < 1.0e-11,
                "len={len} m={m} subtract_linear_combination mismatch"
            );

            let (orth_simd, h_simd) = w.orthogonalize_cgs2(&refs).unwrap();
            let (orth_scalar, h_scalar) =
                with_forced_scalar_block_ops(|| w.orthogonalize_cgs2(&refs).unwrap());
            assert!(
                orth_simd.sub(&orth_scalar).unwrap().maxabs().unwrap() < 1.0e-11,
                "len={len} m={m} cgs2 residual mismatch"
            );
            for (a, b) in h_simd.iter().zip(&h_scalar) {
                let diff = (Complex64::new(a.real(), a.imag())
                    - Complex64::new(b.real(), b.imag()))
                .norm();
                assert!(diff < 1.0e-11, "len={len} m={m} cgs2 h diff={diff:e}");
            }
            if len > 0 {
                let residual_dots = IdxTensor::inner_products(&refs, &orth_simd).unwrap();
                for (col, d) in residual_dots.iter().enumerate() {
                    let norm_v = basis_c64[col].norm().unwrap();
                    if norm_v > 0.5 {
                        assert!(
                            Complex64::new(d.real(), d.imag()).norm()
                                < 1.0e-11 * w.norm().unwrap().max(1.0),
                            "len={len} m={m} col={col} not orthogonal after cgs2"
                        );
                    }
                }
            }
        }
    }

    // Also cover f32, f64, Complex32, real->complex promotion, and Materialized (compact) storage.
    let idx = DynIndex::new_dyn(13);
    let a_f32 = IdxTensor::from_dense_compact(vec![idx.clone()], vec![1.0_f32; 13]).unwrap();
    let b_f32 = IdxTensor::from_dense_compact(
        vec![idx.clone()],
        (0..13).map(|k| k as f32).collect::<Vec<_>>(),
    )
    .unwrap();
    let dots_f32 = IdxTensor::inner_products(&[&a_f32, &b_f32], &b_f32).unwrap();
    assert!((dots_f32[0].real() - 78.0).abs() < 1.0e-5);
    assert!((dots_f32[1].real() - 650.0).abs() < 1.0e-4);

    let promoted_c32 = IdxTensor::linear_combination(
        &[&a_f32, &b_f32],
        &[AnyScalar::new_real(2.0), AnyScalar::new_complex(0.0, 1.0)],
    )
    .unwrap();
    assert!(promoted_c32.is_c32());
    let promoted_vals = promoted_c32.dense_host_values::<Complex32>().unwrap();
    for (k, val) in promoted_vals.iter().enumerate() {
        assert!((*val - Complex32::new(2.0, k as f32)).norm() < 1.0e-5);
    }

    let c32_a = IdxTensor::from_dense_compact(
        vec![idx.clone()],
        (0..13)
            .map(|k| Complex32::new(k as f32, -(k as f32)))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let c32_b = IdxTensor::from_dense_compact(
        vec![idx],
        (0..13)
            .map(|k| Complex32::new(1.0, k as f32))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let (orth_c32, _) = c32_b
        .orthogonalize_cgs2(&[&c32_a
            .scale(AnyScalar::new_real(1.0 / c32_a.norm().unwrap()))
            .unwrap()])
        .unwrap();
    let check_c32 = c32_a.inner_product(&orth_c32).unwrap();
    assert!(Complex64::new(check_c32.real(), check_c32.imag()).norm() < 1.0e-4);
}

#[test]
fn block_ops_fallback_preserves_ad_permuted_indices_prime_identity_and_errors() {
    // 1. Tracked AD tensors & scalars must preserve gradient tracking.
    let i = DynIndex::new_dyn(3);
    let e0 = IdxTensor::from_dense(vec![i.clone()], vec![1.0_f64, 0.0, 0.0]).unwrap();
    let tracked_w = IdxTensor::from_dense(vec![i.clone()], vec![2.0_f64, 3.0, 4.0])
        .unwrap()
        .enable_grad()
        .unwrap();
    let dots = IdxTensor::inner_products(&[&e0], &tracked_w).unwrap();
    assert!(dots[0].tracks_grad());
    assert!((dots[0].real() - 2.0).abs() < 1.0e-12);

    let (orth, proj) = tracked_w.orthogonalize_cgs2(&[&e0]).unwrap();
    assert!(orth.tracks_grad());
    assert!(proj[0].tracks_grad());
    assert!((orth.to_vec::<f64>().unwrap()[0]).abs() < 1.0e-12);

    let tracked_coeff = AnyScalar::new_real(2.5).enable_grad().unwrap();
    let lc_tracked = IdxTensor::linear_combination(&[&e0], &[tracked_coeff]).unwrap();
    assert!(lc_tracked.tracks_grad());

    // 2. Permuted index order falls back cleanly and aligns indices.
    let r = DynIndex::new_dyn(2);
    let c = DynIndex::new_dyn(3);
    let a_rc = IdxTensor::from_dense(
        vec![r.clone(), c.clone()],
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    )
    .unwrap();
    let b_cr = IdxTensor::from_dense(
        vec![c.clone(), r.clone()],
        vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0],
    )
    .unwrap();
    let permuted_dots = IdxTensor::inner_products(&[&a_rc], &b_cr).unwrap();
    let expected_dot = a_rc.inner_product(&b_cr).unwrap();
    assert!((permuted_dots[0].real() - expected_dot.real()).abs() < 1.0e-12);

    let permuted_sub = b_cr
        .subtract_linear_combination(&[&a_rc], &[AnyScalar::new_real(1.0)])
        .unwrap();
    assert!(permuted_sub.maxabs().unwrap() < 1.0e-12);

    // 3. Same-ID indices differing by prime level or tags must be rejected as incompatible.
    let base = DynIndex::new_dyn(3);
    let primed = base.clone().prime();
    let tagged = DynIndex::new_with_size_and_tags(
        *base.id(),
        base.dim(),
        TagSet::from_tags(&["extra"]).unwrap(),
    );
    let t_base = IdxTensor::from_dense(vec![base], vec![1.0_f64, 2.0, 3.0]).unwrap();
    let t_primed = IdxTensor::from_dense(vec![primed], vec![1.0_f64, 2.0, 3.0]).unwrap();
    let t_tagged = IdxTensor::from_dense(vec![tagged], vec![1.0_f64, 2.0, 3.0]).unwrap();
    assert!(IdxTensor::linear_combination(
        &[&t_base, &t_primed],
        &[AnyScalar::new_real(1.0), AnyScalar::new_real(1.0)]
    )
    .is_err());
    assert!(t_base
        .subtract_linear_combination(&[&t_tagged], &[AnyScalar::new_real(1.0)])
        .is_err());
    assert!(t_base.orthogonalize_cgs2(&[&t_primed]).is_err());

    // 4. Empty/mismatched-length validation errors.
    assert!(IdxTensor::inner_products(&[], &t_base).unwrap().is_empty());
    assert!(IdxTensor::linear_combination(&[], &[]).is_err());
    assert!(IdxTensor::linear_combination(&[&t_base], &[]).is_err());
    assert!(t_base.subtract_linear_combination(&[&t_base], &[]).is_err());
    assert_eq!(
        t_base
            .subtract_linear_combination(&[], &[])
            .unwrap()
            .to_vec::<f64>()
            .unwrap(),
        vec![1.0, 2.0, 3.0]
    );
    let (unchanged, empty_h) = t_base.orthogonalize_cgs2(&[]).unwrap();
    assert!(empty_h.is_empty());
    assert_eq!(unchanged.to_vec::<f64>().unwrap(), vec![1.0, 2.0, 3.0]);

    // 5. Non-IdxTensor TensorVectorSpace implementor uses default fallback cleanly.
    let p0 = PlainVector {
        data: vec![1.0, 0.0, 0.0],
    };
    let p1 = PlainVector {
        data: vec![0.0, 1.0, 0.0],
    };
    let pw = PlainVector {
        data: vec![3.0, -4.0, 5.0],
    };
    let (p_orth, p_h) = pw.orthogonalize_cgs2(&[&p0, &p1]).unwrap();
    assert!((p_h[0].real() - 3.0).abs() < 1.0e-12);
    assert!((p_h[1].real() - (-4.0)).abs() < 1.0e-12);
    assert!((p_orth.data[0]).abs() < 1.0e-12);
    assert!((p_orth.data[1]).abs() < 1.0e-12);
    assert!((p_orth.data[2] - 5.0).abs() < 1.0e-12);
}
