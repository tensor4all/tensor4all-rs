use super::*;
use crate::index_like::IndexLike;
use crate::{TagSet, TensorContractionLike};
use num_complex::{Complex32, Complex64};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::sync::Arc;
use tensor4all_tensorbackend::{CpuBackend, CpuExecutionContext, ExecutionContext};

fn fresh_cpu_context() -> ExecutionContext {
    ExecutionContext::Cpu(Arc::new(CpuExecutionContext::from_backend(
        CpuBackend::with_threads(1).unwrap(),
    )))
}

/// Build a deterministic dense Hermitian matrix `H` of size `n x n` (column-major).
pub(super) fn random_hermitian_c64(n: usize, seed: u64) -> Vec<Complex64> {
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
pub(super) fn random_symmetric_f64(n: usize, seed: u64) -> Vec<f64> {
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
pub(super) fn dense_reference_expm_c64(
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
    let mut proj = vec![Complex64::new(0.0, 0.0); n];
    for k in 0..n {
        let mut s = Complex64::new(0.0, 0.0);
        for r in 0..n {
            s += u[r + n * k].conj() * v[r];
        }
        proj[k] = s * (exponent * decomp.eigenvalues[k]).exp();
    }
    let mut out = vec![Complex64::new(0.0, 0.0); n];
    for k in 0..n {
        let coeff = proj[k];
        for r in 0..n {
            out[r] += u[r + n * k] * coeff;
        }
    }
    out
}

/// Assert that every pair of vectors in `basis` is orthonormal to within `tol`,
/// using independent per-vector `inner_product` as the Gram oracle.
fn assert_basis_orthonormal(basis: &[IdxTensor], tol: f64) {
    assert!(!basis.is_empty());
    for (j, v_j) in basis.iter().enumerate() {
        for (i, v_i) in basis.iter().enumerate() {
            let dot = v_i.inner_product(v_j).unwrap();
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

    // The operator is applied to every basis vector. The zero tolerance cannot
    // be met, so the whole basis is built and the call then fails.
    for (op, exponent, initial) in [
        (&op_c64, Complex64::new(0.0, -2.0), &v_c64),
        (&op_f64, Complex64::new(-1.5, 0.0), &v_f64),
    ] {
        let mut basis = Vec::new();
        let result = hermitian_krylov_expm_multiply(
            |x: &IdxTensor| {
                basis.push(x.clone());
                Ok(op.contract_pair(x)?.replaceind(&ip, &i)?)
            },
            exponent,
            initial,
            &options,
        );
        assert!(result.is_err());
        assert_eq!(basis.len(), options.max_iter);
        assert_basis_orthonormal(&basis, 1.0e-13);
    }
}

#[test]
fn krylov_expm_matches_dense_reference_for_real_complex_retries_and_breakdown() {
    let n = 24usize;
    let i = DynIndex::new_dyn(n);
    let ip = DynIndex::new_dyn(n);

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

    // Real symmetric operator: real exponent stays real; complex exponent promotes.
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

    // Invariant-subspace breakdown: 3D invariant block inside a 12D space.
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

/// Independent per-vector reference for `linear_combination`.
fn reference_linear_combination(vectors: &[&IdxTensor], coeffs: &[AnyScalar]) -> IdxTensor {
    let mut acc = vectors[0].scale(coeffs[0].clone()).unwrap();
    for (v, c) in vectors[1..].iter().zip(&coeffs[1..]) {
        acc = acc.axpby(AnyScalar::new_real(1.0), v, c.clone()).unwrap();
    }
    acc
}

/// Independent per-vector reference for `subtract_linear_combination`.
fn reference_subtract_linear_combination(
    base: &IdxTensor,
    vectors: &[&IdxTensor],
    coeffs: &[AnyScalar],
) -> IdxTensor {
    let mut acc = base.clone();
    for (v, c) in vectors.iter().zip(coeffs.iter()) {
        acc = acc
            .axpby(
                AnyScalar::new_real(1.0),
                v,
                AnyScalar::new_real(0.0) - c.clone(),
            )
            .unwrap();
    }
    acc
}

#[test]
fn block_ops_match_independent_per_vector_oracle_across_shapes_and_dtypes() {
    // Representative lengths covering odd, pair, quad, tile-boundary, and multi-tile
    // sizes, and representative basis counts covering <4, ==4, and >4 columns.
    for len in [1usize, 2, 3, 4, 5, 7, 1023, 1024, 1025, 2051] {
        for m in [1usize, 3, 4, 5, 9] {
            let idx = DynIndex::new_dyn(len);
            let mut rng = ChaCha8Rng::seed_from_u64((len as u64) * 100 + m as u64);

            // Complex64 eager payloads compared against independent per-vector oracle.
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

            let dots = IdxTensor::inner_products(&refs, &w).unwrap();
            for (i, dot) in dots.iter().enumerate() {
                let ref_dot = basis_c64[i].inner_product(&w).unwrap();
                let diff = (Complex64::new(dot.real(), dot.imag())
                    - Complex64::new(ref_dot.real(), ref_dot.imag()))
                .norm();
                assert!(diff < 1.0e-11, "len={len} m={m} col={i} dot diff={diff:e}");
            }

            let lc = IdxTensor::linear_combination(&refs, &coeffs).unwrap();
            let lc_ref = reference_linear_combination(&refs, &coeffs);
            assert!(
                lc.sub(&lc_ref).unwrap().maxabs().unwrap() < 1.0e-11,
                "len={len} m={m} linear_combination mismatch"
            );

            let sub = w.subtract_linear_combination(&refs, &coeffs).unwrap();
            let sub_ref = reference_subtract_linear_combination(&w, &refs, &coeffs);
            assert!(
                sub.sub(&sub_ref).unwrap().maxabs().unwrap() < 1.0e-11,
                "len={len} m={m} subtract_linear_combination mismatch"
            );

            let (orth, h_any) = w.orthogonalize_cgs2(&refs).unwrap();
            let hook_result = w.try_orthogonalize_cgs2_complex(&refs).unwrap();
            if m < len {
                let (orth_c64, h_c64) = hook_result.expect(
                    "well-conditioned random vector with m < len should be admitted by CGS2 hook",
                );
                assert!(orth.sub(&orth_c64).unwrap().maxabs().unwrap() < 1.0e-13);
                for (a, b) in h_any.iter().zip(&h_c64) {
                    let diff = (Complex64::new(a.real(), a.imag()) - *b).norm();
                    assert!(diff < 1.0e-13);
                }
            } else {
                // The basis spans the space: only rounding noise may remain.
                let (orth, _) = hook_result.unwrap();
                assert!(orth.norm().unwrap() < 1.0e-12 * w.norm().unwrap());
            }
            for (col, v_col) in basis_c64.iter().enumerate() {
                if v_col.norm().unwrap() > 0.5 {
                    let residual_dot = v_col.inner_product(&orth).unwrap();
                    assert!(
                        Complex64::new(residual_dot.real(), residual_dot.imag()).norm()
                            < 1.0e-11 * w.norm().unwrap().max(1.0),
                        "len={len} m={m} col={col} not orthogonal after cgs2"
                    );
                }
            }
        }
    }

    // Cover f32, f64, Complex32 (including real->complex promotion on both
    // linear_combination and subtract_linear_combination) and rank-0 dense tensors.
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

    let complex_coeffs = [AnyScalar::new_real(2.0), AnyScalar::new_complex(0.0, 1.0)];
    let promoted_lc_c32 =
        IdxTensor::linear_combination(&[&a_f32, &b_f32], &complex_coeffs).unwrap();
    assert!(promoted_lc_c32.is_c32());
    for (k, val) in promoted_lc_c32
        .dense_host_values::<Complex32>()
        .unwrap()
        .iter()
        .enumerate()
    {
        assert!((*val - Complex32::new(2.0, k as f32)).norm() < 1.0e-5);
    }

    let promoted_sub_c32 = a_f32
        .subtract_linear_combination(&[&b_f32], &[AnyScalar::new_complex(0.5, -1.0)])
        .unwrap();
    assert!(promoted_sub_c32.is_c32());
    for (k, val) in promoted_sub_c32
        .dense_host_values::<Complex32>()
        .unwrap()
        .iter()
        .enumerate()
    {
        let expected = Complex32::new(1.0 - 0.5 * k as f32, k as f32);
        assert!((*val - expected).norm() < 1.0e-5);
    }

    let a_f64 = IdxTensor::from_dense(vec![idx.clone()], vec![1.0_f64; 13]).unwrap();
    let b_f64 = IdxTensor::from_dense(
        vec![idx.clone()],
        (0..13).map(|k| k as f64).collect::<Vec<_>>(),
    )
    .unwrap();
    let promoted_sub_c64 = a_f64
        .subtract_linear_combination(&[&b_f64], &[AnyScalar::new_complex(0.5, -1.0)])
        .unwrap();
    assert!(promoted_sub_c64.is_c64());
    let ref_sub_c64 = reference_subtract_linear_combination(
        &a_f64,
        &[&b_f64],
        &[AnyScalar::new_complex(0.5, -1.0)],
    );
    assert!(
        promoted_sub_c64
            .sub(&ref_sub_c64)
            .unwrap()
            .maxabs()
            .unwrap()
            < 1.0e-12
    );

    // Rank-0 dense tensors (logical length 1).
    let s0 = IdxTensor::from_dense(vec![], vec![Complex64::new(1.0, 2.0)]).unwrap();
    let s1 = IdxTensor::from_dense(vec![], vec![Complex64::new(3.0, -4.0)]).unwrap();
    let rank0_dot = IdxTensor::inner_products(&[&s0], &s1).unwrap();
    let ref_rank0_dot = s0.inner_product(&s1).unwrap();
    assert!(
        (Complex64::new(rank0_dot[0].real(), rank0_dot[0].imag())
            - Complex64::new(ref_rank0_dot.real(), ref_rank0_dot.imag()))
        .norm()
            < 1.0e-12
    );
    let rank0_sub = s1
        .subtract_linear_combination(&[&s0], &[AnyScalar::new_complex(0.5, 0.25)])
        .unwrap();
    let ref_rank0_sub =
        reference_subtract_linear_combination(&s1, &[&s0], &[AnyScalar::new_complex(0.5, 0.25)]);
    assert!(rank0_sub.sub(&ref_rank0_sub).unwrap().maxabs().unwrap() < 1.0e-12);
}

#[test]
fn regression_index_admission_rejects_mismatched_dims_and_duplicate_indices() {
    // Finding 1a: same ID/tags/prime in same order, swapped dimensions [2,3] vs [3,2]
    // (same element product = 6). Must fail identically to per-vector operations.
    let i2 = DynIndex::new_dyn(2);
    let j3 = DynIndex::new_dyn(3);
    let i3 = DynIndex::new_with_size_and_tags(*i2.id(), 3, i2.tags().clone());
    let j2 = DynIndex::new_with_size_and_tags(*j3.id(), 2, j3.tags().clone());
    let t_23 = IdxTensor::from_dense(vec![i2.clone(), j3.clone()], vec![1.0_f64; 6]).unwrap();
    let t_32 = IdxTensor::from_dense(vec![i3, j2], vec![2.0_f64; 6]).unwrap();

    assert!(t_23.inner_product(&t_32).is_err());
    assert!(IdxTensor::inner_products(&[&t_23], &t_32).is_err());
    assert!(t_23
        .subtract_linear_combination(&[&t_32], &[AnyScalar::new_real(1.0)])
        .is_err());
    assert!(IdxTensor::linear_combination(
        &[&t_23, &t_32],
        &[AnyScalar::new_real(1.0), AnyScalar::new_real(1.0)]
    )
    .is_err());
    assert!(t_23.orthogonalize_cgs2(&[&t_32]).is_err());
    assert!(t_23
        .try_orthogonalize_cgs2_complex(&[&t_32])
        .unwrap()
        .is_none());

    // Finding 1b: duplicate indices [i, i] produced by `replaceind(&j, &i)`.
    let a = DynIndex::new_dyn(2);
    let b = DynIndex::new_dyn(2);
    let dup = IdxTensor::from_dense(vec![a.clone(), b.clone()], vec![1.0_f64; 4])
        .unwrap()
        .replaceind(&b, &a)
        .unwrap();
    assert!(dup.inner_product(&dup).is_err());
    assert!(IdxTensor::inner_products(&[&dup], &dup).is_err());
    assert!(dup
        .subtract_linear_combination(&[&dup], &[AnyScalar::new_real(1.0)])
        .is_err());
    assert!(dup.orthogonalize_cgs2(&[&dup]).is_err());
    assert!(dup
        .try_orthogonalize_cgs2_complex(&[&dup])
        .unwrap()
        .is_none());
}

#[test]
fn regression_runtime_ownership_and_mixed_owned_unowned_operands() {
    // Finding 2a: dots and CGS2 scalars from a caller-owned CPU context must belong
    // to that context (passing `validate_context` and binding `.enable_grad()` there).
    let ctx1 = fresh_cpu_context();
    let ctx2 = fresh_cpu_context();
    let idx = DynIndex::new_dyn(2);

    let a_ctx1 = IdxTensor::from_dense_in(&ctx1, vec![idx.clone()], vec![1.0_f64, 2.0]).unwrap();
    let b_ctx1 = IdxTensor::from_dense_in(&ctx1, vec![idx.clone()], vec![3.0_f64, 4.0]).unwrap();

    let dots = IdxTensor::inner_products(&[&a_ctx1], &b_ctx1).unwrap();
    assert!((dots[0].real() - 11.0).abs() < 1.0e-12);
    dots[0]
        .as_tensor()
        .unwrap()
        .validate_context(&ctx1)
        .unwrap();
    assert!(dots[0]
        .as_tensor()
        .unwrap()
        .validate_context(&ctx2)
        .is_err());

    let (orth, proj) = b_ctx1.orthogonalize_cgs2(&[&a_ctx1]).unwrap();
    orth.validate_context(&ctx1).unwrap();
    proj[0]
        .as_tensor()
        .unwrap()
        .validate_context(&ctx1)
        .unwrap();

    let lc = IdxTensor::linear_combination(
        &[&a_ctx1, &b_ctx1],
        &[AnyScalar::new_real(2.0), AnyScalar::new_real(-1.0)],
    )
    .unwrap();
    lc.validate_context(&ctx1).unwrap();
    assert_eq!(lc.to_vec::<f64>().unwrap(), vec![-1.0, 0.0]);

    let sub = b_ctx1
        .subtract_linear_combination(&[&a_ctx1], &[AnyScalar::new_real(2.0)])
        .unwrap();
    sub.validate_context(&ctx1).unwrap();
    assert_eq!(sub.to_vec::<f64>().unwrap(), vec![1.0, 0.0]);

    let a_unit_ctx1 =
        IdxTensor::from_dense_in(&ctx1, vec![idx.clone()], vec![1.0_f64, 0.0]).unwrap();
    let (orth_c64, _) = b_ctx1
        .try_orthogonalize_cgs2_complex(&[&a_unit_ctx1])
        .unwrap()
        .expect("orthonormal caller-owned eager basis should be admitted");
    orth_c64.validate_context(&ctx1).unwrap();

    // Finding 2b: mixing runtime-free `Materialized` with non-default caller-owned
    // `Eager` must fall back and preserve the old context-mismatch error.
    let plain = IdxTensor::from_dense_compact(vec![idx.clone()], vec![3.0_f64, 4.0]).unwrap();
    assert!(a_ctx1
        .axpby(AnyScalar::new_real(1.0), &plain, AnyScalar::new_real(-1.0))
        .is_err());
    assert!(a_ctx1
        .subtract_linear_combination(&[&plain], &[AnyScalar::new_real(1.0)])
        .is_err());
    assert!(IdxTensor::linear_combination(
        &[&a_ctx1, &plain],
        &[AnyScalar::new_real(1.0), AnyScalar::new_real(-1.0)]
    )
    .is_err());
    assert!(a_ctx1
        .try_orthogonalize_cgs2_complex(&[&plain])
        .unwrap()
        .is_none());

    // Distinct eager contexts must also fall back and reject.
    let b_ctx2 = IdxTensor::from_dense_in(&ctx2, vec![idx], vec![3.0_f64, 4.0]).unwrap();
    assert!(IdxTensor::inner_products(&[&a_ctx1], &b_ctx2).is_err());
    assert!(a_ctx1
        .subtract_linear_combination(&[&b_ctx2], &[AnyScalar::new_real(1.0)])
        .is_err());
    assert!(a_ctx1
        .try_orthogonalize_cgs2_complex(&[&b_ctx2])
        .unwrap()
        .is_none());

    // Round-2 Finding 2: non-admitted strided `permute(&[1, 0])` views in a
    // caller-owned context must keep BOTH the residual and CGS2 projection
    // scalars in the operands' owning context (not the global default runtime).
    let r = DynIndex::new_dyn(2);
    let c = DynIndex::new_dyn(2);
    let e_strided =
        IdxTensor::from_dense_in(&ctx1, vec![r.clone(), c.clone()], vec![1.0, 0.0, 0.0, 0.0])
            .unwrap()
            .permute(&[1, 0])
            .unwrap();
    let w_strided = IdxTensor::from_dense_in(&ctx1, vec![r, c], vec![3.0, 4.0, 0.0, 0.0])
        .unwrap()
        .permute(&[1, 0])
        .unwrap();
    assert!(w_strided
        .try_orthogonalize_cgs2_complex(&[&e_strided])
        .unwrap()
        .is_none());
    let (strided_orth, strided_proj) = w_strided.orthogonalize_cgs2(&[&e_strided]).unwrap();
    strided_orth.validate_context(&ctx1).unwrap();
    assert!(strided_orth.validate_context(&ctx2).is_err());
    assert!((strided_proj[0].real() - 3.0).abs() < 1.0e-12);
    strided_proj[0]
        .as_tensor()
        .unwrap()
        .validate_context(&ctx1)
        .unwrap();
    assert!(strided_proj[0]
        .as_tensor()
        .unwrap()
        .validate_context(&ctx2)
        .is_err());
}

#[test]
fn regression_compact_f32_and_c32_retain_widened_arithmetic() {
    // Finding 3: compact `f32` `w=[0]`, `v=[1e-30]`, `c=1e40` must compute `-1e10`,
    // not `-inf`, matching `Storage::axpby`'s widened `f64` arithmetic.
    let idx = DynIndex::new_dyn(1);
    let w = IdxTensor::from_dense_compact(vec![idx.clone()], vec![0.0_f32]).unwrap();
    let v = IdxTensor::from_dense_compact(vec![idx.clone()], vec![1.0e-30_f32]).unwrap();
    let c_big = AnyScalar::new_real(1.0e40);

    let old = w
        .axpby(
            AnyScalar::new_real(1.0),
            &v,
            AnyScalar::new_real(0.0) - c_big.clone(),
        )
        .unwrap();
    let new = w
        .subtract_linear_combination(&[&v], std::slice::from_ref(&c_big))
        .unwrap();
    assert!(new.is_f32());
    let old_val = old.dense_host_values::<f32>().unwrap()[0];
    let new_val = new.dense_host_values::<f32>().unwrap()[0];
    assert!(new_val.is_finite(), "expected finite -1e10, got {new_val}");
    assert!((new_val - old_val).abs() <= 1.0e-5 * old_val.abs());

    // Underflowing wide coefficients: `v=[1e30]`, `c=1e-40` -> `-1e-10` and
    // `c=1e-50` (rounds to zero in f32) -> `-1e-20`.
    let v_big = IdxTensor::from_dense_compact(vec![idx.clone()], vec![1.0e30_f32]).unwrap();
    let c_tiny = AnyScalar::new_real(1.0e-40);
    let new_tiny = w.subtract_linear_combination(&[&v_big], &[c_tiny]).unwrap();
    let val_tiny = new_tiny.dense_host_values::<f32>().unwrap()[0];
    assert!((val_tiny - (-1.0e-10_f32)).abs() < 1.0e-15);

    let c_underflow = AnyScalar::new_real(1.0e-50);
    let new_underflow = w
        .subtract_linear_combination(&[&v_big], &[c_underflow])
        .unwrap();
    let val_underflow = new_underflow.dense_host_values::<f32>().unwrap()[0];
    assert!((val_underflow - (-1.0e-20_f32)).abs() < 1.0e-25);

    // Compact Complex32 with wide complex coefficient.
    let wc =
        IdxTensor::from_dense_compact(vec![idx.clone()], vec![Complex32::new(0.0, 0.0)]).unwrap();
    let vc = IdxTensor::from_dense_compact(vec![idx.clone()], vec![Complex32::new(1.0e-30, 0.0)])
        .unwrap();
    let cc = AnyScalar::new_complex(1.0e40, -2.0e40);
    let new_c32 = wc.subtract_linear_combination(&[&vc], &[cc]).unwrap();
    assert!(new_c32.is_c32());
    let z = new_c32.dense_host_values::<Complex32>().unwrap()[0];
    assert!(z.re.is_finite() && z.im.is_finite());
    assert!((z - Complex32::new(-1.0e10, 2.0e10)).norm() < 1.0e5);

    // Compact f32 promoted to Complex32 with wide complex coefficient.
    let prom = w
        .subtract_linear_combination(&[&v], &[AnyScalar::new_complex(0.0, 1.0e40)])
        .unwrap();
    assert!(prom.is_c32());
    let zp = prom.dense_host_values::<Complex32>().unwrap()[0];
    assert!((zp - Complex32::new(0.0, -1.0e10)).norm() < 1.0e5);

    // Eager f32 with out-of-range coefficient falls back cleanly to eager `axpby`.
    let w_eager = IdxTensor::from_dense(vec![idx.clone()], vec![0.0_f32]).unwrap();
    let v_eager = IdxTensor::from_dense(vec![idx], vec![1.0e-30_f32]).unwrap();
    let eager_old = w_eager
        .axpby(
            AnyScalar::new_real(1.0),
            &v_eager,
            AnyScalar::new_real(0.0) - c_big.clone(),
        )
        .unwrap();
    let eager_new = w_eager
        .subtract_linear_combination(&[&v_eager], &[c_big])
        .unwrap();
    assert_eq!(
        eager_new.to_vec::<f32>().unwrap()[0].to_bits(),
        eager_old.to_vec::<f32>().unwrap()[0].to_bits()
    );
}

#[test]
fn regression_extreme_complex_cancellation_avoids_nan() {
    // Finding 4: four length-4 Complex64 vectors alternating `1e308 ± 1e308i`
    // with coefficients alternating `0.6 ± 0.6i`. Each product is finite (±1.2e308i)
    // and cancels to exact zero.
    let idx = DynIndex::new_dyn(4);
    let v_pos = IdxTensor::from_dense(vec![idx.clone()], vec![Complex64::new(1.0e308, 1.0e308); 4])
        .unwrap();
    let v_neg = IdxTensor::from_dense(
        vec![idx.clone()],
        vec![Complex64::new(1.0e308, -1.0e308); 4],
    )
    .unwrap();
    let zero = IdxTensor::from_dense(vec![idx], vec![Complex64::new(0.0, 0.0); 4]).unwrap();

    let vecs = [&v_pos, &v_neg, &v_pos, &v_neg];
    let coeffs = [
        AnyScalar::new_complex(0.6, 0.6),
        AnyScalar::new_complex(0.6, -0.6),
        AnyScalar::new_complex(0.6, 0.6),
        AnyScalar::new_complex(0.6, -0.6),
    ];

    let lc = IdxTensor::linear_combination(&vecs, &coeffs).unwrap();
    let lc_ref = reference_linear_combination(&vecs, &coeffs);
    for (actual, expected) in lc
        .to_vec::<Complex64>()
        .unwrap()
        .iter()
        .zip(lc_ref.to_vec::<Complex64>().unwrap().iter())
    {
        assert!(
            actual.re.is_finite() && actual.im.is_finite(),
            "got {actual:?}"
        );
        assert_eq!(*actual, *expected);
        assert_eq!(*actual, Complex64::new(0.0, 0.0));
    }

    let sub = zero.subtract_linear_combination(&vecs, &coeffs).unwrap();
    for actual in sub.to_vec::<Complex64>().unwrap() {
        assert!(
            actual.re.is_finite() && actual.im.is_finite(),
            "got {actual:?}"
        );
        assert_eq!(actual, Complex64::new(0.0, 0.0));
    }
}

#[test]
fn regression_strict_zero_hermitian_tol_identity_preserves_cancellation() {
    // Finding 5: single-element Complex64 `[0.6 + 0.8i]` on identity with
    // `hermitian_tol: 0.0` must give exact `1 + 0i` diagonal projection and converge.
    let idx = DynIndex::new_dyn(1);
    let v = IdxTensor::from_dense(vec![idx], vec![Complex64::new(0.6, 0.8)]).unwrap();
    let exp_opts = HermitianKrylovExpmOptions {
        hermitian_tol: 0.0,
        ..Default::default()
    };
    let exp_res = hermitian_krylov_expm_multiply(
        |x: &IdxTensor| Ok(x.clone()),
        Complex64::new(0.0, 1.0),
        &v,
        &exp_opts,
    )
    .unwrap();
    assert!(exp_res.converged);
    assert_eq!(exp_res.iterations, 1);
    assert_eq!(exp_res.matvecs, 1);
    assert_eq!(exp_res.error_estimate, 0.0);
    let actual = exp_res.output.to_vec::<Complex64>().unwrap()[0];
    let expected = Complex64::new(0.6, 0.8) * Complex64::new(0.0, 1.0).exp();
    assert!((actual - expected).norm() < 1.0e-14);

    let lanczos_res = hermitian_lanczos_lowest_eigenpair(
        |x: &IdxTensor| Ok(x.clone()),
        &v,
        &HermitianLanczosOptions {
            hermitian_tol: 0.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(lanczos_res.converged);
    assert!((lanczos_res.eigenvalue - 1.0).abs() < 1.0e-14);

    // Non-breakdown 4D Hermitian diagonal case with exact binary-representable
    // unit vector and `hermitian_tol: 0.0`, exercising the admitted CGS2 fast
    // path on step 0 with exact cancellation.
    let i4 = DynIndex::new_dyn(4);
    let v4 = IdxTensor::from_dense(
        vec![i4.clone()],
        vec![
            Complex64::new(0.0, 0.5),
            Complex64::new(0.5, 0.0),
            Complex64::new(0.0, -0.5),
            Complex64::new(0.5, 0.0),
        ],
    )
    .unwrap();
    let exp4_res = hermitian_krylov_expm_multiply(
        |x: &IdxTensor| {
            let vals = x.to_vec::<Complex64>()?;
            Ok(IdxTensor::from_dense(
                vec![i4.clone()],
                vec![
                    vals[0],
                    vals[1] * Complex64::new(2.0, 0.0),
                    vals[2],
                    vals[3] * Complex64::new(2.0, 0.0),
                ],
            )?)
        },
        Complex64::new(0.0, 1.0),
        &v4,
        &exp_opts,
    )
    .unwrap();
    assert!(exp4_res.converged);
    let out4 = exp4_res.output.to_vec::<Complex64>().unwrap();
    let e1 = Complex64::new(0.0, 1.0).exp();
    let e2 = Complex64::new(0.0, 2.0).exp();
    assert!((out4[0] - Complex64::new(0.0, 0.5) * e1).norm() < 1.0e-13);
    assert!((out4[1] - Complex64::new(0.5, 0.0) * e2).norm() < 1.0e-13);
    assert!((out4[2] - Complex64::new(0.0, -0.5) * e1).norm() < 1.0e-13);
    assert!((out4[3] - Complex64::new(0.5, 0.0) * e2).norm() < 1.0e-13);
}

#[test]
fn regression_generic_mgs2_fallback_and_nearly_dependent_dense_solver() {
    // Finding 6a: exact binary64 near-dependent example on `PlainVector`:
    // `e = 2^-52`, `v0 = (1,0,0)`, `v1 = (e,1,0)`, `w = (2^104, 0, 1e-20)`.
    // The generic Hermitian solver fallback must preserve MGS2 and return `(0, 0, 1e-20)`.
    let eps = 2.0_f64.powi(-52);
    let v0 = PlainVector {
        data: vec![1.0, 0.0, 0.0],
    };
    let v1 = PlainVector {
        data: vec![eps, 1.0, 0.0],
    };
    let w = PlainVector {
        data: vec![2.0_f64.powi(104), 0.0, 1.0e-20],
    };
    let (orth, h_col) = orthogonalize_hermitian_two_pass(w, &[v0, v1], "test").unwrap();
    assert_eq!(orth.data, vec![0.0, 0.0, 1.0e-20]);
    assert_eq!(h_col[0], Complex64::new(2.0_f64.powi(104), 0.0));

    // Finding 6b: admitted dense IdxTensor path on a strongly scale-separated
    // nearly-degenerate Hermitian operator (eigenvalues spanning 1e-6 to 1e3 with
    // closely clustered modes and tiny components) still matches dense expm & Lanczos.
    let n = 10usize;
    let i = DynIndex::new_dyn(n);
    let ip = DynIndex::new_dyn(n);
    let diag = [
        -1.0e3,
        -1.0e3 + 1.0e-6,
        -1.0,
        -1.0 + 1.0e-7,
        0.0,
        1.0e-8,
        1.0,
        10.0,
        100.0,
        1.0e3,
    ];
    let mut h_dense = vec![Complex64::new(0.0, 0.0); n * n];
    for (k, &d) in diag.iter().enumerate() {
        h_dense[k + n * k] = Complex64::new(d, 0.0);
    }
    // Mix via a tiny Hermitian perturbation to couple modes while keeping the cluster tight.
    for k in 0..(n - 1) {
        let off = Complex64::new(1.0e-4, 2.0e-4);
        h_dense[k + n * (k + 1)] = off;
        h_dense[(k + 1) + n * k] = off.conj();
    }
    let op = IdxTensor::from_dense(vec![ip.clone(), i.clone()], h_dense.clone()).unwrap();
    let v_data: Vec<Complex64> = (0..n)
        .map(|k| Complex64::new(10.0_f64.powi(-(k as i32)), (k as f64) * 1.0e-3))
        .collect();
    let v = IdxTensor::from_dense(vec![i.clone()], v_data.clone()).unwrap();

    let exponent = Complex64::new(0.0, -0.05);
    let expm_res = hermitian_krylov_expm_multiply(
        |x: &IdxTensor| Ok(op.contract_pair(x)?.replaceind(&ip, &i)?),
        exponent,
        &v,
        &HermitianKrylovExpmOptions {
            max_iter: 10,
            tol: 1.0e-11,
            max_time_splits: 16,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(expm_res.converged);
    let expected = IdxTensor::from_dense(
        vec![i.clone()],
        dense_reference_expm_c64(&h_dense, n, exponent, &v_data),
    )
    .unwrap();
    let err = expm_res.output.sub(&expected).unwrap().maxabs().unwrap();
    assert!(
        err < 1.0e-9 * expected.maxabs().unwrap().max(1.0),
        "scale-separated dense expm error: {err:e}"
    );

    let lanczos_res = hermitian_lanczos_lowest_eigenpair(
        |x: &IdxTensor| Ok(op.contract_pair(x)?.replaceind(&ip, &i)?),
        &v,
        &HermitianLanczosOptions {
            max_iter: 10,
            rtol: 1.0e-10,
            atol: 1.0e-10,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(lanczos_res.converged);
    let decomp = op.hermitian_eigendecomposition(1.0e-12).unwrap();
    let min_ev = decomp
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    assert!((lanczos_res.eigenvalue - min_ev).abs() < 1.0e-7);

    // Finding 6c / Round-2 Non-blocking 2: `f32` and `Complex32`
    // `try_orthogonalize_cgs2_complex` accumulate Pass 1 + Pass 2 projections
    // in `Complex64`, matching the exact widened reference and strictly
    // differing from the narrow `f32`/`Complex32` rounded sum.
    let i2 = DynIndex::new_dyn(2);
    // Use an orthogonal component of 1e6 so `try_orthogonalize_cgs2_complex`
    // passes the severe-cancellation reliability check while still producing a
    // pass-2 correction below 1 ULP of pass-1 in `f32`.
    let v_f32 =
        IdxTensor::from_dense(vec![i2.clone()], vec![1.0_f32 - 2.0_f32.powi(-20), 0.0]).unwrap();
    let w_f32 = IdxTensor::from_dense(vec![i2.clone()], vec![1.0e7_f32, 1.0e6_f32]).unwrap();
    let (_, h_f32_c64) = w_f32
        .try_orthogonalize_cgs2_complex(&[&v_f32])
        .unwrap()
        .expect("well-conditioned f32 input should be admitted by CGS2 hook");
    let pass1_f32 = v_f32.inner_product(&w_f32).unwrap();
    let w1_f32 = w_f32
        .axpby(
            AnyScalar::new_real(1.0),
            &v_f32,
            AnyScalar::new_real(0.0) - pass1_f32.clone(),
        )
        .unwrap();
    let pass2_f32 = v_f32.inner_product(&w1_f32).unwrap();
    let expected_widened_f32 =
        Complex64::new(pass1_f32.real(), 0.0) + Complex64::new(pass2_f32.real(), 0.0);
    let narrowed_f32 = Complex64::new(
        f64::from((pass1_f32.real() as f32) + (pass2_f32.real() as f32)),
        0.0,
    );
    assert_ne!(expected_widened_f32, narrowed_f32);
    assert_eq!(h_f32_c64[0], expected_widened_f32);
    assert_ne!(h_f32_c64[0], narrowed_f32);

    // Complex32 equivalent.
    let v_c32 = IdxTensor::from_dense(
        vec![i2.clone()],
        vec![
            Complex32::new(1.0_f32 - 2.0_f32.powi(-20), 0.0),
            Complex32::new(0.0, 0.0),
        ],
    )
    .unwrap();
    let w_c32 = IdxTensor::from_dense(
        vec![i2],
        vec![Complex32::new(1.0e7, -1.0e7), Complex32::new(1.0e6, 1.0e6)],
    )
    .unwrap();
    let (_, h_c32_c64) = w_c32
        .try_orthogonalize_cgs2_complex(&[&v_c32])
        .unwrap()
        .expect("well-conditioned Complex32 input should be admitted by CGS2 hook");
    let pass1_c32 = v_c32.inner_product(&w_c32).unwrap();
    let w1_c32 = w_c32
        .axpby(
            AnyScalar::new_real(1.0),
            &v_c32,
            AnyScalar::new_real(0.0) - pass1_c32.clone(),
        )
        .unwrap();
    let pass2_c32 = v_c32.inner_product(&w1_c32).unwrap();
    let expected_widened_c32 = Complex64::new(pass1_c32.real(), pass1_c32.imag())
        + Complex64::new(pass2_c32.real(), pass2_c32.imag());
    let narrowed_c32 = Complex64::new(
        f64::from((pass1_c32.real() as f32) + (pass2_c32.real() as f32)),
        f64::from((pass1_c32.imag() as f32) + (pass2_c32.imag() as f32)),
    );
    assert_ne!(expected_widened_c32, narrowed_c32);
    assert_eq!(h_c32_c64[0], expected_widened_c32);
    assert_ne!(h_c32_c64[0], narrowed_c32);
}

#[test]
fn regression_dense_near_breakdown_falls_back_to_mgs2_for_expm_lanczos_and_primitive() {
    // Round-2 Finding 1a: scaled 2x2 Hermitian diagonal operator on an exact
    // 2D invariant subspace (`v = [1, 7]`, `A(x) = [1e30*x[0], 6e30*x[1]]`,
    // exponent `1e-30`). The reliability guard declines CGS2 at near-breakdown
    // so MGS2 cancels the second-step residual cleanly and both expm and
    // Lanczos converge.
    let i2 = DynIndex::new_dyn(2);
    let v0 = IdxTensor::from_dense(vec![i2.clone()], vec![1.0_f64, 7.0]).unwrap();
    let apply_scaled = |x: &IdxTensor| {
        let vals = x.to_vec::<f64>()?;
        Ok(IdxTensor::from_dense(
            vec![i2.clone()],
            vec![1.0e30 * vals[0], 6.0e30 * vals[1]],
        )?)
    };

    let exp_opts = HermitianKrylovExpmOptions {
        max_iter: 2,
        max_time_splits: 1,
        tol: 1.0e-10,
        ..Default::default()
    };
    let exp_res =
        hermitian_krylov_expm_multiply(apply_scaled, Complex64::new(1.0e-30, 0.0), &v0, &exp_opts)
            .unwrap();
    assert!(exp_res.converged);
    assert_eq!(exp_res.iterations, 2);
    assert_eq!(exp_res.matvecs, 2);
    assert_eq!(exp_res.time_splits, 1);
    assert_eq!(exp_res.error_estimate, 0.0);
    let actual = exp_res.output.to_vec::<f64>().unwrap();
    let expected = [1.0_f64.exp(), 7.0 * 6.0_f64.exp()];
    for (a, e) in actual.iter().zip(expected.iter()) {
        assert!(
            (a - e).abs() <= 1.0e-12 * e.abs(),
            "actual={a} expected={e}"
        );
    }

    // Lanczos shares `orthogonalize_hermitian_two_pass` and also converges cleanly.
    let lanczos_res = hermitian_lanczos_lowest_eigenpair(
        apply_scaled,
        &v0,
        &HermitianLanczosOptions {
            max_iter: 2,
            rtol: 1.0e-10,
            atol: 1.0e-10,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(lanczos_res.converged);
    assert!(
        (lanczos_res.eigenvalue - 1.0e30).abs() <= 1.0e-12 * 1.0e30,
        "eigenvalue={}",
        lanczos_res.eigenvalue
    );

    // Round-2 Finding 1b: admitted dense `IdxTensor` near-breakdown primitive
    // `v0=(1,0,0)`, `v1=(2^-52,1,0)`, `w=(2^104,0,1e-20)`. The dense CGS2 hook
    // must switch to MGS2 and return exact `(0, 0, 1e-20)`.
    let i3 = DynIndex::new_dyn(3);
    let eps = 2.0_f64.powi(-52);
    let d_v0 = IdxTensor::from_dense(vec![i3.clone()], vec![1.0_f64, 0.0, 0.0]).unwrap();
    let d_v1 = IdxTensor::from_dense(vec![i3.clone()], vec![eps, 1.0, 0.0]).unwrap();
    let d_w = IdxTensor::from_dense(vec![i3], vec![2.0_f64.powi(104), 0.0, 1.0e-20]).unwrap();
    let (hook, _) = d_w
        .try_orthogonalize_cgs2_complex(&[&d_v0, &d_v1])
        .unwrap()
        .unwrap();
    assert_eq!(hook.to_vec::<f64>().unwrap(), vec![0.0, 0.0, 1.0e-20]);
    let (orth_dense, h_dense) =
        orthogonalize_hermitian_two_pass(d_w, &[d_v0, d_v1], "test").unwrap();
    assert_eq!(orth_dense.to_vec::<f64>().unwrap(), vec![0.0, 0.0, 1.0e-20]);
    assert_eq!(h_dense[0], Complex64::new(2.0_f64.powi(104), 0.0));
}

#[test]
fn regression_real_to_complex_promotion_and_nonfinite_parity() {
    // Round-2 Finding 3a: real `a=[+inf]`, `b=[1.0]` with mixed `[1.0, i]` must
    // yield `inf + 1i`, matching per-vector `scale`/`axpby` (not `inf + NaN*i`).
    let i1 = DynIndex::new_dyn(1);
    let a_inf = IdxTensor::from_dense(vec![i1.clone()], vec![f64::INFINITY]).unwrap();
    let b_one = IdxTensor::from_dense(vec![i1.clone()], vec![1.0_f64]).unwrap();
    let mixed_coeffs = [AnyScalar::new_real(1.0), AnyScalar::new_complex(0.0, 1.0)];

    let lc_inf = IdxTensor::linear_combination(&[&a_inf, &b_one], &mixed_coeffs).unwrap();
    let lc_inf_ref = reference_linear_combination(&[&a_inf, &b_one], &mixed_coeffs);
    assert_eq!(
        lc_inf.to_vec::<Complex64>().unwrap(),
        lc_inf_ref.to_vec::<Complex64>().unwrap()
    );
    assert_eq!(
        lc_inf.to_vec::<Complex64>().unwrap(),
        vec![Complex64::new(f64::INFINITY, 1.0)]
    );

    let sub_inf = a_inf
        .subtract_linear_combination(&[&b_one], &[AnyScalar::new_complex(0.0, -1.0)])
        .unwrap();
    let sub_inf_ref = reference_subtract_linear_combination(
        &a_inf,
        &[&b_one],
        &[AnyScalar::new_complex(0.0, -1.0)],
    );
    assert_eq!(
        sub_inf.to_vec::<Complex64>().unwrap(),
        sub_inf_ref.to_vec::<Complex64>().unwrap()
    );

    // Round-2 Finding 3b: eager f32 `[1]`, `[1e-30]` with `[1, 1e40+0i]` matches
    // the per-vector oracle bit-for-bit (including NaN component semantics).
    let a_f32 = IdxTensor::from_dense(vec![i1.clone()], vec![1.0_f32]).unwrap();
    let b_f32 = IdxTensor::from_dense(vec![i1], vec![1.0e-30_f32]).unwrap();
    let big_c_coeffs = [
        AnyScalar::new_real(1.0),
        AnyScalar::new_complex(1.0e40, 0.0),
    ];
    let assert_c32_eq = |actual: Complex32, expected: Complex32| {
        assert_eq!(actual.re.is_nan(), expected.re.is_nan());
        assert_eq!(actual.im.is_nan(), expected.im.is_nan());
        if !expected.re.is_nan() {
            assert_eq!(actual.re.to_bits(), expected.re.to_bits());
        }
        if !expected.im.is_nan() {
            assert_eq!(actual.im.to_bits(), expected.im.to_bits());
        }
    };
    let lc_big = IdxTensor::linear_combination(&[&a_f32, &b_f32], &big_c_coeffs).unwrap();
    let lc_big_ref = reference_linear_combination(&[&a_f32, &b_f32], &big_c_coeffs);
    assert_c32_eq(
        lc_big.to_vec::<Complex32>().unwrap()[0],
        lc_big_ref.to_vec::<Complex32>().unwrap()[0],
    );
    let sub_big = a_f32
        .subtract_linear_combination(&[&b_f32], &[AnyScalar::new_complex(1.0e40, 0.0)])
        .unwrap();
    let sub_big_ref = reference_subtract_linear_combination(
        &a_f32,
        &[&b_f32],
        &[AnyScalar::new_complex(1.0e40, 0.0)],
    );
    assert_c32_eq(
        sub_big.to_vec::<Complex32>().unwrap()[0],
        sub_big_ref.to_vec::<Complex32>().unwrap()[0],
    );

    // Independent per-vector oracle parity across eager f32, Complex32, and f64
    // promotion (mixed real & complex coefficients, multiple lengths & columns).
    for len in [1usize, 4, 5, 1025] {
        for m in [1usize, 4, 5] {
            let idx = DynIndex::new_dyn(len);
            let mut rng = ChaCha8Rng::seed_from_u64((len as u64) * 31 + m as u64);

            let f32_vecs: Vec<IdxTensor> = (0..m)
                .map(|_| {
                    let data: Vec<f32> = (0..len).map(|_| rng.random_range(-1.0..1.0)).collect();
                    IdxTensor::from_dense(vec![idx.clone()], data).unwrap()
                })
                .collect();
            let c32_vecs: Vec<IdxTensor> = (0..m)
                .map(|_| {
                    let data: Vec<Complex32> = (0..len)
                        .map(|_| {
                            Complex32::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0))
                        })
                        .collect();
                    IdxTensor::from_dense(vec![idx.clone()], data).unwrap()
                })
                .collect();
            let f64_vecs: Vec<IdxTensor> = (0..m)
                .map(|_| {
                    let data: Vec<f64> = (0..len).map(|_| rng.random_range(-1.0..1.0)).collect();
                    IdxTensor::from_dense(vec![idx.clone()], data).unwrap()
                })
                .collect();
            let coeffs: Vec<AnyScalar> = (0..m)
                .map(|k| {
                    if k % 2 == 0 && m > 1 {
                        AnyScalar::new_real(rng.random_range(-1.0..1.0))
                    } else {
                        AnyScalar::new_complex(
                            rng.random_range(-1.0..1.0),
                            rng.random_range(-1.0..1.0),
                        )
                    }
                })
                .collect();

            let f32_refs: Vec<&IdxTensor> = f32_vecs.iter().collect();
            let lc_f32 = IdxTensor::linear_combination(&f32_refs, &coeffs).unwrap();
            let lc_f32_ref = reference_linear_combination(&f32_refs, &coeffs);
            assert!(lc_f32.is_c32());
            assert!(lc_f32.sub(&lc_f32_ref).unwrap().maxabs().unwrap() < 1.0e-4);
            let sub_f32 = f32_vecs[0]
                .subtract_linear_combination(&f32_refs, &coeffs)
                .unwrap();
            let sub_f32_ref =
                reference_subtract_linear_combination(&f32_vecs[0], &f32_refs, &coeffs);
            assert!(sub_f32.is_c32());
            assert!(sub_f32.sub(&sub_f32_ref).unwrap().maxabs().unwrap() < 1.0e-4);

            let c32_refs: Vec<&IdxTensor> = c32_vecs.iter().collect();
            let lc_c32 = IdxTensor::linear_combination(&c32_refs, &coeffs).unwrap();
            let lc_c32_ref = reference_linear_combination(&c32_refs, &coeffs);
            assert!(lc_c32.is_c32());
            assert!(lc_c32.sub(&lc_c32_ref).unwrap().maxabs().unwrap() < 1.0e-4);
            let sub_c32 = c32_vecs[0]
                .subtract_linear_combination(&c32_refs, &coeffs)
                .unwrap();
            let sub_c32_ref =
                reference_subtract_linear_combination(&c32_vecs[0], &c32_refs, &coeffs);
            assert!(sub_c32.is_c32());
            assert!(sub_c32.sub(&sub_c32_ref).unwrap().maxabs().unwrap() < 1.0e-4);

            let f64_refs: Vec<&IdxTensor> = f64_vecs.iter().collect();
            let lc_f64 = IdxTensor::linear_combination(&f64_refs, &coeffs).unwrap();
            let lc_f64_ref = reference_linear_combination(&f64_refs, &coeffs);
            assert!(lc_f64.is_c64());
            assert!(lc_f64.sub(&lc_f64_ref).unwrap().maxabs().unwrap() < 1.0e-11);
            let sub_f64 = f64_vecs[0]
                .subtract_linear_combination(&f64_refs, &coeffs)
                .unwrap();
            let sub_f64_ref =
                reference_subtract_linear_combination(&f64_vecs[0], &f64_refs, &coeffs);
            assert!(sub_f64.is_c64());
            assert!(sub_f64.sub(&sub_f64_ref).unwrap().maxabs().unwrap() < 1.0e-11);
        }
    }
}

#[test]
fn regression_malformed_cgs2_hook_returns_operation_error() {
    // Round-2 Finding 4: custom `TensorVectorSpace` hook returning wrong number
    // of projections (too short or too long) must return `KrylovError::Operation`
    // rather than panicking or corrupting the projected column.
    #[derive(Clone, Debug)]
    struct MalformedHookVector {
        inner: PlainVector,
        extra_projections: isize,
    }

    impl crate::TensorErrorType for MalformedHookVector {
        type Error = crate::TensorVectorSpaceError;
    }

    impl TensorVectorSpace for MalformedHookVector {
        fn norm_squared(&self) -> std::result::Result<f64, Self::Error> {
            self.inner.norm_squared()
        }

        fn norm(&self) -> std::result::Result<f64, Self::Error> {
            self.inner.norm()
        }

        fn axpby(
            &self,
            a: AnyScalar,
            other: &Self,
            b: AnyScalar,
        ) -> std::result::Result<Self, Self::Error> {
            Ok(Self {
                inner: self.inner.axpby(a, &other.inner, b)?,
                extra_projections: self.extra_projections,
            })
        }

        fn scale(&self, scalar: AnyScalar) -> std::result::Result<Self, Self::Error> {
            Ok(Self {
                inner: self.inner.scale(scalar)?,
                extra_projections: self.extra_projections,
            })
        }

        fn inner_product(&self, other: &Self) -> std::result::Result<AnyScalar, Self::Error> {
            self.inner.inner_product(&other.inner)
        }

        fn is_single_precision(&self) -> bool {
            self.inner.is_single_precision()
        }

        fn is_complex(&self) -> bool {
            self.inner.is_complex()
        }

        fn maxabs(&self) -> std::result::Result<f64, Self::Error> {
            self.inner.maxabs()
        }

        fn try_orthogonalize_cgs2_complex(
            &self,
            basis: &[&Self],
        ) -> std::result::Result<Option<(Self, Vec<Complex64>)>, Self::Error> {
            let bad_len = basis.len().saturating_add_signed(self.extra_projections);
            Ok(Some((
                self.clone(),
                vec![Complex64::new(0.0, 0.0); bad_len],
            )))
        }
    }

    for extra in [-1isize, 1isize] {
        let v = MalformedHookVector {
            inner: PlainVector { data: vec![1.0] },
            extra_projections: extra,
        };
        let exp_err = hermitian_krylov_expm_multiply(
            |x: &MalformedHookVector| Ok(x.clone()),
            Complex64::new(1.0, 0.0),
            &v,
            &HermitianKrylovExpmOptions::default(),
        )
        .unwrap_err();
        assert!(
            matches!(exp_err, KrylovError::Operation { .. }),
            "extra={extra}: expected Operation error, got {exp_err:?}"
        );

        let lanczos_err = hermitian_lanczos_lowest_eigenpair(
            |x: &MalformedHookVector| Ok(x.clone()),
            &v,
            &HermitianLanczosOptions::default(),
        )
        .unwrap_err();
        assert!(
            matches!(lanczos_err, KrylovError::Operation { .. }),
            "extra={extra}: expected Operation error, got {lanczos_err:?}"
        );
    }
}

#[test]
fn regression_dot_tail_reduction_matches_single_and_four_column_kernels() {
    // Round-2 Non-blocking 1: 1-column and 4-column dot kernels must use the
    // exact same tail reduction order so unrelated columns cannot change a dot.
    let i5 = DynIndex::new_dyn(5);
    let a = IdxTensor::from_dense(vec![i5.clone()], vec![1.0_f64; 5]).unwrap();
    let w = IdxTensor::from_dense(vec![i5], vec![1.0e16_f64, -1.0e16, 0.0, 0.0, 1.0]).unwrap();

    let single_scalar = a.inner_product(&w).unwrap().real();
    let one_col = IdxTensor::inner_products(&[&a], &w).unwrap()[0].real();
    let four_cols: Vec<f64> = IdxTensor::inner_products(&[&a, &a, &a, &a], &w)
        .unwrap()
        .into_iter()
        .map(|s| s.real())
        .collect();

    assert_eq!(single_scalar, 1.0);
    assert_eq!(one_col, 1.0);
    assert_eq!(four_cols, vec![1.0, 1.0, 1.0, 1.0]);
}

#[test]
fn block_ops_fallback_branches_ad_permutations_structured_mixed_dtypes_and_aliasing() {
    // 1. Tracked AD tensors & scalars preserve gradient tracking AND produce exact gradients.
    let i = DynIndex::new_dyn(3);
    let e0 = IdxTensor::from_dense(vec![i.clone()], vec![1.0_f64, 0.0, 0.0]).unwrap();
    let tracked_w = IdxTensor::from_dense(vec![i.clone()], vec![2.0_f64, 3.0, 4.0])
        .unwrap()
        .enable_grad()
        .unwrap();
    let dots = IdxTensor::inner_products(&[&e0], &tracked_w).unwrap();
    assert!(dots[0].tracks_grad());
    assert!((dots[0].real() - 2.0).abs() < 1.0e-12);
    dots[0].as_tensor().unwrap().backward().unwrap();
    let w_grad = tracked_w.grad().unwrap().unwrap().to_vec::<f64>().unwrap();
    assert_eq!(w_grad, vec![1.0, 0.0, 0.0]);

    let tracked_w2 = IdxTensor::from_dense(vec![i.clone()], vec![2.0_f64, 3.0, 4.0])
        .unwrap()
        .enable_grad()
        .unwrap();
    let (orth, proj) = tracked_w2.orthogonalize_cgs2(&[&e0]).unwrap();
    assert!(orth.tracks_grad());
    assert!(proj[0].tracks_grad());
    assert!((orth.to_vec::<f64>().unwrap()[0]).abs() < 1.0e-12);
    assert!(tracked_w2
        .try_orthogonalize_cgs2_complex(&[&e0])
        .unwrap()
        .is_none());

    let tracked_coeff = AnyScalar::new_real(2.5).enable_grad().unwrap();
    let lc_tracked = IdxTensor::linear_combination(&[&e0], &[tracked_coeff]).unwrap();
    assert!(lc_tracked.tracks_grad());

    // 2. Permuted index orders: both rectangular (2x3 vs 3x2) and equal-shape (2x2 vs 2x2).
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
    assert!((permuted_dots[0].real() - a_rc.inner_product(&b_cr).unwrap().real()).abs() < 1.0e-12);
    let permuted_sub = b_cr
        .subtract_linear_combination(&[&a_rc], &[AnyScalar::new_real(1.0)])
        .unwrap();
    assert!(permuted_sub.maxabs().unwrap() < 1.0e-12);

    let s0 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let sq_01 =
        IdxTensor::from_dense(vec![s0.clone(), s1.clone()], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let sq_10 =
        IdxTensor::from_dense(vec![s1.clone(), s0.clone()], vec![1.0, 3.0, 2.0, 4.0]).unwrap();
    let sq_sub = sq_10
        .subtract_linear_combination(&[&sq_01], &[AnyScalar::new_real(1.0)])
        .unwrap();
    assert!(sq_sub.maxabs().unwrap() < 1.0e-12);
    assert!(sq_10
        .try_orthogonalize_cgs2_complex(&[&sq_01])
        .unwrap()
        .is_none());

    // Genuine strided/non-contiguous view via `permute(&[1, 0])` falls back cleanly.
    let strided_view = a_rc.permute(&[1, 0]).unwrap();
    assert!(strided_view
        .try_orthogonalize_cgs2_complex(&[&strided_view])
        .unwrap()
        .is_none());
    let strided_dots = IdxTensor::inner_products(&[&strided_view], &strided_view).unwrap();
    assert!((strided_dots[0].real() - 91.0).abs() < 1.0e-12);
    let strided_sub = a_rc
        .subtract_linear_combination(&[&strided_view], &[AnyScalar::new_real(1.0)])
        .unwrap();
    assert!(strided_sub.maxabs().unwrap() < 1.0e-12);

    // Nonfinite inner-product operands fall back to general contraction semantics.
    let nonfinite = IdxTensor::from_dense(
        vec![DynIndex::new_dyn(2)],
        vec![
            Complex64::new(f64::INFINITY, 2.0),
            Complex64::new(1.0, f64::NAN),
        ],
    )
    .unwrap();
    assert!(nonfinite
        .try_orthogonalize_cgs2_complex(&[&nonfinite])
        .unwrap()
        .is_none());
    let nf_dot = IdxTensor::inner_products(&[&nonfinite], &nonfinite).unwrap()[0].clone();
    let nf_ref = nonfinite.inner_product(&nonfinite).unwrap();
    assert_eq!(nf_dot.real().is_nan(), nf_ref.real().is_nan());
    assert_eq!(nf_dot.imag().is_nan(), nf_ref.imag().is_nan());

    // Runtime-free coefficient (`AnyScalar::from_published` with compact rank-0 tensor)
    // falls back cleanly through general adoption.
    let unowned_coeff = || {
        AnyScalar::from_published(
            2.0_f64,
            IdxTensor::from_dense_compact(vec![], vec![2.0_f64]).unwrap(),
        )
    };
    let lc_unowned = IdxTensor::linear_combination(&[&sq_01], &[unowned_coeff()]).unwrap();
    assert_eq!(
        lc_unowned.to_vec::<f64>().unwrap(),
        vec![2.0, 4.0, 6.0, 8.0]
    );
    let sub_unowned = sq_01
        .subtract_linear_combination(&[&sq_01], &[unowned_coeff()])
        .unwrap();
    assert_eq!(
        sub_unowned.to_vec::<f64>().unwrap(),
        vec![-1.0, -2.0, -3.0, -4.0]
    );

    // 3. Diagonal / structured (`Compact`) storage falls back cleanly.
    let diag_t = IdxTensor::from_diag(vec![s0.clone(), s1.clone()], vec![1.0_f64, 2.0]).unwrap();
    assert!(diag_t.is_diag());
    let diag_dots = IdxTensor::inner_products(&[&diag_t], &sq_01).unwrap();
    let ref_diag_dot = diag_t.inner_product(&sq_01).unwrap();
    assert!((diag_dots[0].real() - ref_diag_dot.real()).abs() < 1.0e-12);
    let diag_sub = sq_01
        .subtract_linear_combination(&[&diag_t], &[AnyScalar::new_real(1.0)])
        .unwrap();
    let ref_diag_sub =
        reference_subtract_linear_combination(&sq_01, &[&diag_t], &[AnyScalar::new_real(1.0)]);
    assert!(diag_sub.sub(&ref_diag_sub).unwrap().maxabs().unwrap() < 1.0e-12);
    assert!(sq_01
        .try_orthogonalize_cgs2_complex(&[&diag_t])
        .unwrap()
        .is_none());

    // 4. Mixed vector dtypes (f64 + Complex64 and f32 + f64) fall back cleanly.
    let real_v = IdxTensor::from_dense(vec![i.clone()], vec![1.0_f64, 2.0, 3.0]).unwrap();
    let cplx_v = IdxTensor::from_dense(
        vec![i.clone()],
        vec![
            Complex64::new(1.0, 1.0),
            Complex64::new(0.0, -2.0),
            Complex64::new(3.0, 0.5),
        ],
    )
    .unwrap();
    let f32_v = IdxTensor::from_dense(vec![i.clone()], vec![0.5_f32, 1.5, 2.5]).unwrap();
    let mixed_dots = IdxTensor::inner_products(&[&real_v], &cplx_v).unwrap();
    let ref_mixed_dot = real_v.inner_product(&cplx_v).unwrap();
    assert!(
        (Complex64::new(mixed_dots[0].real(), mixed_dots[0].imag())
            - Complex64::new(ref_mixed_dot.real(), ref_mixed_dot.imag()))
        .norm()
            < 1.0e-12
    );
    let mixed_lc = IdxTensor::linear_combination(
        &[&real_v, &cplx_v],
        &[AnyScalar::new_real(2.0), AnyScalar::new_real(-1.0)],
    )
    .unwrap();
    let ref_mixed_lc = reference_linear_combination(
        &[&real_v, &cplx_v],
        &[AnyScalar::new_real(2.0), AnyScalar::new_real(-1.0)],
    );
    assert!(mixed_lc.sub(&ref_mixed_lc).unwrap().maxabs().unwrap() < 1.0e-12);

    let mixed_width = IdxTensor::linear_combination(
        &[&f32_v, &real_v],
        &[AnyScalar::new_real(1.0), AnyScalar::new_real(1.0)],
    )
    .unwrap();
    let ref_width = reference_linear_combination(
        &[&f32_v, &real_v],
        &[AnyScalar::new_real(1.0), AnyScalar::new_real(1.0)],
    );
    assert!(mixed_width.sub(&ref_width).unwrap().maxabs().unwrap() < 1.0e-6);

    // 5. Repeated self/basis aliasing (`&[&v, &v]` and `v.subtract_linear_combination(&[&v, &v], ...)`).
    let alias_lc = IdxTensor::linear_combination(
        &[&real_v, &real_v],
        &[AnyScalar::new_real(2.0), AnyScalar::new_real(3.0)],
    )
    .unwrap();
    assert_eq!(alias_lc.to_vec::<f64>().unwrap(), vec![5.0, 10.0, 15.0]);
    let alias_sub = real_v
        .subtract_linear_combination(
            &[&real_v, &real_v],
            &[AnyScalar::new_real(0.25), AnyScalar::new_real(0.75)],
        )
        .unwrap();
    assert!(alias_sub.maxabs().unwrap() < 1.0e-12);

    // 6. Same-ID indices differing by prime level or tags must be rejected as incompatible.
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

    // 7. Empty/mismatched-length validation errors.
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
    assert!(t_base
        .try_orthogonalize_cgs2_complex(&[])
        .unwrap()
        .is_none());

    // 8. Non-IdxTensor TensorVectorSpace implementor uses default fallback cleanly.
    let p0 = PlainVector {
        data: vec![1.0, 0.0, 0.0],
    };
    let p1 = PlainVector {
        data: vec![0.0, 1.0, 0.0],
    };
    let pw = PlainVector {
        data: vec![3.0, -4.0, 5.0],
    };
    assert!(pw
        .try_orthogonalize_cgs2_complex(&[&p0, &p1])
        .unwrap()
        .is_none());
    let (p_orth, p_h) = pw.orthogonalize_cgs2(&[&p0, &p1]).unwrap();
    assert!((p_h[0].real() - 3.0).abs() < 1.0e-12);
    assert!((p_h[1].real() - (-4.0)).abs() < 1.0e-12);
    assert!((p_orth.data[0]).abs() < 1.0e-12);
    assert!((p_orth.data[1]).abs() < 1.0e-12);
    assert!((p_orth.data[2] - 5.0).abs() < 1.0e-12);
}

#[test]
fn regression_cgs2_single_precision_projection_overflow_widens_in_owning_context() {
    // Round-3 Finding: when single-precision (`Complex32` / `f32`) CGS2 pass
    // projections are each finite but their narrow sum overflows `f32`, the
    // fallback must preserve the finite widened `Complex64` / `f64` sum in the
    // operands' owning runtime rather than narrowing back to infinity.
    let ctx1 = fresh_cpu_context();
    let ctx2 = fresh_cpu_context();
    let i4 = DynIndex::new_dyn(4);
    let two_102 = 2.0_f32.powi(102);

    // 1. Exact norm-1 Complex32 basis, real-part overflow.
    let e_c32 =
        IdxTensor::from_dense_in(&ctx1, vec![i4.clone()], vec![Complex32::new(0.5, 0.0); 4])
            .unwrap();
    assert_eq!(e_c32.norm().unwrap(), 1.0);
    let w_re = IdxTensor::from_dense_in(
        &ctx1,
        vec![i4.clone()],
        vec![
            Complex32::new(f32::MAX, 0.0),
            Complex32::new(f32::MAX, 0.0),
            Complex32::new(two_102, 0.0),
            Complex32::new(two_102, 0.0),
        ],
    )
    .unwrap();
    let p1_re = e_c32.inner_product(&w_re).unwrap();
    let w1_re = w_re
        .axpby(
            AnyScalar::new_real(1.0),
            &e_c32,
            AnyScalar::new_real(0.0) - p1_re.clone(),
        )
        .unwrap();
    let p2_re = e_c32.inner_product(&w1_re).unwrap();
    let expected_re = p1_re.real() + p2_re.real();
    assert!(expected_re.is_finite());
    assert!(!((p1_re.real() as f32) + (p2_re.real() as f32)).is_finite());

    let (orth_re, h_re) = w_re.orthogonalize_cgs2(&[&e_c32]).unwrap();
    orth_re.validate_context(&ctx1).unwrap();
    assert!(orth_re.validate_context(&ctx2).is_err());
    assert!(orth_re
        .to_vec::<Complex32>()
        .unwrap()
        .iter()
        .all(|z| z.re.is_finite() && z.im.is_finite()));
    assert!(h_re[0].real().is_finite() && h_re[0].imag().is_finite());
    assert_eq!(h_re[0].real(), expected_re);
    assert_eq!(h_re[0].imag(), 0.0);
    h_re[0]
        .as_tensor()
        .unwrap()
        .validate_context(&ctx1)
        .unwrap();
    assert!(h_re[0]
        .as_tensor()
        .unwrap()
        .validate_context(&ctx2)
        .is_err());

    // 2. Exact norm-1 Complex32 basis, imaginary-part overflow.
    let w_im = IdxTensor::from_dense_in(
        &ctx1,
        vec![i4.clone()],
        vec![
            Complex32::new(0.0, f32::MAX),
            Complex32::new(0.0, f32::MAX),
            Complex32::new(0.0, two_102),
            Complex32::new(0.0, two_102),
        ],
    )
    .unwrap();
    let (orth_im, h_im) = w_im.orthogonalize_cgs2(&[&e_c32]).unwrap();
    orth_im.validate_context(&ctx1).unwrap();
    assert!(h_im[0].real().is_finite() && h_im[0].imag().is_finite());
    assert_eq!(h_im[0].real(), 0.0);
    assert_eq!(h_im[0].imag(), expected_re);
    h_im[0]
        .as_tensor()
        .unwrap()
        .validate_context(&ctx1)
        .unwrap();
    assert!(h_im[0]
        .as_tensor()
        .unwrap()
        .validate_context(&ctx2)
        .is_err());

    // 3. Smaller 2D Complex32 probe: `e = [1 - f32::EPSILON, 0]`, `w = [f32::MAX, 1]`.
    let i2 = DynIndex::new_dyn(2);
    let e2_c32 = IdxTensor::from_dense_in(
        &ctx1,
        vec![i2.clone()],
        vec![
            Complex32::new(1.0_f32 - f32::EPSILON, 0.0),
            Complex32::new(0.0, 0.0),
        ],
    )
    .unwrap();
    let w2_c32 = IdxTensor::from_dense_in(
        &ctx1,
        vec![i2],
        vec![Complex32::new(f32::MAX, 0.0), Complex32::new(1.0, 0.0)],
    )
    .unwrap();
    let p1_2 = e2_c32.inner_product(&w2_c32).unwrap();
    let w1_2 = w2_c32
        .axpby(
            AnyScalar::new_real(1.0),
            &e2_c32,
            AnyScalar::new_real(0.0) - p1_2.clone(),
        )
        .unwrap();
    let p2_2 = e2_c32.inner_product(&w1_2).unwrap();
    let expected_2 = p1_2.real() + p2_2.real();
    let (orth_2, h_2) = w2_c32.orthogonalize_cgs2(&[&e2_c32]).unwrap();
    orth_2.validate_context(&ctx1).unwrap();
    assert!(h_2[0].real().is_finite());
    assert_eq!(h_2[0].real(), expected_2);
    h_2[0].as_tensor().unwrap().validate_context(&ctx1).unwrap();

    // 4. Real `f32` exact norm-1 basis overflow widens to finite `f64` in owning runtime.
    let e_f32 = IdxTensor::from_dense_in(&ctx1, vec![i4.clone()], vec![0.5_f32; 4]).unwrap();
    let w_f32 =
        IdxTensor::from_dense_in(&ctx1, vec![i4], vec![f32::MAX, f32::MAX, two_102, two_102])
            .unwrap();
    let (orth_f32, h_f32) = w_f32.orthogonalize_cgs2(&[&e_f32]).unwrap();
    orth_f32.validate_context(&ctx1).unwrap();
    assert!(h_f32[0].real().is_finite());
    assert_eq!(h_f32[0].real(), expected_re);
    h_f32[0]
        .as_tensor()
        .unwrap()
        .validate_context(&ctx1)
        .unwrap();
    assert!(h_f32[0]
        .as_tensor()
        .unwrap()
        .validate_context(&ctx2)
        .is_err());
}

#[test]
fn hermitian_orthogonalization_handles_operands_outside_the_krylov_recurrence() {
    // The first pass covers the last two basis vectors only; large components
    // along the earlier ones need, and must trigger, an additional full pass.
    let n = 200usize;
    let index = DynIndex::new_dyn(n);
    let mut rng = ChaCha8Rng::seed_from_u64(1901);
    let mut random = || -> IdxTensor {
        let data = (0..n)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect::<Vec<f64>>();
        IdxTensor::from_dense(vec![index.clone()], data).unwrap()
    };
    let mut basis: Vec<IdxTensor> = Vec::new();
    for _ in 0..8 {
        let refs: Vec<&IdxTensor> = basis.iter().collect();
        let (v, _) = random().orthogonalize_cgs2(&refs).unwrap();
        let norm = v.norm().unwrap();
        basis.push(v.scale(AnyScalar::new_real(1.0 / norm)).unwrap());
    }
    let refs: Vec<&IdxTensor> = basis.iter().collect();
    let mut w = random();
    for v in &basis {
        w = w
            .axpby(AnyScalar::new_real(1.0), v, AnyScalar::new_real(1.0e3))
            .unwrap();
    }
    let (residual, projections) = w.try_orthogonalize_cgs2_complex(&refs).unwrap().unwrap();
    let norm = residual.norm().unwrap();
    for (v, projection) in basis.iter().zip(&projections) {
        assert!((projection.re - v.inner_product(&w).unwrap().real()).abs() < 1.0e-10);
        assert!(v.inner_product(&residual).unwrap().real().abs() < 1.0e-14 * norm);
    }
}

/// Solve a random system that is far from Hermitian and check the solution and
/// that every iteration took the block path.
fn gmres_block_case<T>(n: usize, entry: impl Fn(f64, f64) -> T, permuted: bool)
where
    T: tensor4all_tensorbackend::TensorElement + num_traits::Zero,
{
    let (a, b) = (DynIndex::new_dyn(n / 5), DynIndex::new_dyn(5));
    let (a_in, b_in) = (DynIndex::new_dyn(n / 5), DynIndex::new_dyn(5));
    let mut rng = ChaCha8Rng::seed_from_u64(1938);
    let mut random = |scale: f64| {
        entry(
            rng.random_range(-scale..scale),
            rng.random_range(-scale..scale),
        )
    };
    // Far from Hermitian, with a dominant diagonal.
    let data: Vec<T> = (0..n * n)
        .map(|k| {
            if k % n == k / n {
                entry(3.0, 1.0)
            } else {
                random(2.0 / n as f64)
            }
        })
        .collect();
    let rows = if permuted { [&b, &a] } else { [&a, &b] };
    let columns = if permuted {
        [&b_in, &a_in]
    } else {
        [&a_in, &b_in]
    };
    let operator =
        IdxTensor::from_dense(rows.into_iter().chain(columns).cloned().collect(), data).unwrap();
    let order = [a.clone(), b.clone()];
    let apply = |x: &IdxTensor| -> anyhow::Result<IdxTensor> {
        let x = x.replaceind(&a, &a_in)?.replaceind(&b, &b_in)?;
        Ok(operator.contract_pair(&x)?.permute_indices(&order)?)
    };
    let rhs = IdxTensor::from_dense(order.to_vec(), (0..n).map(|_| random(1.0)).collect()).unwrap();
    let x0 = IdxTensor::from_dense(order.to_vec(), vec![T::zero(); n]).unwrap();
    let options = GmresOptions {
        max_iter: 25,
        max_restarts: 1,
        rtol: 1.0e-12,
        check_true_residual: true,
        ..Default::default()
    };
    let result = super::with_gmres_profile(|| {
        gmres_affine(
            apply,
            &rhs,
            &x0,
            AnyScalar::new_real(0.5),
            AnyScalar::new_real(1.0),
            &options,
        )
    })
    .unwrap();
    assert!(result.converged, "residual {}", result.residual_norm);
    let residual = rhs
        .axpby(
            AnyScalar::new_real(1.0),
            &apply(&result.solution).unwrap(),
            AnyScalar::new_real(-1.0),
        )
        .unwrap()
        .axpby(
            AnyScalar::new_real(1.0),
            &result.solution,
            AnyScalar::new_real(-0.5),
        )
        .unwrap();
    assert!(residual.norm().unwrap() <= 2.0e-12 * rhs.norm().unwrap());
    let profile = LAST_GMRES_PROFILE
        .with(|last| last.borrow().clone())
        .unwrap();
    assert!(profile.contains(&format!(" block_orth_calls={} ", result.iterations)));
    assert!(profile.contains(" inner_calls=0 "), "{profile}");
}

#[test]
fn gmres_uses_the_block_orthogonalization_for_dense_vectors() {
    for permuted in [false, true] {
        gmres_block_case(40, |re, _| re, permuted);
        gmres_block_case(40, Complex64::new, permuted);
    }
}

/// Orthogonality of the block path on a sequence of nearly dependent vectors,
/// down to the size at which GMRES stops, against two passes of MGS.
#[test]
fn block_orthogonalization_is_as_orthogonal_as_mgs2_near_breakdown() {
    let n = 300;
    let index = DynIndex::new_dyn(n);
    let mut rng = ChaCha8Rng::seed_from_u64(19380);
    let mut random = || -> IdxTensor {
        let data: Vec<f64> = (0..n).map(|_| rng.random_range(-1.0..1.0)).collect();
        IdxTensor::from_dense(vec![index.clone()], data).unwrap()
    };
    let one = || AnyScalar::new_real(1.0);
    let mut basis: Vec<IdxTensor> = Vec::new();
    for _ in 0..12 {
        let (v, _) =
            orthogonalize_gmres(&mut DefaultKrylovOps, random(), &basis, &mut true, None).unwrap();
        let norm = v.norm().unwrap();
        basis.push(v.scale(AnyScalar::new_real(1.0 / norm)).unwrap());
    }
    for exponent in [0, -4, -7, -8, -9, -12, -14] {
        // Components along the whole basis, and a small independent part.
        let mut w = random()
            .scale(AnyScalar::new_real(10.0_f64.powi(exponent)))
            .unwrap();
        for v in &basis {
            w = w.axpby(one(), v, one()).unwrap();
        }
        let loss = |q: &IdxTensor| {
            let norm = q.norm().unwrap();
            basis
                .iter()
                .map(|v| v.inner_product(q).unwrap().abs() / norm)
                .fold(0.0, f64::max)
        };
        let mut mgs2 = w.clone();
        for _ in 0..2 {
            for v in &basis {
                let h = v.inner_product(&mgs2).unwrap();
                mgs2 = mgs2
                    .axpby(one(), v, AnyScalar::new_real(-h.real()))
                    .unwrap();
            }
        }
        let refs: Vec<&IdxTensor> = basis.iter().collect();
        assert!(w.try_orthogonalize_cgs2_complex(&refs).unwrap().is_some());
        let (block, h) =
            orthogonalize_gmres(&mut DefaultKrylovOps, w, &basis, &mut true, None).unwrap();
        assert_eq!(h.len(), basis.len());
        let (block_loss, mgs2_loss) = (loss(&block), loss(&mgs2));
        assert!(
            block_loss <= (2.0 * mgs2_loss).max(4.0 * f64::EPSILON),
            "1e{exponent}: block {block_loss:e}, MGS2 {mgs2_loss:e}"
        );
    }
}

#[test]
fn session_gmres_uses_the_block_orthogonalization() {
    use crate::defaults::contract::PairwiseContractionOptions;
    use tensor4all_tensorbackend::explicit::Session;
    let n = 12;
    let (a, a_in) = (DynIndex::new_dyn(n), DynIndex::new_dyn(n));
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let data: Vec<f64> = (0..n * n)
        .map(|k| {
            if k % n == k / n {
                3.0
            } else {
                rng.random_range(-0.2..0.2)
            }
        })
        .collect();
    let operator = IdxTensor::from_dense(vec![a.clone(), a_in.clone()], data).unwrap();
    let rhs: Vec<f64> = (0..n).map(|i| (i as f64).cos()).collect();
    let rhs = IdxTensor::from_dense(vec![a.clone()], rhs).unwrap();
    let x0 = IdxTensor::from_dense(vec![a.clone()], vec![0.0; n]).unwrap();
    let options = GmresOptions {
        max_iter: n,
        max_restarts: 1,
        rtol: 1.0e-12,
        ..Default::default()
    };
    let (zero, one) = (AnyScalar::new_real(0.0), AnyScalar::new_real(1.0));
    let mut backend = CpuBackend::with_threads(1).unwrap();
    let mut session = Session::new(backend.engine_mut());
    let on_session = super::with_gmres_profile(|| {
        gmres_affine_on_session(
            &mut session,
            |session, x| {
                Ok(crate::contract_pair_on_session(
                    session,
                    &operator,
                    &x.replaceind(&a, &a_in)?,
                    PairwiseContractionOptions::new(),
                )?)
            },
            &rhs,
            &x0,
            zero.clone(),
            one.clone(),
            &options,
        )
    })
    .unwrap();
    let profile = LAST_GMRES_PROFILE
        .with(|last| last.borrow().clone())
        .unwrap();
    assert!(
        profile.contains(&format!(" block_orth_calls={} ", on_session.iterations)),
        "{profile}"
    );
    let apply = |x: &IdxTensor| -> anyhow::Result<IdxTensor> {
        Ok(operator.contract_pair(&x.replaceind(&a, &a_in)?)?)
    };
    let default = gmres_affine(apply, &rhs, &x0, zero, one, &options).unwrap();
    assert_eq!(on_session.iterations, default.iterations);
    assert!(on_session
        .solution
        .to_vec::<f64>()
        .unwrap()
        .iter()
        .zip(default.solution.to_vec::<f64>().unwrap())
        .all(|(x, y)| (x - y).abs() < 1.0e-13));
}

#[test]
fn gmres_stops_asking_for_the_block_path_once_it_is_refused() {
    let index = DynIndex::new_dyn(4);
    let dense = |data: Vec<f64>| IdxTensor::from_dense(vec![index.clone()], data).unwrap();
    let unit = dense(vec![1.0, 0.0, 0.0, 0.0]);
    let w = dense(vec![3.0, 4.0, 0.0, 0.0]);

    let mut try_block = true;
    let basis = [unit];
    orthogonalize_gmres(&mut DefaultKrylovOps, w, &basis, &mut try_block, None).unwrap();
    assert!(try_block);

    // This vector type has no block path.
    let basis = [PlainVector {
        data: vec![1.0, 0.0, 0.0, 0.0],
    }];
    let (residual, h) = orthogonalize_gmres(
        &mut DefaultKrylovOps,
        PlainVector {
            data: vec![3.0, 4.0, 0.0, 0.0],
        },
        &basis,
        &mut try_block,
        None,
    )
    .unwrap();
    assert!(!try_block);
    assert_eq!(h[0].real(), 3.0);
    assert_eq!(residual.data, vec![0.0, 4.0, 0.0, 0.0]);
}

#[test]
fn session_block_path_takes_transposed_double_precision_only() {
    use tensor4all_tensorbackend::explicit::Session;
    fn block<T: tensor4all_tensorbackend::TensorElement>(
        one: T,
        zero: T,
    ) -> Option<(IdxTensor, Vec<Complex64>)> {
        let (a, b) = (DynIndex::new_dyn(2), DynIndex::new_dyn(3));
        let unit = vec![zero, one, zero, zero, zero, zero];
        // The first is the element (1, 0); in the transposed `w` it is number 3.
        let unit = IdxTensor::from_dense(vec![a.clone(), b.clone()], unit).unwrap();
        let w = vec![one, one, zero, one, zero, zero];
        let w = IdxTensor::from_dense(vec![b, a], w).unwrap();
        let mut backend = CpuBackend::with_threads(1).unwrap();
        let mut session = Session::new(backend.engine_mut());
        let mut ops = SessionKrylovOps::new(&mut session);
        // As in the solvers, a session operation makes the basis vector.
        let basis = [ops.scale(&unit, AnyScalar::new_real(1.0)).unwrap()];
        ops.try_block_orthogonalize(&w, &basis).unwrap()
    }
    let (residual, h) = block(1.0_f64, 0.0).unwrap();
    assert_eq!(h, vec![Complex64::new(1.0, 0.0)]);
    assert_eq!(
        residual.to_vec::<f64>().unwrap(),
        vec![1.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    );
    assert!(block(Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)).is_some());
    assert!(block(1.0_f32, 0.0).is_none());
}

#[test]
fn host_block_admission_matches_what_the_block_path_takes() {
    use tensor4all_tensorbackend::{explicit::Session, Storage};
    let (a, b) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
    let host = |indices: &[&DynIndex], storage: Storage| {
        let indices = indices.iter().map(|&i| i.clone()).collect();
        IdxTensor::from_storage(indices, Arc::new(storage)).unwrap()
    };
    let half = std::f64::consts::FRAC_1_SQRT_2;
    let dense = Storage::from_dense_col_major(vec![half, 0.0, 0.0, half], &[2, 2]).unwrap();
    let diagonal = Storage::from_diag_col_major(vec![half, half], 2).unwrap();
    let complex =
        Storage::from_dense_col_major(vec![Complex64::new(0.5, 0.0); 4], &[2, 2]).unwrap();
    let w = Storage::from_dense_col_major(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    // `w` has the other index order, so admission has to come before a permutation.
    let w = host(&[&b, &a], w);
    let same = host(&[&a, &b], dense.clone());
    let cases = [
        (vec![same.clone()], true),
        (vec![host(&[&a, &b], diagonal)], false),
        (vec![host(&[&a, &b], complex)], false),
        (vec![same, host(&[&b, &a], dense)], false),
    ];
    let mut backend = CpuBackend::with_threads(1).unwrap();
    let mut session = Session::new(backend.engine_mut());
    let mut ops = SessionKrylovOps::new(&mut session);
    for (basis, expected) in cases {
        assert_eq!(w.admits_host_block(&basis), expected);
        let block = ops.try_block_orthogonalize(&w, &basis).unwrap();
        assert_eq!(block.is_some(), expected);
    }
}
