//! Runtime-dispatched x86/x86_64 AVX2+FMA kernels for dense host block
//! vector-space operations.
//!
//! This leaf module owns all `unsafe` intrinsics and `#[target_feature]`
//! boundaries; callers enter only through the safe `try_*` dispatchers that
//! gate execution on `is_x86_feature_detected!("avx2")` and
//! `is_x86_feature_detected!("fma")`.

use super::{
    axpy_many_in_place_tiled_impl, axpy_many_real_to_complex_tiled_impl, inner_products_tiled_impl,
    BlockScalar, RealToComplexScalar, BLOCK_TILE_LEN,
};
use num_complex::Complex64;

#[cfg(target_arch = "x86")]
use std::arch::x86 as x86_simd;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64 as x86_simd;

#[inline]
fn has_avx2_fma() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

#[target_feature(enable = "avx2,fma")]
unsafe fn hsum_m256d(v: x86_simd::__m256d) -> f64 {
    let mut tmp = [0.0_f64; 4];
    // SAFETY: `tmp` has room for 4 `f64` values; AVX2 is enabled by target_feature.
    unsafe { x86_simd::_mm256_storeu_pd(tmp.as_mut_ptr(), v) };
    (tmp[0] + tmp[1]) + (tmp[2] + tmp[3])
}

#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn inner_products_tiled_c64_avx2_fma(
    basis: &[&[Complex64]],
    vector: &[Complex64],
) -> Vec<Complex64> {
    use x86_simd::*;

    let m = basis.len();
    let n = vector.len();
    let mut out = vec![Complex64::new(0.0, 0.0); m];
    if m == 0 || n == 0 {
        return out;
    }
    for col_slice in basis {
        assert!(col_slice.len() >= n);
    }

    // Flip signs of odd lanes [1, 3] so permuting [re, im] -> [im, re] and
    // XORing with `sign_odd` yields [im, -re] for the imaginary part of conj(v) * w.
    let sign_odd = _mm256_set_pd(-0.0, 0.0, -0.0, 0.0);

    let mut tile_start = 0usize;
    while tile_start < n {
        let tile_end = (tile_start + BLOCK_TILE_LEN).min(n);
        let tile_len = tile_end - tile_start;
        let pair_len = tile_len & !1;
        let w_ptr = vector[tile_start..tile_end].as_ptr().cast::<f64>();

        let mut col = 0usize;
        while col + 4 <= m {
            let p0 = basis[col][tile_start..tile_end].as_ptr().cast::<f64>();
            let p1 = basis[col + 1][tile_start..tile_end].as_ptr().cast::<f64>();
            let p2 = basis[col + 2][tile_start..tile_end].as_ptr().cast::<f64>();
            let p3 = basis[col + 3][tile_start..tile_end].as_ptr().cast::<f64>();

            let mut r0 = _mm256_setzero_pd();
            let mut i0 = _mm256_setzero_pd();
            let mut r1 = _mm256_setzero_pd();
            let mut i1 = _mm256_setzero_pd();
            let mut r2 = _mm256_setzero_pd();
            let mut i2 = _mm256_setzero_pd();
            let mut r3 = _mm256_setzero_pd();
            let mut i3 = _mm256_setzero_pd();

            let mut k = 0usize;
            // contraction-kernel-ok: AVX2+FMA 4-column Complex64 dot product over separate borrowed basis slices without packing.
            while k < pair_len {
                let off = k * 2;
                // SAFETY: `Complex64` is `#[repr(C)] { re: f64, im: f64 }`; `k + 2 <= pair_len <= tile_len`,
                // so reading 4 `f64`s at `off` stays strictly inside each `[tile_start..tile_end]` slice.
                unsafe {
                    let wv = _mm256_loadu_pd(w_ptr.add(off));
                    let w_imag = _mm256_xor_pd(_mm256_permute_pd(wv, 0b0101), sign_odd);

                    let v0 = _mm256_loadu_pd(p0.add(off));
                    r0 = _mm256_fmadd_pd(v0, wv, r0);
                    i0 = _mm256_fmadd_pd(v0, w_imag, i0);

                    let v1 = _mm256_loadu_pd(p1.add(off));
                    r1 = _mm256_fmadd_pd(v1, wv, r1);
                    i1 = _mm256_fmadd_pd(v1, w_imag, i1);

                    let v2 = _mm256_loadu_pd(p2.add(off));
                    r2 = _mm256_fmadd_pd(v2, wv, r2);
                    i2 = _mm256_fmadd_pd(v2, w_imag, i2);

                    let v3 = _mm256_loadu_pd(p3.add(off));
                    r3 = _mm256_fmadd_pd(v3, wv, r3);
                    i3 = _mm256_fmadd_pd(v3, w_imag, i3);
                }
                k += 2;
            }

            // SAFETY: AVX2+FMA is active via `#[target_feature]`.
            unsafe {
                out[col] =
                    Complex64::add_val(out[col], Complex64::new(hsum_m256d(r0), hsum_m256d(i0)));
                out[col + 1] = Complex64::add_val(
                    out[col + 1],
                    Complex64::new(hsum_m256d(r1), hsum_m256d(i1)),
                );
                out[col + 2] = Complex64::add_val(
                    out[col + 2],
                    Complex64::new(hsum_m256d(r2), hsum_m256d(i2)),
                );
                out[col + 3] = Complex64::add_val(
                    out[col + 3],
                    Complex64::new(hsum_m256d(r3), hsum_m256d(i3)),
                );
            }
            if pair_len < tile_len {
                let tail = tile_start + pair_len;
                let wk = vector[tail];
                out[col] = Complex64::mul_add_conj::<true>(out[col], basis[col][tail], wk);
                out[col + 1] =
                    Complex64::mul_add_conj::<true>(out[col + 1], basis[col + 1][tail], wk);
                out[col + 2] =
                    Complex64::mul_add_conj::<true>(out[col + 2], basis[col + 2][tail], wk);
                out[col + 3] =
                    Complex64::mul_add_conj::<true>(out[col + 3], basis[col + 3][tail], wk);
            }
            col += 4;
        }

        while col < m {
            let p = basis[col][tile_start..tile_end].as_ptr().cast::<f64>();
            let mut r0 = _mm256_setzero_pd();
            let mut i0 = _mm256_setzero_pd();
            let mut r1 = _mm256_setzero_pd();
            let mut i1 = _mm256_setzero_pd();
            let quad_len = tile_len & !3;
            let mut k = 0usize;
            // contraction-kernel-ok: AVX2+FMA single-column Complex64 dot product over borrowed slices.
            while k < quad_len {
                let off0 = k * 2;
                let off1 = (k + 2) * 2;
                // SAFETY: `k + 4 <= quad_len <= tile_len`, so both 4-`f64` loads stay within slice bounds.
                unsafe {
                    let w0 = _mm256_loadu_pd(w_ptr.add(off0));
                    let wi0 = _mm256_xor_pd(_mm256_permute_pd(w0, 0b0101), sign_odd);
                    let v0 = _mm256_loadu_pd(p.add(off0));
                    r0 = _mm256_fmadd_pd(v0, w0, r0);
                    i0 = _mm256_fmadd_pd(v0, wi0, i0);

                    let w1 = _mm256_loadu_pd(w_ptr.add(off1));
                    let wi1 = _mm256_xor_pd(_mm256_permute_pd(w1, 0b0101), sign_odd);
                    let v1 = _mm256_loadu_pd(p.add(off1));
                    r1 = _mm256_fmadd_pd(v1, w1, r1);
                    i1 = _mm256_fmadd_pd(v1, wi1, i1);
                }
                k += 4;
            }
            let r_sum = _mm256_add_pd(r0, r1);
            let i_sum = _mm256_add_pd(i0, i1);
            // SAFETY: AVX2+FMA is active via `#[target_feature]`.
            let mut acc = unsafe { Complex64::new(hsum_m256d(r_sum), hsum_m256d(i_sum)) };
            for idx in (tile_start + quad_len)..tile_end {
                acc = Complex64::mul_add_conj::<true>(acc, basis[col][idx], vector[idx]);
            }
            out[col] = Complex64::add_val(out[col], acc);
            col += 1;
        }

        tile_start = tile_end;
    }

    out
}

#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn axpy_many_in_place_tiled_c64_avx2_fma<const SUBTRACT: bool>(
    out: &mut [Complex64],
    basis: &[&[Complex64]],
    coeffs: &[Complex64],
) {
    use x86_simd::*;

    let m = basis.len();
    let n = out.len();
    if m == 0 || n == 0 {
        return;
    }
    assert!(coeffs.len() >= m);
    for col_slice in basis {
        assert!(col_slice.len() >= n);
    }

    let mut tile_start = 0usize;
    while tile_start < n {
        let tile_end = (tile_start + BLOCK_TILE_LEN).min(n);
        let tile_len = tile_end - tile_start;
        let pair_len = tile_len & !1;
        let out_ptr = out[tile_start..tile_end].as_mut_ptr().cast::<f64>();

        let mut col = 0usize;
        while col + 4 <= m {
            let c0 = if SUBTRACT { -coeffs[col] } else { coeffs[col] };
            let c1 = if SUBTRACT {
                -coeffs[col + 1]
            } else {
                coeffs[col + 1]
            };
            let c2 = if SUBTRACT {
                -coeffs[col + 2]
            } else {
                coeffs[col + 2]
            };
            let c3 = if SUBTRACT {
                -coeffs[col + 3]
            } else {
                coeffs[col + 3]
            };
            let cre0 = _mm256_set1_pd(c0.re);
            let cim0 = _mm256_set_pd(c0.im, -c0.im, c0.im, -c0.im);
            let cre1 = _mm256_set1_pd(c1.re);
            let cim1 = _mm256_set_pd(c1.im, -c1.im, c1.im, -c1.im);
            let cre2 = _mm256_set1_pd(c2.re);
            let cim2 = _mm256_set_pd(c2.im, -c2.im, c2.im, -c2.im);
            let cre3 = _mm256_set1_pd(c3.re);
            let cim3 = _mm256_set_pd(c3.im, -c3.im, c3.im, -c3.im);

            let p0 = basis[col][tile_start..tile_end].as_ptr().cast::<f64>();
            let p1 = basis[col + 1][tile_start..tile_end].as_ptr().cast::<f64>();
            let p2 = basis[col + 2][tile_start..tile_end].as_ptr().cast::<f64>();
            let p3 = basis[col + 3][tile_start..tile_end].as_ptr().cast::<f64>();

            let quad_len = tile_len & !3;
            let mut k = 0usize;
            // contraction-kernel-ok: AVX2+FMA 4-column Complex64 AXPY over separate borrowed basis slices without packing.
            // Uses four independent accumulator chains (a0/b0 for k..k+2, a1/b1 for k+2..k+4)
            // to hide FMA latency across both execution pipes.
            while k < quad_len {
                let off0 = k * 2;
                let off1 = (k + 2) * 2;
                // SAFETY: `Complex64` is `#[repr(C)] { re: f64, im: f64 }`; `k + 4 <= quad_len <= tile_len`,
                // so reading/writing 4 `f64`s at `off0` and `off1` stays strictly inside each `[tile_start..tile_end]` slice.
                unsafe {
                    let mut a0 = _mm256_loadu_pd(out_ptr.add(off0));
                    let mut a1 = _mm256_loadu_pd(out_ptr.add(off1));

                    let v0_0 = _mm256_loadu_pd(p0.add(off0));
                    let v0_1 = _mm256_loadu_pd(p0.add(off1));
                    a0 = _mm256_fmadd_pd(cre0, v0_0, a0);
                    let mut b0 = _mm256_mul_pd(cim0, _mm256_permute_pd(v0_0, 0b0101));
                    a1 = _mm256_fmadd_pd(cre0, v0_1, a1);
                    let mut b1 = _mm256_mul_pd(cim0, _mm256_permute_pd(v0_1, 0b0101));

                    let v1_0 = _mm256_loadu_pd(p1.add(off0));
                    let v1_1 = _mm256_loadu_pd(p1.add(off1));
                    a0 = _mm256_fmadd_pd(cre1, v1_0, a0);
                    b0 = _mm256_fmadd_pd(cim1, _mm256_permute_pd(v1_0, 0b0101), b0);
                    a1 = _mm256_fmadd_pd(cre1, v1_1, a1);
                    b1 = _mm256_fmadd_pd(cim1, _mm256_permute_pd(v1_1, 0b0101), b1);

                    let v2_0 = _mm256_loadu_pd(p2.add(off0));
                    let v2_1 = _mm256_loadu_pd(p2.add(off1));
                    a0 = _mm256_fmadd_pd(cre2, v2_0, a0);
                    b0 = _mm256_fmadd_pd(cim2, _mm256_permute_pd(v2_0, 0b0101), b0);
                    a1 = _mm256_fmadd_pd(cre2, v2_1, a1);
                    b1 = _mm256_fmadd_pd(cim2, _mm256_permute_pd(v2_1, 0b0101), b1);

                    let v3_0 = _mm256_loadu_pd(p3.add(off0));
                    let v3_1 = _mm256_loadu_pd(p3.add(off1));
                    a0 = _mm256_fmadd_pd(cre3, v3_0, a0);
                    b0 = _mm256_fmadd_pd(cim3, _mm256_permute_pd(v3_0, 0b0101), b0);
                    a1 = _mm256_fmadd_pd(cre3, v3_1, a1);
                    b1 = _mm256_fmadd_pd(cim3, _mm256_permute_pd(v3_1, 0b0101), b1);

                    _mm256_storeu_pd(out_ptr.add(off0), _mm256_add_pd(a0, b0));
                    _mm256_storeu_pd(out_ptr.add(off1), _mm256_add_pd(a1, b1));
                }
                k += 4;
            }
            while k < pair_len {
                let off = k * 2;
                // SAFETY: `k + 2 <= pair_len <= tile_len`, so 4-`f64` load/store stays within slice bounds.
                unsafe {
                    let mut a = _mm256_loadu_pd(out_ptr.add(off));
                    let v0 = _mm256_loadu_pd(p0.add(off));
                    a = _mm256_fmadd_pd(cre0, v0, a);
                    let mut b = _mm256_mul_pd(cim0, _mm256_permute_pd(v0, 0b0101));
                    let v1 = _mm256_loadu_pd(p1.add(off));
                    a = _mm256_fmadd_pd(cre1, v1, a);
                    b = _mm256_fmadd_pd(cim1, _mm256_permute_pd(v1, 0b0101), b);
                    let v2 = _mm256_loadu_pd(p2.add(off));
                    a = _mm256_fmadd_pd(cre2, v2, a);
                    b = _mm256_fmadd_pd(cim2, _mm256_permute_pd(v2, 0b0101), b);
                    let v3 = _mm256_loadu_pd(p3.add(off));
                    a = _mm256_fmadd_pd(cre3, v3, a);
                    b = _mm256_fmadd_pd(cim3, _mm256_permute_pd(v3, 0b0101), b);
                    _mm256_storeu_pd(out_ptr.add(off), _mm256_add_pd(a, b));
                }
                k += 2;
            }
            if pair_len < tile_len {
                let tail = tile_start + pair_len;
                let mut acc = out[tail];
                acc = Complex64::mul_add::<true>(acc, c0, basis[col][tail]);
                acc = Complex64::mul_add::<true>(acc, c1, basis[col + 1][tail]);
                acc = Complex64::mul_add::<true>(acc, c2, basis[col + 2][tail]);
                acc = Complex64::mul_add::<true>(acc, c3, basis[col + 3][tail]);
                out[tail] = acc;
            }
            col += 4;
        }

        while col < m {
            let c = if SUBTRACT { -coeffs[col] } else { coeffs[col] };
            let cre = _mm256_set1_pd(c.re);
            let cim = _mm256_set_pd(c.im, -c.im, c.im, -c.im);
            let p = basis[col][tile_start..tile_end].as_ptr().cast::<f64>();
            let mut k = 0usize;
            // contraction-kernel-ok: AVX2+FMA single-column Complex64 AXPY over borrowed slices.
            while k < pair_len {
                let off = k * 2;
                // SAFETY: `k + 2 <= pair_len <= tile_len`, so 4-`f64` load/store stays within slice bounds.
                unsafe {
                    let mut acc = _mm256_loadu_pd(out_ptr.add(off));
                    let v = _mm256_loadu_pd(p.add(off));
                    acc = _mm256_fmadd_pd(cre, v, acc);
                    acc = _mm256_fmadd_pd(cim, _mm256_permute_pd(v, 0b0101), acc);
                    _mm256_storeu_pd(out_ptr.add(off), acc);
                }
                k += 2;
            }
            if pair_len < tile_len {
                let tail = tile_start + pair_len;
                out[tail] = Complex64::mul_add::<true>(out[tail], c, basis[col][tail]);
            }
            col += 1;
        }

        tile_start = tile_end;
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn inner_products_tiled_avx2_fma<T: BlockScalar>(basis: &[&[T]], vector: &[T]) -> Vec<T> {
    // SAFETY: AVX2+FMA is active via `#[target_feature]`.
    if let Some(out) = unsafe { T::inner_products_tiled_avx2_override(basis, vector) } {
        return out;
    }
    inner_products_tiled_impl::<T, true>(basis, vector)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_many_in_place_tiled_avx2_fma<T: BlockScalar, const SUBTRACT: bool>(
    out: &mut [T],
    basis: &[&[T]],
    coeffs: &[T],
) {
    // SAFETY: AVX2+FMA is active via `#[target_feature]`.
    if unsafe { T::axpy_many_tiled_avx2_override::<SUBTRACT>(out, basis, coeffs) } {
        return;
    }
    axpy_many_in_place_tiled_impl::<T, SUBTRACT, true>(out, basis, coeffs)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_many_real_to_complex_tiled_avx2_fma<R: RealToComplexScalar, const SUBTRACT: bool>(
    out: &mut [R::PromotedComplex],
    basis: &[&[R]],
    coeffs: &[R::PromotedComplex],
) {
    axpy_many_real_to_complex_tiled_impl::<R, SUBTRACT, true>(out, basis, coeffs)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn cgs2_in_place_tiled_avx2_fma<T: BlockScalar>(w: &mut [T], basis: &[&[T]]) -> Vec<T> {
    // SAFETY: AVX2+FMA is active via `#[target_feature]`.
    let mut h = unsafe { inner_products_tiled_avx2_fma(basis, w) };
    // SAFETY: AVX2+FMA is active via `#[target_feature]`.
    unsafe { axpy_many_in_place_tiled_avx2_fma::<T, true>(w, basis, &h) };
    // SAFETY: AVX2+FMA is active via `#[target_feature]`.
    let corrections = unsafe { inner_products_tiled_avx2_fma(basis, w) };
    // SAFETY: AVX2+FMA is active via `#[target_feature]`.
    unsafe { axpy_many_in_place_tiled_avx2_fma::<T, true>(w, basis, &corrections) };
    for (hi, ci) in h.iter_mut().zip(corrections) {
        *hi = T::add_val(*hi, ci);
    }
    h
}

pub(super) fn try_inner_products_avx2_fma<T: BlockScalar>(
    basis: &[&[T]],
    vector: &[T],
) -> Option<Vec<T>> {
    if !has_avx2_fma() {
        return None;
    }
    // SAFETY: runtime CPU feature detection confirmed AVX2 and FMA support.
    Some(unsafe { inner_products_tiled_avx2_fma(basis, vector) })
}

pub(super) fn try_axpy_many_avx2_fma<T: BlockScalar, const SUBTRACT: bool>(
    out: &mut [T],
    basis: &[&[T]],
    coeffs: &[T],
) -> bool {
    if !has_avx2_fma() {
        return false;
    }
    // SAFETY: runtime CPU feature detection confirmed AVX2 and FMA support.
    unsafe { axpy_many_in_place_tiled_avx2_fma::<T, SUBTRACT>(out, basis, coeffs) };
    true
}

pub(super) fn try_axpy_many_real_to_complex_avx2_fma<
    R: RealToComplexScalar,
    const SUBTRACT: bool,
>(
    out: &mut [R::PromotedComplex],
    basis: &[&[R]],
    coeffs: &[R::PromotedComplex],
) -> bool {
    if !has_avx2_fma() {
        return false;
    }
    // SAFETY: runtime CPU feature detection confirmed AVX2 and FMA support.
    unsafe { axpy_many_real_to_complex_tiled_avx2_fma::<R, SUBTRACT>(out, basis, coeffs) };
    true
}

pub(super) fn try_cgs2_avx2_fma<T: BlockScalar>(w: &mut [T], basis: &[&[T]]) -> Option<Vec<T>> {
    if !has_avx2_fma() {
        return None;
    }
    // SAFETY: runtime CPU feature detection confirmed AVX2 and FMA support.
    Some(unsafe { cgs2_in_place_tiled_avx2_fma(w, basis) })
}
