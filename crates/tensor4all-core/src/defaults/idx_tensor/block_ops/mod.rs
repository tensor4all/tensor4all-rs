//! Batched dense vector-space operations for [`IdxTensor`].
//!
//! These methods back [`TensorVectorSpace::inner_products`],
//! [`TensorVectorSpace::linear_combination`],
//! [`TensorVectorSpace::subtract_linear_combination`], and
//! [`TensorVectorSpace::orthogonalize_cgs2`] with L1-tiled passes over
//! borrowed host-contiguous payloads when all operands are dense, untracked,
//! share exact index order, dtype, and runtime ownership. Any operand outside
//! that fast path (tracked AD tensors/scalars, structured or diagonal storage,
//! non-contiguous or device-resident payloads, permuted indices, mixed dtypes,
//! foreign runtimes, or deferred errors) delegates to the generic per-vector
//! path so validation, AD metadata, and error semantics stay identical.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod simd_x86;

use super::{IdxTensor, IdxTensorError, IdxTensorStorage};
use crate::any_scalar::AnyScalar;
use crate::index_like::IndexLike;
use num_complex::{Complex32, Complex64};
use std::sync::Arc;
use tenferro::{DType, TensorRead};
use tensor4all_tensorbackend::{Storage, StorageKind, StorageScalar, TensorElement};

/// Tile length (in elements) chosen so a single `Complex64` tile (16 KiB)
/// remains resident in L1 data cache while sweeping across the basis vectors.
pub(super) const BLOCK_TILE_LEN: usize = 1024;

// Keep `Eager(TensorRead<'a>)` inline so a single `Vec<DenseSliceGuard<'a>>`
// allocation holds all basis guards instead of boxing each `TensorRead` separately.
#[allow(clippy::large_enum_variant)]
enum DenseSliceGuard<'a> {
    Materialized(&'a Storage),
    Eager(TensorRead<'a>),
}

#[inline(always)]
fn fma_f32<const USE_FMA: bool>(a: f32, b: f32, c: f32) -> f32 {
    if USE_FMA {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

#[inline(always)]
fn fma_f64<const USE_FMA: bool>(a: f64, b: f64, c: f64) -> f64 {
    if USE_FMA {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

pub(super) trait BlockScalar: Copy + TensorElement + StorageScalar {
    fn zero_val() -> Self;
    fn add_val(self, rhs: Self) -> Self;
    fn neg_val(self) -> Self;
    /// Compute `acc + conj(lhs) * rhs`.
    fn mul_add_conj<const USE_FMA: bool>(acc: Self, lhs: Self, rhs: Self) -> Self;
    /// Compute `acc + coeff * val`.
    fn mul_add<const USE_FMA: bool>(acc: Self, coeff: Self, val: Self) -> Self;
    fn to_any_scalar(self) -> AnyScalar;
    fn from_any_scalar(scalar: &AnyScalar) -> Self;

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn inner_products_tiled_avx2_override(
        _basis: &[&[Self]],
        _vector: &[Self],
    ) -> Option<Vec<Self>> {
        None
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn axpy_many_tiled_avx2_override<const SUBTRACT: bool>(
        _out: &mut [Self],
        _basis: &[&[Self]],
        _coeffs: &[Self],
    ) -> bool {
        false
    }
}

impl BlockScalar for f32 {
    #[inline(always)]
    fn zero_val() -> Self {
        0.0
    }

    #[inline(always)]
    fn add_val(self, rhs: Self) -> Self {
        self + rhs
    }

    #[inline(always)]
    fn neg_val(self) -> Self {
        -self
    }

    #[inline(always)]
    fn mul_add_conj<const USE_FMA: bool>(acc: Self, lhs: Self, rhs: Self) -> Self {
        fma_f32::<USE_FMA>(lhs, rhs, acc)
    }

    #[inline(always)]
    fn mul_add<const USE_FMA: bool>(acc: Self, coeff: Self, val: Self) -> Self {
        fma_f32::<USE_FMA>(coeff, val, acc)
    }

    fn to_any_scalar(self) -> AnyScalar {
        AnyScalar::from_value(self)
    }

    #[inline(always)]
    fn from_any_scalar(scalar: &AnyScalar) -> Self {
        scalar.real() as f32
    }
}

impl BlockScalar for f64 {
    #[inline(always)]
    fn zero_val() -> Self {
        0.0
    }

    #[inline(always)]
    fn add_val(self, rhs: Self) -> Self {
        self + rhs
    }

    #[inline(always)]
    fn neg_val(self) -> Self {
        -self
    }

    #[inline(always)]
    fn mul_add_conj<const USE_FMA: bool>(acc: Self, lhs: Self, rhs: Self) -> Self {
        fma_f64::<USE_FMA>(lhs, rhs, acc)
    }

    #[inline(always)]
    fn mul_add<const USE_FMA: bool>(acc: Self, coeff: Self, val: Self) -> Self {
        fma_f64::<USE_FMA>(coeff, val, acc)
    }

    fn to_any_scalar(self) -> AnyScalar {
        AnyScalar::from_value(self)
    }

    #[inline(always)]
    fn from_any_scalar(scalar: &AnyScalar) -> Self {
        scalar.real()
    }
}

impl BlockScalar for Complex32 {
    #[inline(always)]
    fn zero_val() -> Self {
        Complex32::new(0.0, 0.0)
    }

    #[inline(always)]
    fn add_val(self, rhs: Self) -> Self {
        Complex32::new(self.re + rhs.re, self.im + rhs.im)
    }

    #[inline(always)]
    fn neg_val(self) -> Self {
        Complex32::new(-self.re, -self.im)
    }

    #[inline(always)]
    fn mul_add_conj<const USE_FMA: bool>(acc: Self, lhs: Self, rhs: Self) -> Self {
        Complex32::new(
            fma_f32::<USE_FMA>(lhs.re, rhs.re, fma_f32::<USE_FMA>(lhs.im, rhs.im, acc.re)),
            fma_f32::<USE_FMA>(lhs.re, rhs.im, fma_f32::<USE_FMA>(-lhs.im, rhs.re, acc.im)),
        )
    }

    #[inline(always)]
    fn mul_add<const USE_FMA: bool>(acc: Self, coeff: Self, val: Self) -> Self {
        Complex32::new(
            fma_f32::<USE_FMA>(
                coeff.re,
                val.re,
                fma_f32::<USE_FMA>(-coeff.im, val.im, acc.re),
            ),
            fma_f32::<USE_FMA>(
                coeff.re,
                val.im,
                fma_f32::<USE_FMA>(coeff.im, val.re, acc.im),
            ),
        )
    }

    fn to_any_scalar(self) -> AnyScalar {
        AnyScalar::from_value(self)
    }

    #[inline(always)]
    fn from_any_scalar(scalar: &AnyScalar) -> Self {
        Complex32::new(scalar.real() as f32, scalar.imag() as f32)
    }
}

impl BlockScalar for Complex64 {
    #[inline(always)]
    fn zero_val() -> Self {
        Complex64::new(0.0, 0.0)
    }

    #[inline(always)]
    fn add_val(self, rhs: Self) -> Self {
        Complex64::new(self.re + rhs.re, self.im + rhs.im)
    }

    #[inline(always)]
    fn neg_val(self) -> Self {
        Complex64::new(-self.re, -self.im)
    }

    #[inline(always)]
    fn mul_add_conj<const USE_FMA: bool>(acc: Self, lhs: Self, rhs: Self) -> Self {
        Complex64::new(
            fma_f64::<USE_FMA>(lhs.re, rhs.re, fma_f64::<USE_FMA>(lhs.im, rhs.im, acc.re)),
            fma_f64::<USE_FMA>(lhs.re, rhs.im, fma_f64::<USE_FMA>(-lhs.im, rhs.re, acc.im)),
        )
    }

    #[inline(always)]
    fn mul_add<const USE_FMA: bool>(acc: Self, coeff: Self, val: Self) -> Self {
        Complex64::new(
            fma_f64::<USE_FMA>(
                coeff.re,
                val.re,
                fma_f64::<USE_FMA>(-coeff.im, val.im, acc.re),
            ),
            fma_f64::<USE_FMA>(
                coeff.re,
                val.im,
                fma_f64::<USE_FMA>(coeff.im, val.re, acc.im),
            ),
        )
    }

    fn to_any_scalar(self) -> AnyScalar {
        AnyScalar::from_value(self)
    }

    #[inline(always)]
    fn from_any_scalar(scalar: &AnyScalar) -> Self {
        Complex64::new(scalar.real(), scalar.imag())
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn inner_products_tiled_avx2_override(
        basis: &[&[Self]],
        vector: &[Self],
    ) -> Option<Vec<Self>> {
        // SAFETY: caller verified AVX2+FMA via `#[target_feature(enable = "avx2,fma")]`.
        Some(unsafe { simd_x86::inner_products_tiled_c64_avx2_fma(basis, vector) })
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn axpy_many_tiled_avx2_override<const SUBTRACT: bool>(
        out: &mut [Self],
        basis: &[&[Self]],
        coeffs: &[Self],
    ) -> bool {
        // SAFETY: caller verified AVX2+FMA via `#[target_feature(enable = "avx2,fma")]`.
        unsafe { simd_x86::axpy_many_in_place_tiled_c64_avx2_fma::<SUBTRACT>(out, basis, coeffs) };
        true
    }
}

pub(super) trait RealToComplexScalar: BlockScalar {
    type PromotedComplex: BlockScalar;
    fn scale_add_to_complex<const USE_FMA: bool>(
        acc: Self::PromotedComplex,
        coeff: Self::PromotedComplex,
        val: Self,
    ) -> Self::PromotedComplex;
    fn to_promoted_complex(self) -> Self::PromotedComplex;
}

impl RealToComplexScalar for f32 {
    type PromotedComplex = Complex32;

    #[inline(always)]
    fn scale_add_to_complex<const USE_FMA: bool>(
        acc: Complex32,
        coeff: Complex32,
        val: f32,
    ) -> Complex32 {
        Complex32::new(
            fma_f32::<USE_FMA>(coeff.re, val, acc.re),
            fma_f32::<USE_FMA>(coeff.im, val, acc.im),
        )
    }

    #[inline(always)]
    fn to_promoted_complex(self) -> Complex32 {
        Complex32::new(self, 0.0)
    }
}

impl RealToComplexScalar for f64 {
    type PromotedComplex = Complex64;

    #[inline(always)]
    fn scale_add_to_complex<const USE_FMA: bool>(
        acc: Complex64,
        coeff: Complex64,
        val: f64,
    ) -> Complex64 {
        Complex64::new(
            fma_f64::<USE_FMA>(coeff.re, val, acc.re),
            fma_f64::<USE_FMA>(coeff.im, val, acc.im),
        )
    }

    #[inline(always)]
    fn to_promoted_complex(self) -> Complex64 {
        Complex64::new(self, 0.0)
    }
}

fn checked_dense_len(tensor: &IdxTensor) -> Option<usize> {
    tensor
        .indices
        .iter()
        .try_fold(1usize, |acc, idx| acc.checked_mul(idx.dim()))
}

fn try_dense_guard(tensor: &IdxTensor) -> Option<(DenseSliceGuard<'_>, DType, usize)> {
    if tensor.storage.deferred_error().is_some() || tensor.tracks_grad() {
        return None;
    }
    let expected_len = checked_dense_len(tensor)?;
    match &tensor.storage {
        IdxTensorStorage::Materialized(storage) => {
            if storage.storage_kind() != StorageKind::Dense {
                return None;
            }
            let dtype = storage.dtype();
            if !matches!(dtype, DType::F32 | DType::F64 | DType::C32 | DType::C64) {
                return None;
            }
            Some((DenseSliceGuard::Materialized(storage), dtype, expected_len))
        }
        IdxTensorStorage::Eager {
            inner,
            axis_classes,
        } => {
            if inner.tracks_grad() || !axis_classes.iter().copied().eq(0..tensor.indices.len()) {
                return None;
            }
            let dtype = inner.dtype();
            if !matches!(dtype, DType::F32 | DType::F64 | DType::C32 | DType::C64) {
                return None;
            }
            Some((
                DenseSliceGuard::Eager(inner.tensor_read()),
                dtype,
                expected_len,
            ))
        }
        IdxTensorStorage::Compact(_) | IdxTensorStorage::Deferred { .. } => None,
    }
}

fn extract_slice<'a, T: BlockScalar>(
    guard: &'a DenseSliceGuard<'a>,
    expected_len: usize,
) -> Option<&'a [T]> {
    let slice = match guard {
        DenseSliceGuard::Materialized(storage) => {
            <T as StorageScalar>::payload_view(storage).ok().flatten()?
        }
        DenseSliceGuard::Eager(read) => read.as_slice::<T>().ok()?,
    };
    (slice.len() == expected_len).then_some(slice)
}

fn can_use_fast_scalars(coefficients: &[AnyScalar]) -> bool {
    for scalar in coefficients {
        if scalar.tracks_grad() {
            return false;
        }
        #[cfg(feature = "global-defaults")]
        if scalar.as_tensor().is_err() {
            return false;
        }
    }
    true
}

fn select_runtime_template<'a>(
    primary: &'a IdxTensor,
    others: &[&'a IdxTensor],
) -> Option<&'a IdxTensor> {
    let mut owner: Option<(&'a IdxTensor, Arc<tenferro_ad::EagerRuntime>)> = None;
    for &tensor in std::iter::once(&primary).chain(others.iter()) {
        if let Some(runtime) = tensor.eager_runtime() {
            match &owner {
                None => owner = Some((tensor, runtime)),
                Some((_, existing)) => {
                    if !Arc::ptr_eq(existing, &runtime) {
                        return None;
                    }
                }
            }
        }
    }
    Some(owner.map_or(primary, |(tensor, _)| tensor))
}

fn collect_matching_guards<'a>(
    reference: &'a IdxTensor,
    others: &[&'a IdxTensor],
) -> Option<(DenseSliceGuard<'a>, Vec<DenseSliceGuard<'a>>, DType, usize)> {
    let (ref_guard, dtype, expected_len) = try_dense_guard(reference)?;
    let mut other_guards = Vec::with_capacity(others.len());
    for &tensor in others {
        if tensor.indices != reference.indices {
            return None;
        }
        let (guard, other_dtype, other_len) = try_dense_guard(tensor)?;
        if other_dtype != dtype || other_len != expected_len {
            return None;
        }
        other_guards.push(guard);
    }
    Some((ref_guard, other_guards, dtype, expected_len))
}

#[inline(always)]
fn dot_conj_single<T: BlockScalar, const USE_FMA: bool>(a: &[T], b: &[T]) -> T {
    let mut acc = [T::zero_val(); 4];
    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();
    // contraction-kernel-ok: operates on separate borrowed basis-vector slices without packing into a dense matrix copy.
    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        for lane in 0..4 {
            acc[lane] = T::mul_add_conj::<USE_FMA>(acc[lane], ac[lane], bc[lane]);
        }
    }
    let mut rem = T::zero_val();
    for (&av, &bv) in a_rem.iter().zip(b_rem.iter()) {
        rem = T::mul_add_conj::<USE_FMA>(rem, av, bv);
    }
    T::add_val(
        T::add_val(T::add_val(acc[0], acc[1]), T::add_val(acc[2], acc[3])),
        rem,
    )
}

/// Compute `out[i] = ⟨basis[i], vector⟩` over L1-cache tiles, processing four
/// basis columns per pass over each tile of `vector`.
#[inline(always)]
pub(super) fn inner_products_tiled_impl<T: BlockScalar, const USE_FMA: bool>(
    basis: &[&[T]],
    vector: &[T],
) -> Vec<T> {
    let m = basis.len();
    let n = vector.len();
    let mut out = vec![T::zero_val(); m];
    if m == 0 || n == 0 {
        return out;
    }

    let mut tile_start = 0usize;
    while tile_start < n {
        let tile_end = (tile_start + BLOCK_TILE_LEN).min(n);
        let w_tile = &vector[tile_start..tile_end];

        let mut col = 0usize;
        while col + 4 <= m {
            let s0 = &basis[col][tile_start..tile_end];
            let s1 = &basis[col + 1][tile_start..tile_end];
            let s2 = &basis[col + 2][tile_start..tile_end];
            let s3 = &basis[col + 3][tile_start..tile_end];
            let mut a0 = [T::zero_val(); 4];
            let mut a1 = [T::zero_val(); 4];
            let mut a2 = [T::zero_val(); 4];
            let mut a3 = [T::zero_val(); 4];
            let (w_chunks, w_rem) = w_tile.as_chunks::<4>();
            let (s0_chunks, s0_rem) = s0.as_chunks::<4>();
            let (s1_chunks, s1_rem) = s1.as_chunks::<4>();
            let (s2_chunks, s2_rem) = s2.as_chunks::<4>();
            let (s3_chunks, s3_rem) = s3.as_chunks::<4>();
            // contraction-kernel-ok: operates on separate borrowed basis-vector slices without packing into a dense matrix copy.
            for ((((wc, c0), c1), c2), c3) in w_chunks
                .iter()
                .zip(s0_chunks.iter())
                .zip(s1_chunks.iter())
                .zip(s2_chunks.iter())
                .zip(s3_chunks.iter())
            {
                for lane in 0..4 {
                    let wl = wc[lane];
                    a0[lane] = T::mul_add_conj::<USE_FMA>(a0[lane], c0[lane], wl);
                    a1[lane] = T::mul_add_conj::<USE_FMA>(a1[lane], c1[lane], wl);
                    a2[lane] = T::mul_add_conj::<USE_FMA>(a2[lane], c2[lane], wl);
                    a3[lane] = T::mul_add_conj::<USE_FMA>(a3[lane], c3[lane], wl);
                }
            }
            for ((((&wk, &v0), &v1), &v2), &v3) in
                w_rem.iter().zip(s0_rem).zip(s1_rem).zip(s2_rem).zip(s3_rem)
            {
                a0[0] = T::mul_add_conj::<USE_FMA>(a0[0], v0, wk);
                a1[0] = T::mul_add_conj::<USE_FMA>(a1[0], v1, wk);
                a2[0] = T::mul_add_conj::<USE_FMA>(a2[0], v2, wk);
                a3[0] = T::mul_add_conj::<USE_FMA>(a3[0], v3, wk);
            }
            out[col] = T::add_val(
                out[col],
                T::add_val(T::add_val(a0[0], a0[1]), T::add_val(a0[2], a0[3])),
            );
            out[col + 1] = T::add_val(
                out[col + 1],
                T::add_val(T::add_val(a1[0], a1[1]), T::add_val(a1[2], a1[3])),
            );
            out[col + 2] = T::add_val(
                out[col + 2],
                T::add_val(T::add_val(a2[0], a2[1]), T::add_val(a2[2], a2[3])),
            );
            out[col + 3] = T::add_val(
                out[col + 3],
                T::add_val(T::add_val(a3[0], a3[1]), T::add_val(a3[2], a3[3])),
            );
            col += 4;
        }

        while col < m {
            let dot = dot_conj_single::<T, USE_FMA>(&basis[col][tile_start..tile_end], w_tile);
            out[col] = T::add_val(out[col], dot);
            col += 1;
        }

        tile_start = tile_end;
    }

    out
}

/// Update `out[k] += sign * Σ_i coeffs[i] * basis[i][k]` over L1-cache tiles.
#[inline(always)]
pub(super) fn axpy_many_in_place_tiled_impl<
    T: BlockScalar,
    const SUBTRACT: bool,
    const USE_FMA: bool,
>(
    out: &mut [T],
    basis: &[&[T]],
    coeffs: &[T],
) {
    let m = basis.len();
    let n = out.len();
    if m == 0 || n == 0 {
        return;
    }

    let mut tile_start = 0usize;
    while tile_start < n {
        let tile_end = (tile_start + BLOCK_TILE_LEN).min(n);
        let out_tile = &mut out[tile_start..tile_end];

        let mut col = 0usize;
        while col + 4 <= m {
            let c0 = if SUBTRACT {
                T::neg_val(coeffs[col])
            } else {
                coeffs[col]
            };
            let c1 = if SUBTRACT {
                T::neg_val(coeffs[col + 1])
            } else {
                coeffs[col + 1]
            };
            let c2 = if SUBTRACT {
                T::neg_val(coeffs[col + 2])
            } else {
                coeffs[col + 2]
            };
            let c3 = if SUBTRACT {
                T::neg_val(coeffs[col + 3])
            } else {
                coeffs[col + 3]
            };
            let s0 = &basis[col][tile_start..tile_end];
            let s1 = &basis[col + 1][tile_start..tile_end];
            let s2 = &basis[col + 2][tile_start..tile_end];
            let s3 = &basis[col + 3][tile_start..tile_end];
            // contraction-kernel-ok: updates output tile in place from separate borrowed basis-vector slices without packing.
            for ((((ok, &v0), &v1), &v2), &v3) in
                out_tile.iter_mut().zip(s0).zip(s1).zip(s2).zip(s3)
            {
                let mut acc = *ok;
                acc = T::mul_add::<USE_FMA>(acc, c0, v0);
                acc = T::mul_add::<USE_FMA>(acc, c1, v1);
                acc = T::mul_add::<USE_FMA>(acc, c2, v2);
                acc = T::mul_add::<USE_FMA>(acc, c3, v3);
                *ok = acc;
            }
            col += 4;
        }

        while col < m {
            let c = if SUBTRACT {
                T::neg_val(coeffs[col])
            } else {
                coeffs[col]
            };
            let s = &basis[col][tile_start..tile_end];
            for (ok, &vk) in out_tile.iter_mut().zip(s) {
                *ok = T::mul_add::<USE_FMA>(*ok, c, vk);
            }
            col += 1;
        }

        tile_start = tile_end;
    }
}

/// Update complex `out[k] += sign * Σ_i coeffs[i] * basis[i][k]` for real basis
/// slices and complex coefficients.
#[inline(always)]
pub(super) fn axpy_many_real_to_complex_tiled_impl<
    R: RealToComplexScalar,
    const SUBTRACT: bool,
    const USE_FMA: bool,
>(
    out: &mut [R::PromotedComplex],
    basis: &[&[R]],
    coeffs: &[R::PromotedComplex],
) {
    let m = basis.len();
    let n = out.len();
    if m == 0 || n == 0 {
        return;
    }

    let mut tile_start = 0usize;
    while tile_start < n {
        let tile_end = (tile_start + BLOCK_TILE_LEN).min(n);
        let out_tile = &mut out[tile_start..tile_end];

        let mut col = 0usize;
        while col + 4 <= m {
            let c0 = if SUBTRACT {
                R::PromotedComplex::neg_val(coeffs[col])
            } else {
                coeffs[col]
            };
            let c1 = if SUBTRACT {
                R::PromotedComplex::neg_val(coeffs[col + 1])
            } else {
                coeffs[col + 1]
            };
            let c2 = if SUBTRACT {
                R::PromotedComplex::neg_val(coeffs[col + 2])
            } else {
                coeffs[col + 2]
            };
            let c3 = if SUBTRACT {
                R::PromotedComplex::neg_val(coeffs[col + 3])
            } else {
                coeffs[col + 3]
            };
            let s0 = &basis[col][tile_start..tile_end];
            let s1 = &basis[col + 1][tile_start..tile_end];
            let s2 = &basis[col + 2][tile_start..tile_end];
            let s3 = &basis[col + 3][tile_start..tile_end];
            // contraction-kernel-ok: combines real basis slices with complex coefficients in place without packing or promoting each basis vector.
            for ((((ok, &v0), &v1), &v2), &v3) in
                out_tile.iter_mut().zip(s0).zip(s1).zip(s2).zip(s3)
            {
                let mut acc = *ok;
                acc = R::scale_add_to_complex::<USE_FMA>(acc, c0, v0);
                acc = R::scale_add_to_complex::<USE_FMA>(acc, c1, v1);
                acc = R::scale_add_to_complex::<USE_FMA>(acc, c2, v2);
                acc = R::scale_add_to_complex::<USE_FMA>(acc, c3, v3);
                *ok = acc;
            }
            col += 4;
        }

        while col < m {
            let c = if SUBTRACT {
                R::PromotedComplex::neg_val(coeffs[col])
            } else {
                coeffs[col]
            };
            let s = &basis[col][tile_start..tile_end];
            for (ok, &vk) in out_tile.iter_mut().zip(s) {
                *ok = R::scale_add_to_complex::<USE_FMA>(*ok, c, vk);
            }
            col += 1;
        }

        tile_start = tile_end;
    }
}

#[inline(always)]
fn cgs2_in_place_tiled_impl<T: BlockScalar, const USE_FMA: bool>(
    w: &mut [T],
    basis: &[&[T]],
) -> Vec<T> {
    let mut h = inner_products_tiled_impl::<T, USE_FMA>(basis, w);
    axpy_many_in_place_tiled_impl::<T, true, USE_FMA>(w, basis, &h);
    let corrections = inner_products_tiled_impl::<T, USE_FMA>(basis, w);
    axpy_many_in_place_tiled_impl::<T, true, USE_FMA>(w, basis, &corrections);
    for (hi, ci) in h.iter_mut().zip(corrections) {
        *hi = T::add_val(*hi, ci);
    }
    h
}

#[cfg(test)]
std::thread_local! {
    static FORCE_SCALAR_DISPATCH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn with_forced_scalar_block_ops<R>(f: impl FnOnce() -> R) -> R {
    FORCE_SCALAR_DISPATCH.with(|flag| {
        let prev = flag.replace(true);
        let result = f();
        flag.set(prev);
        result
    })
}

#[inline]
fn allow_runtime_simd() -> bool {
    #[cfg(test)]
    {
        !FORCE_SCALAR_DISPATCH.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        true
    }
}

fn inner_products_tiled<T: BlockScalar>(basis: &[&[T]], vector: &[T]) -> Vec<T> {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if allow_runtime_simd() {
        if let Some(out) = simd_x86::try_inner_products_avx2_fma(basis, vector) {
            return out;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if allow_runtime_simd() {
        return inner_products_tiled_impl::<T, true>(basis, vector);
    }
    inner_products_tiled_impl::<T, false>(basis, vector)
}

fn axpy_many_in_place_tiled<T: BlockScalar, const SUBTRACT: bool>(
    out: &mut [T],
    basis: &[&[T]],
    coeffs: &[T],
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if allow_runtime_simd() && simd_x86::try_axpy_many_avx2_fma::<T, SUBTRACT>(out, basis, coeffs) {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if allow_runtime_simd() {
        axpy_many_in_place_tiled_impl::<T, SUBTRACT, true>(out, basis, coeffs);
        return;
    }
    axpy_many_in_place_tiled_impl::<T, SUBTRACT, false>(out, basis, coeffs);
}

fn axpy_many_real_to_complex_tiled<R: RealToComplexScalar, const SUBTRACT: bool>(
    out: &mut [R::PromotedComplex],
    basis: &[&[R]],
    coeffs: &[R::PromotedComplex],
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if allow_runtime_simd()
        && simd_x86::try_axpy_many_real_to_complex_avx2_fma::<R, SUBTRACT>(out, basis, coeffs)
    {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if allow_runtime_simd() {
        axpy_many_real_to_complex_tiled_impl::<R, SUBTRACT, true>(out, basis, coeffs);
        return;
    }
    axpy_many_real_to_complex_tiled_impl::<R, SUBTRACT, false>(out, basis, coeffs);
}

fn cgs2_in_place_tiled<T: BlockScalar>(w: &mut [T], basis: &[&[T]]) -> Vec<T> {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if allow_runtime_simd() {
        if let Some(out) = simd_x86::try_cgs2_avx2_fma(w, basis) {
            return out;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if allow_runtime_simd() {
        return cgs2_in_place_tiled_impl::<T, true>(w, basis);
    }
    cgs2_in_place_tiled_impl::<T, false>(w, basis)
}

fn inner_products_typed<T: BlockScalar>(
    basis_guards: &[DenseSliceGuard<'_>],
    vec_guard: &DenseSliceGuard<'_>,
    expected_len: usize,
) -> Option<Vec<AnyScalar>> {
    let w_slice = extract_slice::<T>(vec_guard, expected_len)?;
    let mut basis_slices = Vec::with_capacity(basis_guards.len());
    for guard in basis_guards {
        basis_slices.push(extract_slice::<T>(guard, expected_len)?);
    }
    let dots = inner_products_tiled(&basis_slices, w_slice);
    Some(dots.into_iter().map(T::to_any_scalar).collect())
}

fn linear_combination_same_dtype<T: BlockScalar>(
    template: &IdxTensor,
    guards: &[DenseSliceGuard<'_>],
    coefficients: &[AnyScalar],
    expected_len: usize,
) -> Option<std::result::Result<IdxTensor, IdxTensorError>> {
    let mut slices = Vec::with_capacity(guards.len());
    for guard in guards {
        slices.push(extract_slice::<T>(guard, expected_len)?);
    }
    let coeffs: Vec<T> = coefficients.iter().map(T::from_any_scalar).collect();
    let mut out = vec![T::zero_val(); expected_len];
    axpy_many_in_place_tiled::<T, false>(&mut out, &slices, &coeffs);
    Some(IdxTensor::from_dense_like(
        template,
        template.indices.clone(),
        out,
    ))
}

fn linear_combination_real_to_complex<R: RealToComplexScalar>(
    template: &IdxTensor,
    guards: &[DenseSliceGuard<'_>],
    coefficients: &[AnyScalar],
    expected_len: usize,
) -> Option<std::result::Result<IdxTensor, IdxTensorError>> {
    let mut slices = Vec::with_capacity(guards.len());
    for guard in guards {
        slices.push(extract_slice::<R>(guard, expected_len)?);
    }
    let coeffs: Vec<R::PromotedComplex> = coefficients
        .iter()
        .map(R::PromotedComplex::from_any_scalar)
        .collect();
    let mut out = vec![R::PromotedComplex::zero_val(); expected_len];
    axpy_many_real_to_complex_tiled::<R, false>(&mut out, &slices, &coeffs);
    Some(IdxTensor::from_dense_like(
        template,
        template.indices.clone(),
        out,
    ))
}

fn subtract_linear_combination_same_dtype<T: BlockScalar>(
    template: &IdxTensor,
    self_guard: &DenseSliceGuard<'_>,
    basis_guards: &[DenseSliceGuard<'_>],
    coefficients: &[AnyScalar],
    expected_len: usize,
) -> Option<std::result::Result<IdxTensor, IdxTensorError>> {
    let self_slice = extract_slice::<T>(self_guard, expected_len)?;
    let mut basis_slices = Vec::with_capacity(basis_guards.len());
    for guard in basis_guards {
        basis_slices.push(extract_slice::<T>(guard, expected_len)?);
    }
    let coeffs: Vec<T> = coefficients.iter().map(T::from_any_scalar).collect();
    let mut out = self_slice.to_vec();
    axpy_many_in_place_tiled::<T, true>(&mut out, &basis_slices, &coeffs);
    Some(IdxTensor::from_dense_like(
        template,
        template.indices.clone(),
        out,
    ))
}

fn subtract_linear_combination_real_to_complex<R: RealToComplexScalar>(
    template: &IdxTensor,
    self_guard: &DenseSliceGuard<'_>,
    basis_guards: &[DenseSliceGuard<'_>],
    coefficients: &[AnyScalar],
    expected_len: usize,
) -> Option<std::result::Result<IdxTensor, IdxTensorError>> {
    let self_slice = extract_slice::<R>(self_guard, expected_len)?;
    let mut basis_slices = Vec::with_capacity(basis_guards.len());
    for guard in basis_guards {
        basis_slices.push(extract_slice::<R>(guard, expected_len)?);
    }
    let coeffs: Vec<R::PromotedComplex> = coefficients
        .iter()
        .map(R::PromotedComplex::from_any_scalar)
        .collect();
    let mut out: Vec<R::PromotedComplex> = self_slice
        .iter()
        .copied()
        .map(R::to_promoted_complex)
        .collect();
    axpy_many_real_to_complex_tiled::<R, true>(&mut out, &basis_slices, &coeffs);
    Some(IdxTensor::from_dense_like(
        template,
        template.indices.clone(),
        out,
    ))
}

fn orthogonalize_cgs2_typed<T: BlockScalar>(
    template: &IdxTensor,
    self_guard: &DenseSliceGuard<'_>,
    basis_guards: &[DenseSliceGuard<'_>],
    expected_len: usize,
) -> Option<std::result::Result<(IdxTensor, Vec<AnyScalar>), IdxTensorError>> {
    let self_slice = extract_slice::<T>(self_guard, expected_len)?;
    let mut basis_slices = Vec::with_capacity(basis_guards.len());
    for guard in basis_guards {
        basis_slices.push(extract_slice::<T>(guard, expected_len)?);
    }
    let mut out = self_slice.to_vec();
    let projections = cgs2_in_place_tiled(&mut out, &basis_slices);
    let residual = match IdxTensor::from_dense_like(template, template.indices.clone(), out) {
        Ok(tensor) => tensor,
        Err(err) => return Some(Err(err)),
    };
    let scalars = projections.into_iter().map(T::to_any_scalar).collect();
    Some(Ok((residual, scalars)))
}

impl IdxTensor {
    /// Compute inner products `⟨basis[i], vector⟩` for each tensor in `basis`.
    ///
    /// Uses a tiled fast path over borrowed contiguous host slices when all
    /// operands are dense, untracked, and share exact index order and dtype;
    /// otherwise falls back to [`IdxTensor::inner_product`] per basis vector.
    ///
    /// # Errors
    /// Returns [`IdxTensorError`] when any operand has an incompatible index
    /// space or fails during contraction or materialization.
    pub(crate) fn inner_products_batched(
        basis: &[&Self],
        vector: &Self,
    ) -> std::result::Result<Vec<AnyScalar>, IdxTensorError> {
        if basis.is_empty() {
            return Ok(Vec::new());
        }
        if let Some((vec_guard, basis_guards, dtype, expected_len)) =
            collect_matching_guards(vector, basis)
        {
            if select_runtime_template(vector, basis).is_some() {
                let fast = match dtype {
                    DType::F32 => {
                        inner_products_typed::<f32>(&basis_guards, &vec_guard, expected_len)
                    }
                    DType::F64 => {
                        inner_products_typed::<f64>(&basis_guards, &vec_guard, expected_len)
                    }
                    DType::C32 => {
                        inner_products_typed::<Complex32>(&basis_guards, &vec_guard, expected_len)
                    }
                    DType::C64 => {
                        inner_products_typed::<Complex64>(&basis_guards, &vec_guard, expected_len)
                    }
                    _ => None,
                };
                if let Some(results) = fast {
                    return Ok(results);
                }
            }
        }

        let mut results = Vec::with_capacity(basis.len());
        for basis_vector in basis {
            results.push(basis_vector.inner_product(vector)?);
        }
        Ok(results)
    }

    /// Compute `Σ_i coefficients[i] * vectors[i]` in a single allocation when
    /// all operands qualify for the dense host-contiguous fast path.
    ///
    /// # Errors
    /// Returns [`IdxTensorError`] when `vectors` is empty, when lengths differ,
    /// or when any operand fails validation or arithmetic.
    pub(crate) fn linear_combination_batched(
        vectors: &[&Self],
        coefficients: &[AnyScalar],
    ) -> std::result::Result<Self, IdxTensorError> {
        if vectors.is_empty() {
            return Err(anyhow::anyhow!("linear_combination requires at least one vector").into());
        }
        if vectors.len() != coefficients.len() {
            return Err(anyhow::anyhow!(
                "linear_combination: vector count {} does not match coefficient count {}",
                vectors.len(),
                coefficients.len()
            )
            .into());
        }

        let first = vectors[0];
        let rest = &vectors[1..];
        if can_use_fast_scalars(coefficients) {
            if let Some(template) = select_runtime_template(first, rest) {
                if let Some((first_guard, rest_guards, dtype, expected_len)) =
                    collect_matching_guards(first, rest)
                {
                    let mut all_guards = Vec::with_capacity(vectors.len());
                    all_guards.push(first_guard);
                    all_guards.extend(rest_guards);
                    let any_complex = coefficients.iter().any(AnyScalar::is_complex);
                    let fast = match (dtype, any_complex) {
                        (DType::F32, false) => linear_combination_same_dtype::<f32>(
                            template,
                            &all_guards,
                            coefficients,
                            expected_len,
                        ),
                        (DType::F32, true) => linear_combination_real_to_complex::<f32>(
                            template,
                            &all_guards,
                            coefficients,
                            expected_len,
                        ),
                        (DType::F64, false) => linear_combination_same_dtype::<f64>(
                            template,
                            &all_guards,
                            coefficients,
                            expected_len,
                        ),
                        (DType::F64, true) => linear_combination_real_to_complex::<f64>(
                            template,
                            &all_guards,
                            coefficients,
                            expected_len,
                        ),
                        (DType::C32, _) => linear_combination_same_dtype::<Complex32>(
                            template,
                            &all_guards,
                            coefficients,
                            expected_len,
                        ),
                        (DType::C64, _) => linear_combination_same_dtype::<Complex64>(
                            template,
                            &all_guards,
                            coefficients,
                            expected_len,
                        ),
                        _ => None,
                    };
                    if let Some(result) = fast {
                        return result;
                    }
                }
            }
        }

        let mut acc = first.scale(coefficients[0].clone())?;
        for (vector, coefficient) in rest.iter().zip(&coefficients[1..]) {
            acc = acc.axpby(AnyScalar::new_real(1.0), vector, coefficient.clone())?;
        }
        Ok(acc)
    }

    /// Compute `self - Σ_i coefficients[i] * vectors[i]` in a single allocation
    /// when all operands qualify for the dense host-contiguous fast path.
    ///
    /// # Errors
    /// Returns [`IdxTensorError`] when lengths differ or when any operand fails
    /// validation or arithmetic.
    pub(crate) fn subtract_linear_combination_batched(
        &self,
        vectors: &[&Self],
        coefficients: &[AnyScalar],
    ) -> std::result::Result<Self, IdxTensorError> {
        if vectors.len() != coefficients.len() {
            return Err(anyhow::anyhow!(
                "subtract_linear_combination: vector count {} does not match coefficient count {}",
                vectors.len(),
                coefficients.len()
            )
            .into());
        }
        if vectors.is_empty() {
            return Ok(self.clone());
        }

        if can_use_fast_scalars(coefficients) {
            if let Some(template) = select_runtime_template(self, vectors) {
                if let Some((self_guard, basis_guards, dtype, expected_len)) =
                    collect_matching_guards(self, vectors)
                {
                    let any_complex = coefficients.iter().any(AnyScalar::is_complex);
                    let fast = match (dtype, any_complex) {
                        (DType::F32, false) => subtract_linear_combination_same_dtype::<f32>(
                            template,
                            &self_guard,
                            &basis_guards,
                            coefficients,
                            expected_len,
                        ),
                        (DType::F32, true) => subtract_linear_combination_real_to_complex::<f32>(
                            template,
                            &self_guard,
                            &basis_guards,
                            coefficients,
                            expected_len,
                        ),
                        (DType::F64, false) => subtract_linear_combination_same_dtype::<f64>(
                            template,
                            &self_guard,
                            &basis_guards,
                            coefficients,
                            expected_len,
                        ),
                        (DType::F64, true) => subtract_linear_combination_real_to_complex::<f64>(
                            template,
                            &self_guard,
                            &basis_guards,
                            coefficients,
                            expected_len,
                        ),
                        (DType::C32, _) => subtract_linear_combination_same_dtype::<Complex32>(
                            template,
                            &self_guard,
                            &basis_guards,
                            coefficients,
                            expected_len,
                        ),
                        (DType::C64, _) => subtract_linear_combination_same_dtype::<Complex64>(
                            template,
                            &self_guard,
                            &basis_guards,
                            coefficients,
                            expected_len,
                        ),
                        _ => None,
                    };
                    if let Some(result) = fast {
                        return result;
                    }
                }
            }
        }

        let Some((first_vector, rest_vectors)) = vectors.split_first() else {
            return Ok(self.clone());
        };
        let mut acc = self.axpby(
            AnyScalar::new_real(1.0),
            first_vector,
            AnyScalar::new_real(0.0) - coefficients[0].clone(),
        )?;
        for (vector, coefficient) in rest_vectors.iter().zip(&coefficients[1..]) {
            acc = acc.axpby(
                AnyScalar::new_real(1.0),
                vector,
                AnyScalar::new_real(0.0) - coefficient.clone(),
            )?;
        }
        Ok(acc)
    }

    /// Perform two-pass classical Gram-Schmidt (CGS2) of `self` against `basis`
    /// in place within a single output buffer when all operands qualify for the
    /// dense host-contiguous fast path.
    ///
    /// # Errors
    /// Returns [`IdxTensorError`] when any operand has an incompatible index
    /// space or fails during contraction, arithmetic, or materialization.
    pub(crate) fn orthogonalize_cgs2_batched(
        &self,
        basis: &[&Self],
    ) -> std::result::Result<(Self, Vec<AnyScalar>), IdxTensorError> {
        if basis.is_empty() {
            return Ok((self.clone(), Vec::new()));
        }

        if let Some(template) = select_runtime_template(self, basis) {
            if let Some((self_guard, basis_guards, dtype, expected_len)) =
                collect_matching_guards(self, basis)
            {
                let fast = match dtype {
                    DType::F32 => orthogonalize_cgs2_typed::<f32>(
                        template,
                        &self_guard,
                        &basis_guards,
                        expected_len,
                    ),
                    DType::F64 => orthogonalize_cgs2_typed::<f64>(
                        template,
                        &self_guard,
                        &basis_guards,
                        expected_len,
                    ),
                    DType::C32 => orthogonalize_cgs2_typed::<Complex32>(
                        template,
                        &self_guard,
                        &basis_guards,
                        expected_len,
                    ),
                    DType::C64 => orthogonalize_cgs2_typed::<Complex64>(
                        template,
                        &self_guard,
                        &basis_guards,
                        expected_len,
                    ),
                    _ => None,
                };
                if let Some(result) = fast {
                    return result;
                }
            }
        }

        let mut projections = Self::inner_products_batched(basis, self)?;
        let w1 = self.subtract_linear_combination_batched(basis, &projections)?;
        let corrections = Self::inner_products_batched(basis, &w1)?;
        let w2 = w1.subtract_linear_combination_batched(basis, &corrections)?;
        for (h_i, correction) in projections.iter_mut().zip(corrections) {
            *h_i = h_i.clone() + correction;
        }
        Ok((w2, projections))
    }
}
