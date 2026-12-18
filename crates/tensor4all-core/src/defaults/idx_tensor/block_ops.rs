//! Batched dense vector-space operations for [`IdxTensor`].
//!
//! These methods back [`TensorVectorSpace::inner_products`],
//! [`TensorVectorSpace::linear_combination`],
//! [`TensorVectorSpace::subtract_linear_combination`],
//! [`TensorVectorSpace::orthogonalize_cgs2`], and
//! [`TensorVectorSpace::try_orthogonalize_cgs2_complex`] with portable L1-tiled
//! passes over borrowed host-contiguous payloads when all operands are dense,
//! untracked, have unique indices with matching per-axis dimensions and order,
//! homogeneous floating dtype, and homogeneous storage ownership (either all
//! runtime-free `Materialized` or all `Eager` in the same `EagerRuntime`).
//!
//! Any operand outside that fast path (tracked AD tensors/scalars, structured
//! or diagonal storage, non-contiguous or device-resident payloads, permuted
//! indices, duplicate indices, mismatched per-axis dimensions, mixed dtypes,
//! mixed `Materialized`/`Eager` or distinct eager runtimes, or deferred errors)
//! delegates to the generic per-vector path so validation, AD metadata,
//! ownership, and error semantics stay identical.

use super::{IdxTensor, IdxTensorError, IdxTensorStorage};
use crate::any_scalar::AnyScalar;
use crate::defaults::DynIndex;
use crate::index_like::IndexLike;
use num_complex::{Complex32, Complex64};
use std::sync::Arc;
use tenferro::{DType, TensorRead};
use tenferro_ad::EagerRuntime;
use tensor4all_tensorbackend::{
    dense_native_tensor_from_col_major_owned, ScalarTensorElement, Storage, StorageKind,
    StorageScalar, TensorElement,
};

/// Tile length (in elements) chosen so a single `Complex64` tile (16 KiB)
/// remains resident in L1 data cache while sweeping across basis vectors.
const BLOCK_TILE_LEN: usize = 1024;

// Keep `Eager(TensorRead<'a>)` inline so a single `Vec<DenseSliceGuard<'a>>`
// allocation holds all basis guards instead of boxing each `TensorRead` separately.
#[allow(clippy::large_enum_variant)]
enum DenseSliceGuard<'a> {
    Materialized(&'a Storage),
    Eager(TensorRead<'a>),
}

#[derive(Clone)]
enum DenseOwnership {
    Materialized,
    Eager(Arc<EagerRuntime>),
}

trait BlockScalar: Copy + ScalarTensorElement + TensorElement + StorageScalar {
    fn zero_val() -> Self;
    fn add_val(self, rhs: Self) -> Self;
    fn neg_val(self) -> Self;
    /// Compute `acc + conj(lhs) * rhs` with exact product grouping.
    fn mul_add_conj(acc: Self, lhs: Self, rhs: Self) -> Self;
    /// Compute `acc + coeff * val` with exact product grouping.
    fn mul_add(acc: Self, coeff: Self, val: Self) -> Self;
    fn from_any_scalar(scalar: &AnyScalar) -> Self;
    fn to_complex64(self) -> Complex64;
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
    fn mul_add_conj(acc: Self, lhs: Self, rhs: Self) -> Self {
        acc + (lhs * rhs)
    }

    #[inline(always)]
    fn mul_add(acc: Self, coeff: Self, val: Self) -> Self {
        acc + (coeff * val)
    }

    #[inline(always)]
    fn from_any_scalar(scalar: &AnyScalar) -> Self {
        scalar.real() as f32
    }

    #[inline(always)]
    fn to_complex64(self) -> Complex64 {
        Complex64::new(f64::from(self), 0.0)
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
    fn mul_add_conj(acc: Self, lhs: Self, rhs: Self) -> Self {
        acc + (lhs * rhs)
    }

    #[inline(always)]
    fn mul_add(acc: Self, coeff: Self, val: Self) -> Self {
        acc + (coeff * val)
    }

    #[inline(always)]
    fn from_any_scalar(scalar: &AnyScalar) -> Self {
        scalar.real()
    }

    #[inline(always)]
    fn to_complex64(self) -> Complex64 {
        Complex64::new(self, 0.0)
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
    fn mul_add_conj(acc: Self, lhs: Self, rhs: Self) -> Self {
        Complex32::new(
            acc.re + (lhs.re * rhs.re + lhs.im * rhs.im),
            acc.im + (lhs.re * rhs.im - lhs.im * rhs.re),
        )
    }

    #[inline(always)]
    fn mul_add(acc: Self, coeff: Self, val: Self) -> Self {
        Complex32::new(
            acc.re + (coeff.re * val.re - coeff.im * val.im),
            acc.im + (coeff.re * val.im + coeff.im * val.re),
        )
    }

    #[inline(always)]
    fn from_any_scalar(scalar: &AnyScalar) -> Self {
        Complex32::new(scalar.real() as f32, scalar.imag() as f32)
    }

    #[inline(always)]
    fn to_complex64(self) -> Complex64 {
        Complex64::new(f64::from(self.re), f64::from(self.im))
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
    fn mul_add_conj(acc: Self, lhs: Self, rhs: Self) -> Self {
        Complex64::new(
            acc.re + (lhs.re * rhs.re + lhs.im * rhs.im),
            acc.im + (lhs.re * rhs.im - lhs.im * rhs.re),
        )
    }

    #[inline(always)]
    fn mul_add(acc: Self, coeff: Self, val: Self) -> Self {
        Complex64::new(
            acc.re + (coeff.re * val.re - coeff.im * val.im),
            acc.im + (coeff.re * val.im + coeff.im * val.re),
        )
    }

    #[inline(always)]
    fn from_any_scalar(scalar: &AnyScalar) -> Self {
        Complex64::new(scalar.real(), scalar.imag())
    }

    #[inline(always)]
    fn to_complex64(self) -> Complex64 {
        self
    }
}

trait RealToComplexScalar: BlockScalar {
    type PromotedComplex: BlockScalar;
    fn scale_add_to_complex(
        acc: Self::PromotedComplex,
        coeff: Self::PromotedComplex,
        val: Self,
    ) -> Self::PromotedComplex;
    fn to_promoted_complex(self) -> Self::PromotedComplex;
}

impl RealToComplexScalar for f32 {
    type PromotedComplex = Complex32;

    #[inline(always)]
    fn scale_add_to_complex(acc: Complex32, coeff: Complex32, val: f32) -> Complex32 {
        Complex32::new(acc.re + coeff.re * val, acc.im + coeff.im * val)
    }

    #[inline(always)]
    fn to_promoted_complex(self) -> Complex32 {
        Complex32::new(self, 0.0)
    }
}

impl RealToComplexScalar for f64 {
    type PromotedComplex = Complex64;

    #[inline(always)]
    fn scale_add_to_complex(acc: Complex64, coeff: Complex64, val: f64) -> Complex64 {
        Complex64::new(acc.re + coeff.re * val, acc.im + coeff.im * val)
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

fn indices_match_with_dims(lhs: &[DynIndex], rhs: &[DynIndex]) -> bool {
    lhs.len() == rhs.len()
        && lhs
            .iter()
            .zip(rhs.iter())
            .all(|(a, b)| a == b && a.dim() == b.dim())
}

fn payload_dims_match_indices(payload_dims: &[usize], indices: &[DynIndex]) -> bool {
    payload_dims.len() == indices.len()
        && payload_dims
            .iter()
            .zip(indices.iter())
            .all(|(&pdim, idx)| pdim == idx.dim())
}

fn try_dense_guard(
    tensor: &IdxTensor,
) -> Option<(DenseSliceGuard<'_>, DenseOwnership, DType, usize)> {
    if tensor.storage.deferred_error().is_some() || tensor.tracks_grad() {
        return None;
    }
    let expected_len = checked_dense_len(tensor)?;
    match &tensor.storage {
        IdxTensorStorage::Materialized(storage) => {
            if storage.storage_kind() != StorageKind::Dense
                || !payload_dims_match_indices(storage.payload_dims(), &tensor.indices)
            {
                return None;
            }
            let dtype = storage.dtype();
            if !matches!(dtype, DType::F32 | DType::F64 | DType::C32 | DType::C64) {
                return None;
            }
            Some((
                DenseSliceGuard::Materialized(storage),
                DenseOwnership::Materialized,
                dtype,
                expected_len,
            ))
        }
        IdxTensorStorage::Eager {
            inner,
            axis_classes,
        } => {
            if inner.tracks_grad()
                || !axis_classes.iter().copied().eq(0..tensor.indices.len())
                || !payload_dims_match_indices(inner.shape(), &tensor.indices)
            {
                return None;
            }
            let dtype = inner.dtype();
            if !matches!(dtype, DType::F32 | DType::F64 | DType::C32 | DType::C64) {
                return None;
            }
            Some((
                DenseSliceGuard::Eager(inner.tensor_read()),
                DenseOwnership::Eager(Arc::clone(inner.runtime())),
                dtype,
                expected_len,
            ))
        }
        IdxTensorStorage::Compact(_) | IdxTensorStorage::Deferred { .. } => None,
    }
}

fn ownership_matches(lhs: &DenseOwnership, rhs: &DenseOwnership) -> bool {
    match (lhs, rhs) {
        (DenseOwnership::Materialized, DenseOwnership::Materialized) => true,
        (DenseOwnership::Eager(a), DenseOwnership::Eager(b)) => Arc::ptr_eq(a, b),
        _ => false,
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

fn all_scalars_in_f32_range(coefficients: &[AnyScalar]) -> bool {
    coefficients
        .iter()
        .all(AnyScalar::is_in_single_precision_range)
}

fn collect_matching_guards<'a>(
    reference: &'a IdxTensor,
    others: &[&'a IdxTensor],
) -> Option<(
    DenseSliceGuard<'a>,
    Vec<DenseSliceGuard<'a>>,
    DenseOwnership,
    DType,
    usize,
)> {
    // Reject repeated indices (e.g. `[i, i]` produced by `replaceind`) before
    // admitting any tensor to the batched dense fast path.
    if !IdxTensor::indices_are_unique(&reference.indices) {
        return None;
    }
    let (ref_guard, ref_ownership, dtype, expected_len) = try_dense_guard(reference)?;
    let mut other_guards = Vec::with_capacity(others.len());
    for &tensor in others {
        if !indices_match_with_dims(&tensor.indices, &reference.indices) {
            return None;
        }
        let (guard, other_ownership, other_dtype, other_len) = try_dense_guard(tensor)?;
        if other_dtype != dtype
            || other_len != expected_len
            || !ownership_matches(&ref_ownership, &other_ownership)
        {
            return None;
        }
        other_guards.push(guard);
    }
    Some((ref_guard, other_guards, ref_ownership, dtype, expected_len))
}

fn publish_dense_tensor<T: TensorElement + StorageScalar>(
    ownership: &DenseOwnership,
    indices: Vec<DynIndex>,
    data: Vec<T>,
) -> std::result::Result<IdxTensor, IdxTensorError> {
    match ownership {
        DenseOwnership::Materialized => IdxTensor::from_host_dense(indices, data),
        DenseOwnership::Eager(runtime) => {
            let dims = IdxTensor::expected_dims_from_indices(&indices);
            IdxTensor::validate_indices(&indices)?;
            IdxTensor::validate_dense_payload_len(data.len(), &dims)?;
            let native = dense_native_tensor_from_col_major_owned(data, &dims)?;
            IdxTensor::from_inner(
                indices,
                IdxTensor::untracked_inner(native, Arc::clone(runtime))?,
            )
            .map_err(IdxTensorError::from)
        }
    }
}

fn publish_scalar<T: BlockScalar>(
    ownership: &DenseOwnership,
    value: T,
) -> std::result::Result<AnyScalar, IdxTensorError> {
    let rank0 = publish_dense_tensor(ownership, Vec::new(), vec![value])?;
    Ok(AnyScalar::from_published(value, rank0))
}

#[inline(always)]
fn dot_conj_single<T: BlockScalar>(a: &[T], b: &[T]) -> T {
    let mut acc = [T::zero_val(); 4];
    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();
    // contraction-kernel-ok: operates on separate borrowed basis-vector slices without packing into a dense matrix copy.
    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        for lane in 0..4 {
            acc[lane] = T::mul_add_conj(acc[lane], ac[lane], bc[lane]);
        }
    }
    let mut rem = T::zero_val();
    for (&av, &bv) in a_rem.iter().zip(b_rem.iter()) {
        rem = T::mul_add_conj(rem, av, bv);
    }
    T::add_val(
        T::add_val(T::add_val(acc[0], acc[1]), T::add_val(acc[2], acc[3])),
        rem,
    )
}

/// Compute `out[i] = ⟨basis[i], vector⟩` over L1-cache tiles, processing four
/// basis columns per pass over each tile of `vector`.
fn inner_products_tiled<T: BlockScalar>(basis: &[&[T]], vector: &[T]) -> Vec<T> {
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
                    a0[lane] = T::mul_add_conj(a0[lane], c0[lane], wl);
                    a1[lane] = T::mul_add_conj(a1[lane], c1[lane], wl);
                    a2[lane] = T::mul_add_conj(a2[lane], c2[lane], wl);
                    a3[lane] = T::mul_add_conj(a3[lane], c3[lane], wl);
                }
            }
            for ((((&wk, &v0), &v1), &v2), &v3) in
                w_rem.iter().zip(s0_rem).zip(s1_rem).zip(s2_rem).zip(s3_rem)
            {
                a0[0] = T::mul_add_conj(a0[0], v0, wk);
                a1[0] = T::mul_add_conj(a1[0], v1, wk);
                a2[0] = T::mul_add_conj(a2[0], v2, wk);
                a3[0] = T::mul_add_conj(a3[0], v3, wk);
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
            let dot = dot_conj_single(&basis[col][tile_start..tile_end], w_tile);
            out[col] = T::add_val(out[col], dot);
            col += 1;
        }

        tile_start = tile_end;
    }

    out
}

/// Update `out[k] += sign * Σ_i coeffs[i] * basis[i][k]` over L1-cache tiles.
fn axpy_many_in_place_tiled<T: BlockScalar, const SUBTRACT: bool>(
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
                acc = T::mul_add(acc, c0, v0);
                acc = T::mul_add(acc, c1, v1);
                acc = T::mul_add(acc, c2, v2);
                acc = T::mul_add(acc, c3, v3);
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
                *ok = T::mul_add(*ok, c, vk);
            }
            col += 1;
        }

        tile_start = tile_end;
    }
}

/// Update complex `out[k] += sign * Σ_i coeffs[i] * basis[i][k]` for real basis
/// slices and complex coefficients.
fn axpy_many_real_to_complex_tiled<R: RealToComplexScalar, const SUBTRACT: bool>(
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
                acc = R::scale_add_to_complex(acc, c0, v0);
                acc = R::scale_add_to_complex(acc, c1, v1);
                acc = R::scale_add_to_complex(acc, c2, v2);
                acc = R::scale_add_to_complex(acc, c3, v3);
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
                *ok = R::scale_add_to_complex(*ok, c, vk);
            }
            col += 1;
        }

        tile_start = tile_end;
    }
}

/// Widened `f64` accumulation for compact `Materialized` `f32` payloads so
/// wide `AnyScalar` coefficients match `Storage::axpby`'s precision contract.
fn axpy_many_f32_widened<const SUBTRACT: bool>(
    initial: Option<&[f32]>,
    basis: &[&[f32]],
    coefficients: &[AnyScalar],
    len: usize,
) -> Vec<f32> {
    let mut acc: Vec<f64> = match initial {
        Some(slice) => slice.iter().map(|&x| f64::from(x)).collect(),
        None => vec![0.0_f64; len],
    };
    for (&col_slice, scalar) in basis.iter().zip(coefficients.iter()) {
        let c = if SUBTRACT {
            -scalar.real()
        } else {
            scalar.real()
        };
        for (ok, &vk) in acc.iter_mut().zip(col_slice.iter()) {
            *ok += c * f64::from(vk);
        }
    }
    acc.into_iter().map(|x| x as f32).collect()
}

/// Widened `Complex64` accumulation for compact `Materialized` `f32` payloads
/// promoted to `Complex32` by complex coefficients.
fn axpy_many_f32_to_c32_widened<const SUBTRACT: bool>(
    initial: Option<&[f32]>,
    basis: &[&[f32]],
    coefficients: &[AnyScalar],
    len: usize,
) -> Vec<Complex32> {
    let mut acc: Vec<Complex64> = match initial {
        Some(slice) => slice
            .iter()
            .map(|&x| Complex64::new(f64::from(x), 0.0))
            .collect(),
        None => vec![Complex64::new(0.0, 0.0); len],
    };
    for (&col_slice, scalar) in basis.iter().zip(coefficients.iter()) {
        let c = Complex64::new(scalar.real(), scalar.imag());
        let c = if SUBTRACT { -c } else { c };
        for (ok, &vk) in acc.iter_mut().zip(col_slice.iter()) {
            let v = f64::from(vk);
            ok.re += c.re * v;
            ok.im += c.im * v;
        }
    }
    acc.into_iter()
        .map(|z| Complex32::new(z.re as f32, z.im as f32))
        .collect()
}

/// Widened `Complex64` accumulation for compact `Materialized` `Complex32`
/// payloads so wide `AnyScalar` coefficients match `Storage::axpby`.
fn axpy_many_c32_widened<const SUBTRACT: bool>(
    initial: Option<&[Complex32]>,
    basis: &[&[Complex32]],
    coefficients: &[AnyScalar],
    len: usize,
) -> Vec<Complex32> {
    let mut acc: Vec<Complex64> = match initial {
        Some(slice) => slice
            .iter()
            .map(|&z| Complex64::new(f64::from(z.re), f64::from(z.im)))
            .collect(),
        None => vec![Complex64::new(0.0, 0.0); len],
    };
    for (&col_slice, scalar) in basis.iter().zip(coefficients.iter()) {
        let c = Complex64::new(scalar.real(), scalar.imag());
        let c = if SUBTRACT { -c } else { c };
        for (ok, &vk) in acc.iter_mut().zip(col_slice.iter()) {
            let v = Complex64::new(f64::from(vk.re), f64::from(vk.im));
            *ok = Complex64::mul_add(*ok, c, v);
        }
    }
    acc.into_iter()
        .map(|z| Complex32::new(z.re as f32, z.im as f32))
        .collect()
}

fn cgs2_in_place_tiled<T: BlockScalar>(w: &mut [T], basis: &[&[T]]) -> (Vec<T>, Vec<T>) {
    let h1 = inner_products_tiled(basis, w);
    axpy_many_in_place_tiled::<T, true>(w, basis, &h1);
    let h2 = inner_products_tiled(basis, w);
    axpy_many_in_place_tiled::<T, true>(w, basis, &h2);
    (h1, h2)
}

fn inner_products_typed<T: BlockScalar>(
    ownership: &DenseOwnership,
    basis_guards: &[DenseSliceGuard<'_>],
    vec_guard: &DenseSliceGuard<'_>,
    expected_len: usize,
) -> Option<std::result::Result<Vec<AnyScalar>, IdxTensorError>> {
    let w_slice = extract_slice::<T>(vec_guard, expected_len)?;
    let mut basis_slices = Vec::with_capacity(basis_guards.len());
    for guard in basis_guards {
        basis_slices.push(extract_slice::<T>(guard, expected_len)?);
    }
    let dots = inner_products_tiled(&basis_slices, w_slice);
    let mut scalars = Vec::with_capacity(dots.len());
    for dot in dots {
        match publish_scalar(ownership, dot) {
            Ok(scalar) => scalars.push(scalar),
            Err(err) => return Some(Err(err)),
        }
    }
    Some(Ok(scalars))
}

fn linear_combination_same_dtype<T: BlockScalar>(
    ownership: &DenseOwnership,
    indices: &[DynIndex],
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
    Some(publish_dense_tensor(ownership, indices.to_vec(), out))
}

fn linear_combination_real_to_complex<R: RealToComplexScalar>(
    ownership: &DenseOwnership,
    indices: &[DynIndex],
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
    Some(publish_dense_tensor(ownership, indices.to_vec(), out))
}

fn subtract_linear_combination_same_dtype<T: BlockScalar>(
    ownership: &DenseOwnership,
    indices: &[DynIndex],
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
    Some(publish_dense_tensor(ownership, indices.to_vec(), out))
}

fn subtract_linear_combination_real_to_complex<R: RealToComplexScalar>(
    ownership: &DenseOwnership,
    indices: &[DynIndex],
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
    Some(publish_dense_tensor(ownership, indices.to_vec(), out))
}

fn orthogonalize_cgs2_typed<T: BlockScalar>(
    ownership: &DenseOwnership,
    indices: &[DynIndex],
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
    let (h1, h2) = cgs2_in_place_tiled(&mut out, &basis_slices);
    let residual = match publish_dense_tensor(ownership, indices.to_vec(), out) {
        Ok(tensor) => tensor,
        Err(err) => return Some(Err(err)),
    };
    let mut scalars = Vec::with_capacity(h1.len());
    for (p1, p2) in h1.into_iter().zip(h2) {
        match publish_scalar(ownership, T::add_val(p1, p2)) {
            Ok(scalar) => scalars.push(scalar),
            Err(err) => return Some(Err(err)),
        }
    }
    Some(Ok((residual, scalars)))
}

fn orthogonalize_cgs2_complex_typed<T: BlockScalar>(
    ownership: &DenseOwnership,
    indices: &[DynIndex],
    self_guard: &DenseSliceGuard<'_>,
    basis_guards: &[DenseSliceGuard<'_>],
    expected_len: usize,
) -> Option<std::result::Result<(IdxTensor, Vec<Complex64>), IdxTensorError>> {
    let self_slice = extract_slice::<T>(self_guard, expected_len)?;
    let mut basis_slices = Vec::with_capacity(basis_guards.len());
    for guard in basis_guards {
        basis_slices.push(extract_slice::<T>(guard, expected_len)?);
    }
    let mut out = self_slice.to_vec();
    let (h1, h2) = cgs2_in_place_tiled(&mut out, &basis_slices);
    let residual = match publish_dense_tensor(ownership, indices.to_vec(), out) {
        Ok(tensor) => tensor,
        Err(err) => return Some(Err(err)),
    };
    // Widen each pass's projection to `Complex64` before summing, matching the
    // Hermitian Krylov projected-column accumulation on `main`.
    let projections: Vec<Complex64> = h1
        .into_iter()
        .zip(h2)
        .map(|(p1, p2)| p1.to_complex64() + p2.to_complex64())
        .collect();
    Some(Ok((residual, projections)))
}

impl IdxTensor {
    /// Compute inner products `⟨basis[i], vector⟩` for each tensor in `basis`.
    ///
    /// Uses a tiled fast path over borrowed contiguous host slices when all
    /// operands are dense, untracked, have unique indices with matching
    /// per-axis dimensions and order, homogeneous dtype, and homogeneous
    /// storage ownership; otherwise falls back to [`IdxTensor::inner_product`]
    /// per basis vector.
    ///
    /// # Errors
    /// Returns [`IdxTensorError`] when any operand fails during contraction,
    /// scalar publication, or materialization.
    pub(crate) fn inner_products_batched(
        basis: &[&Self],
        vector: &Self,
    ) -> std::result::Result<Vec<AnyScalar>, IdxTensorError> {
        if basis.is_empty() {
            return Ok(Vec::new());
        }
        if let Some((vec_guard, basis_guards, ownership, dtype, expected_len)) =
            collect_matching_guards(vector, basis)
        {
            let fast = match dtype {
                DType::F32 => {
                    inner_products_typed::<f32>(&ownership, &basis_guards, &vec_guard, expected_len)
                }
                DType::F64 => {
                    inner_products_typed::<f64>(&ownership, &basis_guards, &vec_guard, expected_len)
                }
                DType::C32 => inner_products_typed::<Complex32>(
                    &ownership,
                    &basis_guards,
                    &vec_guard,
                    expected_len,
                ),
                DType::C64 => inner_products_typed::<Complex64>(
                    &ownership,
                    &basis_guards,
                    &vec_guard,
                    expected_len,
                ),
                _ => None,
            };
            if let Some(results) = fast {
                return results;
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
            if let Some((first_guard, rest_guards, ownership, dtype, expected_len)) =
                collect_matching_guards(first, rest)
            {
                let mut all_guards = Vec::with_capacity(vectors.len());
                all_guards.push(first_guard);
                all_guards.extend(rest_guards);
                let any_complex = coefficients.iter().any(AnyScalar::is_complex);
                let fast = match (&ownership, dtype, any_complex) {
                    (DenseOwnership::Materialized, DType::F32, false) => {
                        let slices: Option<Vec<&[f32]>> = all_guards
                            .iter()
                            .map(|g| extract_slice::<f32>(g, expected_len))
                            .collect();
                        slices.map(|s| {
                            let out = axpy_many_f32_widened::<false>(
                                None,
                                &s,
                                coefficients,
                                expected_len,
                            );
                            publish_dense_tensor(&ownership, first.indices.clone(), out)
                        })
                    }
                    (DenseOwnership::Materialized, DType::F32, true) => {
                        let slices: Option<Vec<&[f32]>> = all_guards
                            .iter()
                            .map(|g| extract_slice::<f32>(g, expected_len))
                            .collect();
                        slices.map(|s| {
                            let out = axpy_many_f32_to_c32_widened::<false>(
                                None,
                                &s,
                                coefficients,
                                expected_len,
                            );
                            publish_dense_tensor(&ownership, first.indices.clone(), out)
                        })
                    }
                    (DenseOwnership::Materialized, DType::C32, _) => {
                        let slices: Option<Vec<&[Complex32]>> = all_guards
                            .iter()
                            .map(|g| extract_slice::<Complex32>(g, expected_len))
                            .collect();
                        slices.map(|s| {
                            let out = axpy_many_c32_widened::<false>(
                                None,
                                &s,
                                coefficients,
                                expected_len,
                            );
                            publish_dense_tensor(&ownership, first.indices.clone(), out)
                        })
                    }
                    (DenseOwnership::Eager(_), DType::F32, false)
                        if all_scalars_in_f32_range(coefficients) =>
                    {
                        linear_combination_same_dtype::<f32>(
                            &ownership,
                            &first.indices,
                            &all_guards,
                            coefficients,
                            expected_len,
                        )
                    }
                    (DenseOwnership::Eager(_), DType::F32, true)
                        if all_scalars_in_f32_range(coefficients) =>
                    {
                        linear_combination_real_to_complex::<f32>(
                            &ownership,
                            &first.indices,
                            &all_guards,
                            coefficients,
                            expected_len,
                        )
                    }
                    (DenseOwnership::Eager(_), DType::C32, _)
                        if all_scalars_in_f32_range(coefficients) =>
                    {
                        linear_combination_same_dtype::<Complex32>(
                            &ownership,
                            &first.indices,
                            &all_guards,
                            coefficients,
                            expected_len,
                        )
                    }
                    (_, DType::F64, false) => linear_combination_same_dtype::<f64>(
                        &ownership,
                        &first.indices,
                        &all_guards,
                        coefficients,
                        expected_len,
                    ),
                    (_, DType::F64, true) => linear_combination_real_to_complex::<f64>(
                        &ownership,
                        &first.indices,
                        &all_guards,
                        coefficients,
                        expected_len,
                    ),
                    (_, DType::C64, _) => linear_combination_same_dtype::<Complex64>(
                        &ownership,
                        &first.indices,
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
            if let Some((self_guard, basis_guards, ownership, dtype, expected_len)) =
                collect_matching_guards(self, vectors)
            {
                let any_complex = coefficients.iter().any(AnyScalar::is_complex);
                let fast = match (&ownership, dtype, any_complex) {
                    (DenseOwnership::Materialized, DType::F32, false) => {
                        let self_s = extract_slice::<f32>(&self_guard, expected_len);
                        let basis_s: Option<Vec<&[f32]>> = basis_guards
                            .iter()
                            .map(|g| extract_slice::<f32>(g, expected_len))
                            .collect();
                        self_s.zip(basis_s).map(|(ss, bs)| {
                            let out = axpy_many_f32_widened::<true>(
                                Some(ss),
                                &bs,
                                coefficients,
                                expected_len,
                            );
                            publish_dense_tensor(&ownership, self.indices.clone(), out)
                        })
                    }
                    (DenseOwnership::Materialized, DType::F32, true) => {
                        let self_s = extract_slice::<f32>(&self_guard, expected_len);
                        let basis_s: Option<Vec<&[f32]>> = basis_guards
                            .iter()
                            .map(|g| extract_slice::<f32>(g, expected_len))
                            .collect();
                        self_s.zip(basis_s).map(|(ss, bs)| {
                            let out = axpy_many_f32_to_c32_widened::<true>(
                                Some(ss),
                                &bs,
                                coefficients,
                                expected_len,
                            );
                            publish_dense_tensor(&ownership, self.indices.clone(), out)
                        })
                    }
                    (DenseOwnership::Materialized, DType::C32, _) => {
                        let self_s = extract_slice::<Complex32>(&self_guard, expected_len);
                        let basis_s: Option<Vec<&[Complex32]>> = basis_guards
                            .iter()
                            .map(|g| extract_slice::<Complex32>(g, expected_len))
                            .collect();
                        self_s.zip(basis_s).map(|(ss, bs)| {
                            let out = axpy_many_c32_widened::<true>(
                                Some(ss),
                                &bs,
                                coefficients,
                                expected_len,
                            );
                            publish_dense_tensor(&ownership, self.indices.clone(), out)
                        })
                    }
                    (DenseOwnership::Eager(_), DType::F32, false)
                        if all_scalars_in_f32_range(coefficients) =>
                    {
                        subtract_linear_combination_same_dtype::<f32>(
                            &ownership,
                            &self.indices,
                            &self_guard,
                            &basis_guards,
                            coefficients,
                            expected_len,
                        )
                    }
                    (DenseOwnership::Eager(_), DType::F32, true)
                        if all_scalars_in_f32_range(coefficients) =>
                    {
                        subtract_linear_combination_real_to_complex::<f32>(
                            &ownership,
                            &self.indices,
                            &self_guard,
                            &basis_guards,
                            coefficients,
                            expected_len,
                        )
                    }
                    (DenseOwnership::Eager(_), DType::C32, _)
                        if all_scalars_in_f32_range(coefficients) =>
                    {
                        subtract_linear_combination_same_dtype::<Complex32>(
                            &ownership,
                            &self.indices,
                            &self_guard,
                            &basis_guards,
                            coefficients,
                            expected_len,
                        )
                    }
                    (_, DType::F64, false) => subtract_linear_combination_same_dtype::<f64>(
                        &ownership,
                        &self.indices,
                        &self_guard,
                        &basis_guards,
                        coefficients,
                        expected_len,
                    ),
                    (_, DType::F64, true) => subtract_linear_combination_real_to_complex::<f64>(
                        &ownership,
                        &self.indices,
                        &self_guard,
                        &basis_guards,
                        coefficients,
                        expected_len,
                    ),
                    (_, DType::C64, _) => subtract_linear_combination_same_dtype::<Complex64>(
                        &ownership,
                        &self.indices,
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
    /// Returns [`IdxTensorError`] when any operand fails during contraction,
    /// arithmetic, scalar publication, or materialization.
    pub(crate) fn orthogonalize_cgs2_batched(
        &self,
        basis: &[&Self],
    ) -> std::result::Result<(Self, Vec<AnyScalar>), IdxTensorError> {
        if basis.is_empty() {
            return Ok((self.clone(), Vec::new()));
        }

        if let Some((self_guard, basis_guards, ownership, dtype, expected_len)) =
            collect_matching_guards(self, basis)
        {
            let fast = match dtype {
                DType::F32 => orthogonalize_cgs2_typed::<f32>(
                    &ownership,
                    &self.indices,
                    &self_guard,
                    &basis_guards,
                    expected_len,
                ),
                DType::F64 => orthogonalize_cgs2_typed::<f64>(
                    &ownership,
                    &self.indices,
                    &self_guard,
                    &basis_guards,
                    expected_len,
                ),
                DType::C32 => orthogonalize_cgs2_typed::<Complex32>(
                    &ownership,
                    &self.indices,
                    &self_guard,
                    &basis_guards,
                    expected_len,
                ),
                DType::C64 => orthogonalize_cgs2_typed::<Complex64>(
                    &ownership,
                    &self.indices,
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

        let mut projections = Self::inner_products_batched(basis, self)?;
        let w1 = self.subtract_linear_combination_batched(basis, &projections)?;
        let corrections = Self::inner_products_batched(basis, &w1)?;
        let w2 = w1.subtract_linear_combination_batched(basis, &corrections)?;
        for (h_i, correction) in projections.iter_mut().zip(corrections) {
            *h_i = h_i.clone() + correction;
        }
        Ok((w2, projections))
    }

    /// Attempt in-place two-pass CGS2 orthogonalization for Hermitian Krylov
    /// solvers, returning `Ok(None)` when operands do not qualify for the dense
    /// host-contiguous fast path so the solver falls back to two-pass MGS2.
    ///
    /// Projections from the two passes are widened to `Complex64` before
    /// accumulation, matching the Hermitian solver's projected-column precision.
    ///
    /// # Errors
    /// Returns [`IdxTensorError`] if dense result publication fails.
    pub(crate) fn try_orthogonalize_cgs2_complex_batched(
        &self,
        basis: &[&Self],
    ) -> std::result::Result<Option<(Self, Vec<Complex64>)>, IdxTensorError> {
        if basis.is_empty() {
            return Ok(None);
        }

        if let Some((self_guard, basis_guards, ownership, dtype, expected_len)) =
            collect_matching_guards(self, basis)
        {
            let fast = match dtype {
                DType::F32 => orthogonalize_cgs2_complex_typed::<f32>(
                    &ownership,
                    &self.indices,
                    &self_guard,
                    &basis_guards,
                    expected_len,
                ),
                DType::F64 => orthogonalize_cgs2_complex_typed::<f64>(
                    &ownership,
                    &self.indices,
                    &self_guard,
                    &basis_guards,
                    expected_len,
                ),
                DType::C32 => orthogonalize_cgs2_complex_typed::<Complex32>(
                    &ownership,
                    &self.indices,
                    &self_guard,
                    &basis_guards,
                    expected_len,
                ),
                DType::C64 => orthogonalize_cgs2_complex_typed::<Complex64>(
                    &ownership,
                    &self.indices,
                    &self_guard,
                    &basis_guards,
                    expected_len,
                ),
                _ => None,
            };
            if let Some(result) = fast {
                return result.map(Some);
            }
        }

        Ok(None)
    }
}
