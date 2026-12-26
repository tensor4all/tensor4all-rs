//! Batched dense vector-space operations for [`IdxTensor`].
//!
//! These methods back [`TensorVectorSpace::inner_products`],
//! [`TensorVectorSpace::linear_combination`],
//! [`TensorVectorSpace::subtract_linear_combination`],
//! [`TensorVectorSpace::orthogonalize_cgs2`], and
//! [`TensorVectorSpace::try_orthogonalize_cgs2_complex`] with portable L1-tiled
//! passes over borrowed host-contiguous payloads, reusing the dense admission,
//! runtime-ownership, coefficient, and publication guards from `vector_ops`.
//!
//! `try_orthogonalize_cgs2_complex` promises no exact agreement with the
//! per-vector operations. For vectors of at least `LIBRARY_KERNEL_MIN_LEN`
//! elements it uses the library kernels of [`HostVectorScalar`] in the same
//! tiles: the dot product, and the update for complex scalars. It also accepts a
//! transposed dense host payload of the vector itself, as contractions return it,
//! because it works on a copy anyway. The basis must be contiguous.
//!
//! Any other operand outside that fast path (tracked AD tensors/scalars, structured
//! or diagonal storage, non-contiguous or device-resident payloads, permuted
//! indices, duplicate indices, mismatched per-axis dimensions, mixed dtypes,
//! mixed storage ownership or distinct eager runtimes, nonfinite inner
//! products, or deferred errors) delegates to the generic per-vector path so
//! validation, AD metadata, precision, ownership, and error semantics stay
//! identical.

use super::vector_ops::gather_strided;
use super::{lassq_norm, IdxTensor, IdxTensorError};
use crate::any_scalar::AnyScalar;
use crate::IndexLike;
use num_complex::{Complex32, Complex64};
use num_traits::Zero;
use std::sync::Arc;
use tenferro::DType;
use tenferro_tensor::{TensorView, TypedTensorView};
use tensor4all_tensorbackend::{
    HostVectorScalar, ScalarTensorElement, Storage, StorageKind, StorageScalar,
    VectorLengthMismatch,
};

/// Tile length (in elements) chosen so a single `Complex64` tile (16 KiB)
/// remains resident in L1 data cache while sweeping across basis vectors.
const BLOCK_TILE_LEN: usize = 1024;

/// Length from which one library call per vector is faster than the loops here.
const LIBRARY_KERNEL_MIN_LEN: usize = 128;

trait BlockScalar: Copy + HostVectorScalar + ScalarTensorElement + StorageScalar {
    /// Whether four updates in one pass over the output beat four library updates.
    /// They do for real scalars, where loading and storing the output dominates.
    const FUSED_UPDATE: bool;

    /// Square root of this scalar type's machine epsilon, used for the CGS2
    /// severe-cancellation reliability threshold.
    fn sqrt_epsilon() -> f64;
    fn add_val(self, rhs: Self) -> Self;
    fn neg_val(self) -> Self;
    /// Compute `acc + conj(lhs) * rhs` with exact product grouping.
    fn mul_add_conj(acc: Self, lhs: Self, rhs: Self) -> Self;
    /// Compute `acc + coeff * val` with exact product grouping.
    fn mul_add(acc: Self, coeff: Self, val: Self) -> Self;
    /// The typed view behind `view`, or `None` for another dtype.
    fn typed_view<'a, 'v>(view: &'a TensorView<'v>) -> Option<&'a TypedTensorView<'v, Self>>;

    #[inline(always)]
    fn is_finite_scalar(self) -> bool {
        let (re, im) = self.widened_parts();
        re.is_finite() && im.is_finite()
    }

    #[inline(always)]
    fn to_complex64(self) -> Complex64 {
        let (re, im) = self.widened_parts();
        Complex64::new(re, im)
    }
}

impl BlockScalar for f32 {
    const FUSED_UPDATE: bool = true;

    #[inline(always)]
    fn sqrt_epsilon() -> f64 {
        f64::from(f32::EPSILON).sqrt()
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

    fn typed_view<'a, 'v>(view: &'a TensorView<'v>) -> Option<&'a TypedTensorView<'v, Self>> {
        match view {
            TensorView::F32(view) => Some(view),
            _ => None,
        }
    }
}

impl BlockScalar for f64 {
    const FUSED_UPDATE: bool = true;

    #[inline(always)]
    fn sqrt_epsilon() -> f64 {
        f64::EPSILON.sqrt()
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

    fn typed_view<'a, 'v>(view: &'a TensorView<'v>) -> Option<&'a TypedTensorView<'v, Self>> {
        match view {
            TensorView::F64(view) => Some(view),
            _ => None,
        }
    }
}

impl BlockScalar for Complex32 {
    const FUSED_UPDATE: bool = false;

    #[inline(always)]
    fn sqrt_epsilon() -> f64 {
        f64::from(f32::EPSILON).sqrt()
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

    fn typed_view<'a, 'v>(view: &'a TensorView<'v>) -> Option<&'a TypedTensorView<'v, Self>> {
        match view {
            TensorView::C32(view) => Some(view),
            _ => None,
        }
    }
}

impl BlockScalar for Complex64 {
    const FUSED_UPDATE: bool = false;

    #[inline(always)]
    fn sqrt_epsilon() -> f64 {
        f64::EPSILON.sqrt()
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

    fn typed_view<'a, 'v>(view: &'a TensorView<'v>) -> Option<&'a TypedTensorView<'v, Self>> {
        match view {
            TensorView::C64(view) => Some(view),
            _ => None,
        }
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

/// Borrow matching dense host slices for `reference` and `others` using the
/// pairwise index, payload-shape, uniqueness, and runtime-ownership checks
/// from `vector_ops`.
///
/// When `require_eager_storage` is true, runtime-free `Materialized` operands
/// are excluded so compact storage retains `Storage::axpby`'s widened
/// arithmetic and ownership rules (matching `try_dense_axpby`).
fn collect_dense_slices<'a, T: BlockScalar>(
    reference: &'a IdxTensor,
    others: &[&'a IdxTensor],
    require_eager_storage: bool,
) -> Option<(&'a [T], Vec<&'a [T]>)> {
    if require_eager_storage && reference.storage.eager().is_none() {
        return None;
    }
    let ref_slice = reference.dense_vector_slice::<T>()?;
    let other_slices = collect_matching_slices(reference, others, require_eager_storage)?;
    if other_slices
        .iter()
        .any(|slice| slice.len() != ref_slice.len())
    {
        return None;
    }
    Some((ref_slice, other_slices))
}

/// The slices of `others` in [`collect_dense_slices`], without reading
/// `reference`'s payload.
fn collect_matching_slices<'a, T: BlockScalar>(
    reference: &IdxTensor,
    others: &[&'a IdxTensor],
    require_eager_storage: bool,
) -> Option<Vec<&'a [T]>> {
    let mut slices = Vec::with_capacity(others.len());
    for &tensor in others {
        if (require_eager_storage && tensor.storage.eager().is_none())
            || !reference.compatible_vector_pair(tensor)
        {
            return None;
        }
        slices.push(tensor.dense_vector_slice::<T>()?);
    }
    Some(slices)
}

/// A column-major copy of `tensor`'s untracked, dense, eager host payload.
///
/// A contraction result in the caller's index order is usually a lazy
/// transpose, which has no contiguous slice. It is gathered here without
/// entering an engine. Structured, tracked, device-resident, and other strided
/// payloads give `None`.
fn copy_dense_eager_values<T: BlockScalar>(tensor: &IdxTensor) -> Option<Vec<T>> {
    let eager = tensor.storage.eager()?;
    if let Some(slice) = tensor.dense_vector_slice::<T>() {
        return Some(slice.to_vec());
    }
    if tensor.tracks_grad()
        || tensor.storage.storage_kind() != StorageKind::Dense
        || !tensor.has_unique_indices()
    {
        return None;
    }
    let value = eager.value().ok()?;
    let view = T::typed_view(value.as_tensor_view())?;
    let dims = view.shape();
    if !dims
        .iter()
        .copied()
        .eq(tensor.indices.iter().map(IndexLike::dim))
    {
        return None;
    }
    let strides = view
        .strides()
        .iter()
        .map(|&stride| usize::try_from(stride).ok())
        .collect::<Option<Vec<_>>>()?;
    // With the axes in memory order, a transposed payload is contiguous again.
    // An axis of dimension one shares its stride with the next axis.
    let mut memory_order: Vec<usize> = (0..dims.len()).collect();
    memory_order.sort_by_key(|&axis| (strides[axis], dims[axis]));
    let stored = view.transpose_view(&memory_order).ok()?;
    Some(gather_strided(stored.as_slice().ok()?, dims, &strides))
}

fn collect_coefficients<T: BlockScalar>(coefficients: &[AnyScalar]) -> Option<Vec<T>> {
    let mut out = Vec::with_capacity(coefficients.len());
    for scalar in coefficients {
        out.push(IdxTensor::vector_coefficient::<T>(scalar)?);
    }
    Some(out)
}

fn slice_all_finite<T: BlockScalar>(values: &[T]) -> bool {
    values.iter().all(|&value| value.is_finite_scalar())
}

fn slice_norm<T: BlockScalar>(values: &[T]) -> Option<f64> {
    let norm = lassq_norm::<false>(values.iter().map(|&value| value.to_complex64()))?;
    norm.is_finite().then_some(norm)
}

/// Norm from a direct sum of squares in the precision of `T`, or [`slice_norm`]
/// when the squares could overflow or underflow.
fn plain_norm<T: BlockScalar>(values: &[T]) -> Option<f64> {
    let squared = dot_conj_single(values, values).to_complex64().re;
    if squared.is_finite() && squared >= 1.0e-20 {
        Some(squared.sqrt())
    } else {
        slice_norm(values)
    }
}

fn publish_scalar<T: BlockScalar>(
    template: &IdxTensor,
    value: T,
) -> std::result::Result<AnyScalar, IdxTensorError> {
    template
        .publish_vector(Vec::new(), vec![value])
        .map(|tensor| AnyScalar::from_published(value, tensor))
}

/// Add two CGS2 projection passes while preserving the operands' owning
/// runtime and scalar dtype for untracked values and keeping tracked scalars
/// on their AD path.
fn add_projection_scalar(
    template: &IdxTensor,
    lhs: &AnyScalar,
    rhs: AnyScalar,
) -> std::result::Result<AnyScalar, IdxTensorError> {
    if lhs.tracks_grad() || rhs.tracks_grad() {
        return Ok(lhs.clone() + rhs);
    }
    let (Ok(lhs_tensor), Ok(rhs_tensor)) = (lhs.as_tensor(), rhs.as_tensor()) else {
        return Ok(lhs.clone() + rhs);
    };
    let owner = if lhs_tensor.storage.eager().is_some() {
        lhs_tensor
    } else if template.storage.eager().is_some() {
        template
    } else {
        return Ok(lhs.clone() + rhs);
    };
    let same_runtime = match (owner.eager_value(), rhs_tensor.eager_value()) {
        (Some(a), Some(b)) => Arc::ptr_eq(a.runtime(), b.runtime()),
        _ => true,
    };
    if !same_runtime {
        return Ok(lhs.clone() + rhs);
    }
    let lhs_dtype = lhs_tensor.storage.dtype();
    let rhs_dtype = rhs_tensor.storage.dtype();
    let any_complex = lhs.is_complex() || rhs.is_complex();
    let all_single = matches!(lhs_dtype, Some(DType::F32 | DType::C32))
        && matches!(rhs_dtype, Some(DType::F32 | DType::C32));
    let re = lhs.real() + rhs.real();
    let im = lhs.imag() + rhs.imag();
    match (any_complex, all_single) {
        (false, true) => {
            let narrow = (lhs.real() as f32) + (rhs.real() as f32);
            if re.is_finite() && !narrow.is_finite() {
                publish_scalar(owner, re)
            } else {
                publish_scalar(owner, narrow)
            }
        }
        (false, false) => publish_scalar(owner, re),
        (true, true) => {
            let narrow_re = (lhs.real() as f32) + (rhs.real() as f32);
            let narrow_im = (lhs.imag() as f32) + (rhs.imag() as f32);
            if (re.is_finite() && !narrow_re.is_finite())
                || (im.is_finite() && !narrow_im.is_finite())
            {
                publish_scalar(owner, Complex64::new(re, im))
            } else {
                publish_scalar(owner, Complex32::new(narrow_re, narrow_im))
            }
        }
        (true, false) => publish_scalar(owner, Complex64::new(re, im)),
    }
}

#[inline(always)]
fn dot_conj_single<T: BlockScalar>(a: &[T], b: &[T]) -> T {
    let mut acc = [T::zero(); 4];
    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();
    // contraction-kernel-ok: operates on separate borrowed basis-vector slices without packing into a dense matrix copy.
    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        for lane in 0..4 {
            acc[lane] = T::mul_add_conj(acc[lane], ac[lane], bc[lane]);
        }
    }
    let mut rem = T::zero();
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
    let mut out = vec![T::zero(); m];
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
            let mut a0 = [T::zero(); 4];
            let mut a1 = [T::zero(); 4];
            let mut a2 = [T::zero(); 4];
            let mut a3 = [T::zero(); 4];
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
            let mut r0 = T::zero();
            let mut r1 = T::zero();
            let mut r2 = T::zero();
            let mut r3 = T::zero();
            for ((((&wk, &v0), &v1), &v2), &v3) in
                w_rem.iter().zip(s0_rem).zip(s1_rem).zip(s2_rem).zip(s3_rem)
            {
                r0 = T::mul_add_conj(r0, v0, wk);
                r1 = T::mul_add_conj(r1, v1, wk);
                r2 = T::mul_add_conj(r2, v2, wk);
                r3 = T::mul_add_conj(r3, v3, wk);
            }
            out[col] = T::add_val(
                out[col],
                T::add_val(
                    T::add_val(T::add_val(a0[0], a0[1]), T::add_val(a0[2], a0[3])),
                    r0,
                ),
            );
            out[col + 1] = T::add_val(
                out[col + 1],
                T::add_val(
                    T::add_val(T::add_val(a1[0], a1[1]), T::add_val(a1[2], a1[3])),
                    r1,
                ),
            );
            out[col + 2] = T::add_val(
                out[col + 2],
                T::add_val(
                    T::add_val(T::add_val(a2[0], a2[1]), T::add_val(a2[2], a2[3])),
                    r2,
                ),
            );
            out[col + 3] = T::add_val(
                out[col + 3],
                T::add_val(
                    T::add_val(T::add_val(a3[0], a3[1]), T::add_val(a3[2], a3[3])),
                    r3,
                ),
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

fn cgs2_in_place_tiled<T: BlockScalar>(w: &mut [T], basis: &[&[T]]) -> (Vec<T>, Vec<T>) {
    let h1 = inner_products_tiled(basis, w);
    axpy_many_in_place_tiled::<T, true>(w, basis, &h1);
    let h2 = inner_products_tiled(basis, w);
    axpy_many_in_place_tiled::<T, true>(w, basis, &h2);
    (h1, h2)
}

fn inner_products_typed<T: BlockScalar>(
    basis: &[&IdxTensor],
    vector: &IdxTensor,
) -> Option<std::result::Result<Vec<AnyScalar>, IdxTensorError>> {
    let (w_slice, basis_slices) = collect_dense_slices::<T>(vector, basis, false)?;
    let dots = inner_products_tiled(&basis_slices, w_slice);
    // Leave overflow and nonfinite arithmetic to the original contraction
    // kernel, matching `try_dense_inner_product`.
    if !dots.iter().all(|&dot| dot.is_finite_scalar()) {
        return None;
    }
    let mut scalars = Vec::with_capacity(dots.len());
    for dot in dots {
        match publish_scalar(vector, dot) {
            Ok(scalar) => scalars.push(scalar),
            Err(err) => return Some(Err(err)),
        }
    }
    Some(Ok(scalars))
}

fn linear_combination_same_dtype<T: BlockScalar>(
    first: &IdxTensor,
    rest: &[&IdxTensor],
    coefficients: &[AnyScalar],
) -> Option<std::result::Result<IdxTensor, IdxTensorError>> {
    let (first_slice, rest_slices) = collect_dense_slices::<T>(first, rest, true)?;
    let coeffs = collect_coefficients::<T>(coefficients)?;
    if !slice_all_finite(&coeffs) {
        return None;
    }
    let mut slices = Vec::with_capacity(1 + rest_slices.len());
    slices.push(first_slice);
    slices.extend(rest_slices);
    let mut out = vec![T::zero(); first_slice.len()];
    axpy_many_in_place_tiled::<T, false>(&mut out, &slices, &coeffs);
    if !slice_all_finite(&out) {
        return None;
    }
    Some(first.publish_vector(first.indices.clone(), out))
}

fn linear_combination_real_to_complex<R: RealToComplexScalar>(
    first: &IdxTensor,
    rest: &[&IdxTensor],
    coefficients: &[AnyScalar],
) -> Option<std::result::Result<IdxTensor, IdxTensorError>> {
    let (first_slice, rest_slices) = collect_dense_slices::<R>(first, rest, true)?;
    let coeffs = collect_coefficients::<R::PromotedComplex>(coefficients)?;
    // Leave nonfinite inputs, overflowing narrowed coefficients, or nonfinite
    // promotion results to the per-vector route so real-to-complex semantics
    // match `scale`/`axpby` exactly.
    if !slice_all_finite(&coeffs)
        || !slice_all_finite(first_slice)
        || !rest_slices.iter().all(|slice| slice_all_finite(slice))
    {
        return None;
    }
    let mut slices = Vec::with_capacity(1 + rest_slices.len());
    slices.push(first_slice);
    slices.extend(rest_slices);
    let mut out = vec![R::PromotedComplex::zero(); first_slice.len()];
    axpy_many_real_to_complex_tiled::<R, false>(&mut out, &slices, &coeffs);
    if !slice_all_finite(&out) {
        return None;
    }
    Some(first.publish_vector(first.indices.clone(), out))
}

fn subtract_linear_combination_same_dtype<T: BlockScalar>(
    base: &IdxTensor,
    vectors: &[&IdxTensor],
    coefficients: &[AnyScalar],
) -> Option<std::result::Result<IdxTensor, IdxTensorError>> {
    let (self_slice, basis_slices) = collect_dense_slices::<T>(base, vectors, true)?;
    let coeffs = collect_coefficients::<T>(coefficients)?;
    if !slice_all_finite(&coeffs) {
        return None;
    }
    let mut out = self_slice.to_vec();
    axpy_many_in_place_tiled::<T, true>(&mut out, &basis_slices, &coeffs);
    if !slice_all_finite(&out) {
        return None;
    }
    Some(base.publish_vector(base.indices.clone(), out))
}

fn subtract_linear_combination_real_to_complex<R: RealToComplexScalar>(
    base: &IdxTensor,
    vectors: &[&IdxTensor],
    coefficients: &[AnyScalar],
) -> Option<std::result::Result<IdxTensor, IdxTensorError>> {
    let (self_slice, basis_slices) = collect_dense_slices::<R>(base, vectors, true)?;
    let coeffs = collect_coefficients::<R::PromotedComplex>(coefficients)?;
    if !slice_all_finite(&coeffs)
        || !slice_all_finite(self_slice)
        || !basis_slices.iter().all(|slice| slice_all_finite(slice))
    {
        return None;
    }
    let mut out: Vec<R::PromotedComplex> = self_slice
        .iter()
        .copied()
        .map(R::to_promoted_complex)
        .collect();
    axpy_many_real_to_complex_tiled::<R, true>(&mut out, &basis_slices, &coeffs);
    if !slice_all_finite(&out) {
        return None;
    }
    Some(base.publish_vector(base.indices.clone(), out))
}

fn orthogonalize_cgs2_typed<T: BlockScalar>(
    base: &IdxTensor,
    basis: &[&IdxTensor],
) -> Option<std::result::Result<(IdxTensor, Vec<AnyScalar>), IdxTensorError>> {
    let (self_slice, basis_slices) = collect_dense_slices::<T>(base, basis, true)?;
    let mut out = self_slice.to_vec();
    let (h1, h2) = cgs2_in_place_tiled(&mut out, &basis_slices);
    let sums: Vec<T> = h1
        .into_iter()
        .zip(h2)
        .map(|(p1, p2)| {
            if p1.is_finite_scalar() && p2.is_finite_scalar() {
                let sum = T::add_val(p1, p2);
                sum.is_finite_scalar().then_some(sum)
            } else {
                None
            }
        })
        .collect::<Option<Vec<T>>>()?;
    let residual = match base.publish_vector(base.indices.clone(), out) {
        Ok(tensor) => tensor,
        Err(err) => return Some(Err(err)),
    };
    let mut scalars = Vec::with_capacity(sums.len());
    for sum in sums {
        match publish_scalar(base, sum) {
            Ok(scalar) => scalars.push(scalar),
            Err(err) => return Some(Err(err)),
        }
    }
    Some(Ok((residual, scalars)))
}

/// [`inner_products_tiled`] with the kernels of the dense library. Rounding may
/// differ between processors, so only code that tolerates this may call it.
fn library_inner_products<T: BlockScalar>(
    basis: &[&[T]],
    vector: &[T],
) -> Result<Vec<T>, VectorLengthMismatch> {
    if vector.len() < LIBRARY_KERNEL_MIN_LEN {
        return Ok(inner_products_tiled(basis, vector));
    }
    let mut out = vec![T::zero(); basis.len()];
    for (tile, vector) in vector.chunks(BLOCK_TILE_LEN).enumerate() {
        let start = tile * BLOCK_TILE_LEN;
        for (sum, column) in out.iter_mut().zip(basis) {
            let dot = T::dot_conj(&column[start..start + vector.len()], vector)?;
            *sum = T::add_val(*sum, dot);
        }
    }
    Ok(out)
}

/// `out -= sum_i coeffs[i] * basis[i]`, with the kernels of the dense library
/// where they are faster. See [`library_inner_products`] for the rounding.
fn library_subtract<T: BlockScalar>(
    out: &mut [T],
    basis: &[&[T]],
    coeffs: &[T],
) -> Result<(), VectorLengthMismatch> {
    if T::FUSED_UPDATE || out.len() < LIBRARY_KERNEL_MIN_LEN {
        axpy_many_in_place_tiled::<T, true>(out, basis, coeffs);
        return Ok(());
    }
    for (tile, out) in out.chunks_mut(BLOCK_TILE_LEN).enumerate() {
        let start = tile * BLOCK_TILE_LEN;
        for (column, &coeff) in basis.iter().zip(coeffs) {
            T::add_scaled(out, coeff.neg_val(), &column[start..start + out.len()])?;
        }
    }
    Ok(())
}

/// Two in-place CGS passes for the next vector of a Hermitian Krylov space, the
/// first one over the last two basis vectors only. Returns `None` near a
/// breakdown, where modified Gram-Schmidt is needed.
fn hermitian_cgs2_in_place<T: BlockScalar>(
    out: &mut [T],
    basis: &[&[T]],
) -> Result<Option<Vec<Complex64>>, VectorLengthMismatch> {
    let mut projections = vec![Complex64::zero(); basis.len()];
    // Project out `basis[start..]`, widening to `Complex64` before summing the
    // passes, and return the norm of the projections of this pass.
    let mut project = |out: &mut [T], start: usize| -> Result<Option<f64>, VectorLengthMismatch> {
        let correction = library_inner_products(&basis[start..], out)?;
        library_subtract(out, &basis[start..], &correction)?;
        for (sum, &value) in projections[start..].iter_mut().zip(&correction) {
            *sum += value.to_complex64();
        }
        Ok(slice_norm(&correction))
    };
    // `A v_k` has only rounding-level components along all but the last two
    // vectors of a Hermitian Krylov basis. A first pass over these two thus
    // does the work of a full one. If the operand has other components after
    // all, the correction of the full pass is not small and one more follows.
    let Some(first_norm) = project(out, basis.len().saturating_sub(2))? else {
        return Ok(None);
    };
    let sqrt_eps = T::sqrt_epsilon();
    for _ in 0..2 {
        let (Some(correction_norm), Some(residual_norm)) = (project(out, 0)?, plain_norm(out))
        else {
            return Ok(None);
        };
        // Numerical reliability guard: decline when cancellation reduces the
        // residual norm below `sqrt(eps)` of the projection scale, or when the
        // last pass had to remove a correction larger than `sqrt(eps)` times
        // the final residual norm.
        if residual_norm <= sqrt_eps * first_norm.max(correction_norm) {
            return Ok(None);
        }
        if correction_norm <= sqrt_eps * residual_norm {
            return Ok(Some(projections));
        }
    }
    Ok(None)
}

/// Two in-place passes of modified Gram-Schmidt, the arithmetic of the generic
/// fallback of the Hermitian Krylov solvers without its temporaries.
fn mgs2_in_place<T: BlockScalar>(out: &mut [T], basis: &[&[T]]) -> Vec<Complex64> {
    let mut projections = vec![Complex64::zero(); basis.len()];
    for _ in 0..2 {
        for (sum, vector) in projections.iter_mut().zip(basis) {
            let projection = dot_conj_single(vector, out);
            axpy_many_in_place_tiled::<T, true>(out, &[*vector], &[projection]);
            *sum += projection.to_complex64();
        }
    }
    projections
}

/// Orthogonalize a copy of a vector against `basis`, with MGS2 near a breakdown.
/// `copy` returns the vector's values. `None` means that the lengths differ or a
/// result is not finite.
#[allow(clippy::type_complexity)]
fn orthogonalize_copy<T: BlockScalar>(
    copy: impl Fn() -> Option<Vec<T>>,
    basis: &[&[T]],
) -> Option<std::result::Result<(Vec<T>, Vec<Complex64>), IdxTensorError>> {
    let mut out = copy()?;
    if basis.iter().any(|slice| slice.len() != out.len()) {
        return None;
    }
    let projections = match hermitian_cgs2_in_place(&mut out, basis) {
        Ok(Some(projections)) => projections,
        Ok(None) => {
            out = copy()?;
            mgs2_in_place(&mut out, basis)
        }
        Err(error) => {
            return Some(Err(IdxTensorError::ShapeMismatch {
                operation: "try_orthogonalize_cgs2_complex",
                expected: format!("{} elements", error.left),
                actual: format!("{} elements", error.right),
            }))
        }
    };
    let finite = |sum: &Complex64| sum.re.is_finite() && sum.im.is_finite();
    (projections.iter().all(finite) && slice_all_finite(&out)).then_some(Ok((out, projections)))
}

fn orthogonalize_cgs2_complex_typed<T: BlockScalar>(
    base: &IdxTensor,
    basis: &[&IdxTensor],
) -> Option<std::result::Result<(IdxTensor, Vec<Complex64>), IdxTensorError>> {
    let basis_slices = collect_matching_slices::<T>(base, basis, true)?;
    let orthogonalized = orthogonalize_copy(|| copy_dense_eager_values::<T>(base), &basis_slices)?;
    Some(orthogonalized.and_then(|(out, projections)| {
        let residual = base.publish_vector(base.indices.clone(), out)?;
        Ok((residual, projections))
    }))
}

/// The same for operands in runtime-free host storage. The result is host
/// storage too, so no runtime is entered.
fn orthogonalize_host_typed<T: BlockScalar>(
    base: &IdxTensor,
    basis: &[&IdxTensor],
) -> Option<std::result::Result<(IdxTensor, Vec<Complex64>), IdxTensorError>> {
    let is_host = |tensor: &IdxTensor| tensor.existing_compact_storage().is_some();
    if !is_host(base) || !basis.iter().all(|tensor| is_host(tensor)) {
        return None;
    }
    let basis_slices = collect_matching_slices::<T>(base, basis, false)?;
    let values = base.dense_vector_slice::<T>()?;
    let orthogonalized = orthogonalize_copy(|| Some(values.to_vec()), &basis_slices)?;
    Some(orthogonalized.and_then(|(out, projections)| {
        let storage =
            Storage::from_dense_col_major(out, &base.dims()).map_err(IdxTensorError::from)?;
        let residual = IdxTensor::from_storage(base.indices.clone(), Arc::new(storage))?;
        Ok((residual, projections))
    }))
}

impl IdxTensor {
    /// Compute inner products `⟨basis[i], vector⟩` for each tensor in `basis`.
    ///
    /// Uses a tiled fast path over borrowed contiguous host slices when all
    /// operands satisfy the `vector_ops` dense admission and ownership checks
    /// and produce finite inner products; otherwise falls back to
    /// [`IdxTensor::inner_product`] per basis vector.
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
        if !vector.indices.is_empty() {
            let fast = match vector.storage.dtype() {
                Some(DType::F32) => inner_products_typed::<f32>(basis, vector),
                Some(DType::F64) => inner_products_typed::<f64>(basis, vector),
                Some(DType::C32) => inner_products_typed::<Complex32>(basis, vector),
                Some(DType::C64) => inner_products_typed::<Complex64>(basis, vector),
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
        if let Some(dtype) = first.storage.dtype() {
            let any_complex = coefficients.iter().any(AnyScalar::is_complex);
            let fast = match (dtype, any_complex) {
                (DType::F32, false) => {
                    linear_combination_same_dtype::<f32>(first, rest, coefficients)
                }
                (DType::F32, true) => {
                    linear_combination_real_to_complex::<f32>(first, rest, coefficients)
                }
                (DType::F64, false) => {
                    linear_combination_same_dtype::<f64>(first, rest, coefficients)
                }
                (DType::F64, true) => {
                    linear_combination_real_to_complex::<f64>(first, rest, coefficients)
                }
                (DType::C32, _) => {
                    linear_combination_same_dtype::<Complex32>(first, rest, coefficients)
                }
                (DType::C64, _) => {
                    linear_combination_same_dtype::<Complex64>(first, rest, coefficients)
                }
                _ => None,
            };
            if let Some(result) = fast {
                return result;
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

        if let Some(dtype) = self.storage.dtype() {
            let any_complex = coefficients.iter().any(AnyScalar::is_complex);
            let fast = match (dtype, any_complex) {
                (DType::F32, false) => {
                    subtract_linear_combination_same_dtype::<f32>(self, vectors, coefficients)
                }
                (DType::F32, true) => {
                    subtract_linear_combination_real_to_complex::<f32>(self, vectors, coefficients)
                }
                (DType::F64, false) => {
                    subtract_linear_combination_same_dtype::<f64>(self, vectors, coefficients)
                }
                (DType::F64, true) => {
                    subtract_linear_combination_real_to_complex::<f64>(self, vectors, coefficients)
                }
                (DType::C32, _) => {
                    subtract_linear_combination_same_dtype::<Complex32>(self, vectors, coefficients)
                }
                (DType::C64, _) => {
                    subtract_linear_combination_same_dtype::<Complex64>(self, vectors, coefficients)
                }
                _ => None,
            };
            if let Some(result) = fast {
                return result;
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

        if !self.indices.is_empty() {
            let fast = match self.storage.dtype() {
                Some(DType::F32) => orthogonalize_cgs2_typed::<f32>(self, basis),
                Some(DType::F64) => orthogonalize_cgs2_typed::<f64>(self, basis),
                Some(DType::C32) => orthogonalize_cgs2_typed::<Complex32>(self, basis),
                Some(DType::C64) => orthogonalize_cgs2_typed::<Complex64>(self, basis),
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
            *h_i = add_projection_scalar(self, h_i, correction)?;
        }
        Ok((w2, projections))
    }

    /// Attempt in-place CGS2 orthogonalization for Hermitian Krylov solvers,
    /// with a first pass over the last two basis vectors only, and in-place
    /// MGS2 near a breakdown, where CGS2 is less accurate. Returns
    /// `Ok(None)` when operands do not qualify for the dense host-contiguous
    /// fast path so the solver falls back to two-pass MGS2.
    ///
    /// Projections from all passes are widened to `Complex64` before
    /// accumulation, matching the Hermitian solver's projected-column precision.
    ///
    /// # Errors
    /// Returns [`IdxTensorError`] if dense result publication fails.
    pub(crate) fn try_orthogonalize_cgs2_complex_batched(
        &self,
        basis: &[&Self],
    ) -> std::result::Result<Option<(Self, Vec<Complex64>)>, IdxTensorError> {
        if basis.is_empty() || self.indices.is_empty() {
            return Ok(None);
        }

        if let Some(dtype) = self.storage.dtype() {
            let fast = match dtype {
                DType::F32 => orthogonalize_cgs2_complex_typed::<f32>(self, basis),
                DType::F64 => orthogonalize_cgs2_complex_typed::<f64>(self, basis),
                DType::C32 => orthogonalize_cgs2_complex_typed::<Complex32>(self, basis),
                DType::C64 => orthogonalize_cgs2_complex_typed::<Complex64>(self, basis),
                _ => None,
            };
            if let Some(result) = fast {
                return result.map(Some);
            }
        }

        Ok(None)
    }

    /// Whether [`Self::try_orthogonalize_cgs2_complex_host`] can take this vector
    /// against `basis` once it has the index order of `basis`. Lets a caller decline
    /// before it permutes the vector.
    pub(crate) fn admits_host_block(&self, basis: &[Self]) -> bool {
        fn admits<T: BlockScalar>(basis: &[IdxTensor]) -> bool {
            basis.iter().all(|vector| {
                vector.existing_compact_storage().is_some()
                    && vector.dense_vector_slice::<T>().is_some()
                    && vector.same_ordered_indices(&basis[0])
            })
        }
        if self.tracks_grad() || self.storage.storage_kind() != StorageKind::Dense {
            return false;
        }
        match self.storage.dtype() {
            Some(DType::F64) => admits::<f64>(basis),
            Some(DType::C64) => admits::<Complex64>(basis),
            _ => false,
        }
    }

    /// [`Self::try_orthogonalize_cgs2_complex_batched`] for operands in
    /// runtime-free double-precision host storage, as explicit sessions use them.
    /// Single precision is left to the per-vector route, which computes in double
    /// precision.
    ///
    /// # Errors
    /// Returns [`IdxTensorError`] if the result cannot be stored.
    pub(crate) fn try_orthogonalize_cgs2_complex_host(
        &self,
        basis: &[&Self],
    ) -> std::result::Result<Option<(Self, Vec<Complex64>)>, IdxTensorError> {
        if basis.is_empty() || self.indices.is_empty() {
            return Ok(None);
        }
        match self.storage.dtype() {
            Some(DType::F64) => orthogonalize_host_typed::<f64>(self, basis),
            Some(DType::C64) => orthogonalize_host_typed::<Complex64>(self, basis),
            _ => None,
        }
        .transpose()
    }
}

#[cfg(test)]
mod tests;
