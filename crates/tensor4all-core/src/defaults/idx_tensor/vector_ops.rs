//! Slice kernels for already materialized, untracked, dense host tensors.

#[cfg(test)]
use super::note_eager_payload_read;
use super::{lassq_norm, IdxTensor, IdxTensorError, IdxTensorStorage, StructuredPayload};
use crate::{AnyScalar, DynIndex, IndexLike};
use num_complex::{Complex32, Complex64};
use std::borrow::Cow;
use std::sync::Arc;
use tenferro::DType;
use tenferro_ad::EagerTensor;
use tensor4all_tensorbackend::{
    dense_native_tensor_from_col_major_owned, ScalarTensorElement, StorageKind, StorageScalar,
};

/// Largest result, in bytes, that `outer_product` and a dtype-changing `scale`
/// compute here instead of on the engine (#1906).
///
/// The engine route has a fixed cost, about 4 to 6 us per call on an AMD Ryzen 9
/// 6900HX, plus the wait for other threads. In return a large result is written
/// into pooled memory and by several threads. The loops here write 512 KiB in 11
/// to 19 us, less than the engine took with 1 and with 8 threads; from 1 MiB on
/// a threaded engine can win.
const HOST_RESULT_MAX_BYTES: usize = 1 << 19;

/// Whether a result of `len` values of type `T` is computed without the engine.
fn fits_host_kernel<T>(len: usize) -> bool {
    len.checked_mul(std::mem::size_of::<T>())
        .is_some_and(|bytes| bytes <= HOST_RESULT_MAX_BYTES)
}

impl IdxTensor {
    /// A fast-path probe: never materialize, transfer, or detach a value.
    pub(super) fn dense_vector_slice<T: StorageScalar>(&self) -> Option<&[T]> {
        if self.tracks_grad()
            || self.storage.storage_kind() != StorageKind::Dense
            || !self.has_unique_indices()
            || !self
                .storage
                .payload_dims()
                .iter()
                .copied()
                .eq(self.indices.iter().map(IndexLike::dim))
        {
            return None;
        }
        match &self.storage {
            IdxTensorStorage::Materialized(storage) => T::payload_view(storage).ok().flatten(),
            IdxTensorStorage::Eager { inner, .. } => inner.value().ok()?.as_slice::<T>().ok(),
            IdxTensorStorage::Compact(payload) => {
                payload.payload.value().ok()?.as_slice::<T>().ok()
            }
            IdxTensorStorage::Deferred { .. } => None,
        }
    }

    pub(super) fn same_ordered_indices(&self, other: &Self) -> bool {
        // Index equality omits the dimension, and index replacement can
        // create repeated indices. Leave those to the general path.
        self.indices.len() == other.indices.len()
            && self.has_unique_indices()
            && self
                .indices
                .iter()
                .zip(&other.indices)
                .all(|(a, b)| a == b && a.dim() == b.dim())
    }

    pub(super) fn compatible_vector_pair(&self, other: &Self) -> bool {
        self.same_ordered_indices(other) && self.same_vector_runtime(other)
    }

    fn same_vector_runtime(&self, other: &Self) -> bool {
        // Preserve the runtime mismatch errors of the general path.
        match (self.eager_value(), other.eager_value()) {
            (Some(a), Some(b)) => Arc::ptr_eq(a.runtime(), b.runtime()),
            (None, None) => true,
            _ => false,
        }
    }

    /// How `other`'s payload lines up with `self`'s for an elementwise kernel,
    /// or `None` when the pair must take the general path.
    ///
    /// A pair holding the same index set in a different order (a contraction
    /// output against a stored vector, for instance) is accepted too: the
    /// general path would transpose `other` lazily and then scale and add
    /// through the eager session, several times the cost of one gather (#1857).
    pub(super) fn vector_pair_order(&self, other: &Self) -> Option<VectorPairOrder> {
        if !self.same_vector_runtime(other) {
            return None;
        }
        if self.same_ordered_indices(other) {
            return Some(VectorPairOrder::Same);
        }
        // Only two dense payloads can be gathered. Checking that first also
        // keeps the stride planning below away from structured operands, whose
        // logical extent need not fit in `usize`.
        if self.indices.len() != other.indices.len()
            || self.storage.storage_kind() != StorageKind::Dense
            || other.storage.storage_kind() != StorageKind::Dense
            || !self.has_unique_indices()
        {
            return None;
        }
        // With `self`'s indices unique and the lengths equal, finding every one
        // of them in `other` makes `other` a permutation of `self`.
        let other_dims: Vec<usize> = other.indices.iter().map(IndexLike::dim).collect();
        let other_strides = col_major_strides(&other_dims)?;
        let strides = self
            .indices
            .iter()
            .map(|index| {
                let position = other.indices.iter().position(|other| other == index)?;
                (other_dims[position] == index.dim()).then_some(other_strides[position])
            })
            .collect::<Option<Vec<_>>>()?;
        Some(VectorPairOrder::Permuted { strides })
    }

    /// `other`'s dense payload in `self`'s column-major order: borrowed when
    /// the orders match, one gathered copy otherwise.
    pub(super) fn aligned_vector_values<'a, T: StorageScalar>(
        &self,
        other: &'a Self,
        order: &VectorPairOrder,
    ) -> Option<Cow<'a, [T]>> {
        let values = other.dense_vector_slice::<T>()?;
        match order {
            VectorPairOrder::Same => Some(Cow::Borrowed(values)),
            VectorPairOrder::Permuted { strides } => {
                let dims: Vec<usize> = self.indices.iter().map(IndexLike::dim).collect();
                Some(Cow::Owned(gather_strided(values, &dims, strides)))
            }
        }
    }

    pub(super) fn try_dense_norm<const SQUARED: bool>(
        &self,
        dtype: DType,
        operation: &'static str,
    ) -> Option<std::result::Result<f64, IdxTensorError>> {
        fn reduce<T: StorageScalar, const SQUARED: bool>(
            tensor: &IdxTensor,
            operation: &'static str,
        ) -> Option<std::result::Result<f64, IdxTensorError>> {
            let values = tensor.dense_vector_slice::<T>()?;
            #[cfg(test)]
            if tensor.storage.eager().is_some() {
                note_eager_payload_read();
            }
            let norm = lassq_norm::<SQUARED>(values.iter().map(|&value| {
                let (re, im) = value.widened_parts();
                Complex64::new(re, im)
            }));
            Some(norm.ok_or(IdxTensorError::NaNInput { operation }))
        }
        match dtype {
            DType::F32 => reduce::<f32, SQUARED>(self, operation),
            DType::F64 => reduce::<f64, SQUARED>(self, operation),
            DType::C32 => reduce::<Complex32, SQUARED>(self, operation),
            DType::C64 => reduce::<Complex64, SQUARED>(self, operation),
            _ => None,
        }
    }

    // The coefficient in the payload's own dtype. Leave changes of dtype,
    // tracked coefficients, and coefficients that need eager adoption to the
    // existing route, preserving its error handling.
    pub(super) fn vector_coefficient<T: StorageScalar>(scalar: &AnyScalar) -> Option<T> {
        if scalar.tracks_grad() || (scalar.is_complex() && !T::IS_COMPLEX) {
            return None;
        }
        if !scalar.is_plain_value() {
            scalar.as_tensor().ok()?.eager_value()?;
        }
        Some(T::from_widened_parts(scalar.real(), scalar.imag()))
    }

    pub(super) fn publish_vector<T: StorageScalar>(
        &self,
        indices: Vec<DynIndex>,
        values: Vec<T>,
    ) -> std::result::Result<Self, IdxTensorError> {
        // The compatibility scale/contraction paths adopt runtime-free host
        // operands into the legacy runtime. Keep that ownership (and its
        // NoContext error), while eager operands retain their own runtime.
        let Some(template) = self.storage.eager() else {
            return Self::from_dense(indices, values);
        };
        let dims = Self::expected_dims_from_indices(&indices);
        let native = dense_native_tensor_from_col_major_owned(values, &dims)?;
        let inner = Self::untracked_inner(native, Arc::clone(template.runtime()))?;
        // INVARIANT: indices are either the validated input indices checked
        // by dense_vector_slice or empty (inner product). The native
        // constructor checks the result length against their dimensions.
        Ok(Self {
            storage: IdxTensorStorage::from_eager_dense(inner, indices.len()),
            indices,
            eager_cache: Self::empty_eager_cache(),
        })
    }

    /// Scale without the engine, or `None` when the general path must run,
    /// as it does for a large result of another dtype than the payload.
    ///
    /// The result dtype follows `scale_target_dtype`: the payload keeps its
    /// width and becomes complex when `scalar` is.
    pub(super) fn try_dense_scale(
        &self,
        scalar: &AnyScalar,
    ) -> Option<std::result::Result<Self, IdxTensorError>> {
        fn scale<T: StorageScalar, U: StorageScalar>(
            tensor: &IdxTensor,
            scalar: &AnyScalar,
            promote: impl Fn(T) -> U,
        ) -> Option<std::result::Result<IdxTensor, IdxTensorError>> {
            let values = tensor.dense_vector_slice::<T>()?;
            let same_dtype = T::IS_COMPLEX == U::IS_COMPLEX;
            let no_error = scalar.is_plain_value() || scalar.as_tensor().is_ok();
            if !(same_dtype && no_error) && !fits_host_kernel::<U>(values.len()) {
                return None;
            }
            let coefficient = U::from_widened_parts(scalar.real(), scalar.imag());
            let scaled = values.iter().map(|&x| coefficient * promote(x)).collect();
            Some(
                tensor
                    .publish_vector(tensor.indices.clone(), scaled)
                    .map(|mut result| {
                        // Scaling compact storage has always returned a compact eager
                        // payload, even when the logical layout is dense.
                        if matches!(
                            tensor.storage,
                            IdxTensorStorage::Materialized(_) | IdxTensorStorage::Compact(_)
                        ) {
                            result.storage = match result.storage {
                                IdxTensorStorage::Eager {
                                    inner,
                                    axis_classes,
                                } => IdxTensorStorage::Compact(Arc::new(StructuredPayload {
                                    payload_dims: inner.shape().to_vec(),
                                    payload: inner,
                                    axis_classes,
                                })),
                                storage => storage,
                            };
                        }
                        result
                    }),
            )
        }
        // A tracked coefficient belongs to the general path, and so does one
        // that carries a retained error, which is reported there.
        if scalar.tracks_grad() {
            return None;
        }
        if !scalar.is_plain_value() {
            match scalar.as_tensor() {
                Ok(tensor) => {
                    tensor.eager_value()?;
                }
                // Without `global-defaults` an untracked scalar never has a tensor;
                // its value joins the payload's runtime, as in `scale_eager_payload`.
                #[cfg(not(feature = "global-defaults"))]
                Err(_) if self.storage.eager().is_some() => {}
                Err(_) => return None,
            }
        }
        match (self.storage.dtype()?, scalar.is_complex()) {
            (DType::F32, false) => scale(self, scalar, |x: f32| x),
            (DType::F64, false) => scale(self, scalar, |x: f64| x),
            (DType::F32, true) => scale(self, scalar, f32::into_complex),
            (DType::F64, true) => scale(self, scalar, f64::into_complex),
            (DType::C32, _) => scale(self, scalar, |x: Complex32| x),
            (DType::C64, _) => scale(self, scalar, |x: Complex64| x),
            _ => None,
        }
    }

    pub(super) fn try_dense_axpby(
        &self,
        a: &AnyScalar,
        other: &Self,
        b: &AnyScalar,
    ) -> Option<std::result::Result<Self, IdxTensorError>> {
        let order = self.vector_pair_order(other)?;
        if matches!(order, VectorPairOrder::Same)
            && matches!(
                (&self.storage, &other.storage),
                (
                    IdxTensorStorage::Materialized(_),
                    IdxTensorStorage::Materialized(_)
                )
            )
        {
            // Two materialized operands in the same layout already have a
            // compact-storage kernel with its own widened arithmetic and dtype
            // promotion rules. In different orders they never reach it.
            return None;
        }
        fn axpby<T: StorageScalar>(
            lhs: &IdxTensor,
            a: &AnyScalar,
            rhs: &IdxTensor,
            b: &AnyScalar,
            order: &VectorPairOrder,
        ) -> Option<std::result::Result<IdxTensor, IdxTensorError>> {
            let x = lhs.dense_vector_slice::<T>()?;
            let a = IdxTensor::vector_coefficient::<T>(a)?;
            let b = IdxTensor::vector_coefficient::<T>(b)?;
            let y = lhs.aligned_vector_values::<T>(rhs, order)?;
            let combined = x
                .iter()
                .zip(y.iter())
                .map(|(&x, &y)| a * x + b * y)
                .collect();
            Some(lhs.publish_vector(lhs.indices.clone(), combined))
        }
        match self.storage.dtype()? {
            DType::F32 => axpby::<f32>(self, a, other, b, &order),
            DType::F64 => axpby::<f64>(self, a, other, b, &order),
            DType::C32 => axpby::<Complex32>(self, a, other, b, &order),
            DType::C64 => axpby::<Complex64>(self, a, other, b, &order),
            _ => None,
        }
    }

    pub(super) fn try_dense_inner_product(
        &self,
        other: &Self,
    ) -> Option<std::result::Result<AnyScalar, IdxTensorError>> {
        if self.indices.is_empty() {
            return None;
        }
        let order = self.vector_pair_order(other)?;
        fn inner_product<T: StorageScalar + ScalarTensorElement>(
            lhs: &IdxTensor,
            rhs: &IdxTensor,
            order: &VectorPairOrder,
        ) -> Option<std::result::Result<AnyScalar, IdxTensorError>> {
            let x = lhs.dense_vector_slice::<T>()?;
            let y = lhs.aligned_vector_values::<T>(rhs, order)?;
            let value = x
                .iter()
                .zip(y.iter())
                .fold(T::zero(), |sum, (&x, &y)| sum + x.conjugate() * y);
            // Leave overflow and nonfinite arithmetic to the original
            // contraction kernel, including its nonfinite propagation.
            let (re, im) = value.widened_parts();
            if !re.is_finite() || !im.is_finite() {
                return None;
            }
            Some(
                lhs.publish_vector(vec![], vec![value])
                    .map(|tensor| AnyScalar::from_published(value, tensor)),
            )
        }
        match self.storage.dtype()? {
            DType::F32 => inner_product::<f32>(self, other, &order),
            DType::F64 => inner_product::<f64>(self, other, &order),
            DType::C32 => inner_product::<Complex32>(self, other, &order),
            DType::C64 => inner_product::<Complex64>(self, other, &order),
            _ => None,
        }
    }
}

/// How a second operand's payload lines up with the first's in a dense
/// elementwise kernel (see `IdxTensor::vector_pair_order`).
pub(super) enum VectorPairOrder {
    /// The same indices in the same order: the payloads line up entry by entry.
    Same,
    /// The same index set in another order. `strides[j]` is the step through
    /// the second operand's column-major payload along the first's axis `j`.
    Permuted { strides: Vec<usize> },
}

/// Outer product of two untracked payloads without the engine, in the dtype
/// `target`, or `None` when the engine must run: for a large result, for
/// operands of two runtimes, and for a payload that is not contiguous host data.
///
/// `target` must be able to represent every value of both dtypes.
pub(super) fn dense_outer_payload(
    lhs: &EagerTensor,
    rhs: &EagerTensor,
    target: DType,
) -> Option<anyhow::Result<EagerTensor>> {
    fn outer<T: StorageScalar>(
        lhs: &EagerTensor,
        rhs: &EagerTensor,
    ) -> Option<anyhow::Result<EagerTensor>> {
        let mut dims = lhs.shape().to_vec();
        dims.extend_from_slice(rhs.shape());
        let len = dims
            .iter()
            .try_fold(1_usize, |len, &dim| len.checked_mul(dim))?;
        if !fits_host_kernel::<T>(len) {
            return None;
        }
        let values = outer_values(&promoted_values::<T>(lhs)?, &promoted_values::<T>(rhs)?);
        Some(
            dense_native_tensor_from_col_major_owned(values, &dims).and_then(|native| {
                Ok(IdxTensor::untracked_inner(
                    native,
                    Arc::clone(lhs.runtime()),
                )?)
            }),
        )
    }
    if !Arc::ptr_eq(lhs.runtime(), rhs.runtime()) || lhs.tracks_grad() || rhs.tracks_grad() {
        return None;
    }
    match target {
        DType::F32 => outer::<f32>(lhs, rhs),
        DType::F64 => outer::<f64>(lhs, rhs),
        DType::C32 => outer::<Complex32>(lhs, rhs),
        DType::C64 => outer::<Complex64>(lhs, rhs),
        _ => None,
    }
}

/// The payload's values as `T`: borrowed when it has that dtype, one widened
/// copy otherwise, and `None` when it is not contiguous host data.
fn promoted_values<T: StorageScalar>(tensor: &EagerTensor) -> Option<Cow<'_, [T]>> {
    fn widen<S: StorageScalar, T: StorageScalar>(tensor: &EagerTensor) -> Option<Cow<'_, [T]>> {
        let values = tensor.value().ok()?.as_slice::<S>().ok()?.iter();
        let widened = values.map(|&value| {
            let (re, im) = value.widened_parts();
            T::from_widened_parts(re, im)
        });
        Some(Cow::Owned(widened.collect()))
    }
    if let Ok(values) = tensor.value().ok()?.as_slice::<T>() {
        return Some(Cow::Borrowed(values));
    }
    match tensor.dtype() {
        DType::F32 => widen::<f32, T>(tensor),
        DType::F64 => widen::<f64, T>(tensor),
        DType::C32 => widen::<Complex32, T>(tensor),
        DType::C64 => widen::<Complex64, T>(tensor),
        _ => None,
    }
}

/// `x[i] * y[j]` in column-major order, `x`'s axis fastest.
fn outer_values<T: StorageScalar>(x: &[T], y: &[T]) -> Vec<T> {
    // A loop per column costs more than the column itself when it is short.
    fn short_columns<T: StorageScalar, const N: usize>(x: [T; N], y: &[T]) -> Vec<T> {
        y.iter().flat_map(|&y| x.map(|x| x * y)).collect()
    }
    match *x {
        [a] => short_columns([a], y),
        [a, b] => short_columns([a, b], y),
        [a, b, c] => short_columns([a, b, c], y),
        [a, b, c, d] => short_columns([a, b, c, d], y),
        _ => {
            let mut values = Vec::with_capacity(x.len() * y.len());
            for &y in y {
                values.extend(x.iter().map(|&x| x * y));
            }
            values
        }
    }
}

/// Column-major strides of a payload with dimensions `dims`, or `None` when
/// the extent overflows `usize`.
pub(super) fn col_major_strides(dims: &[usize]) -> Option<Vec<usize>> {
    let mut stride = 1_usize;
    dims.iter()
        .map(|&dim| {
            let current = stride;
            stride = stride.checked_mul(dim)?;
            Some(current)
        })
        .collect()
}

/// Read `values` in column-major order over `dims`, stepping `strides[j]`
/// through `values` along axis `j`. With the strides of a permuted layout this
/// transposes `values` into the order of `dims` in one pass.
pub(super) fn gather_strided<T: Copy>(values: &[T], dims: &[usize], strides: &[usize]) -> Vec<T> {
    let total = dims.iter().product::<usize>();
    let mut gathered = Vec::with_capacity(total);
    let (Some(&inner_dim), Some(&inner_stride)) = (dims.first(), strides.first()) else {
        // Rank 0: the single entry.
        gathered.extend(values.first().copied());
        return gathered;
    };
    if total == 0 {
        return gathered;
    }
    let mut counter = vec![0; dims.len()];
    let mut base = 0;
    loop {
        gathered.extend((0..inner_dim).map(|i| values[base + i * inner_stride]));
        // Advance the outer axes like an odometer, the second axis fastest.
        let mut axis = 1;
        loop {
            if axis == dims.len() {
                return gathered;
            }
            counter[axis] += 1;
            base += strides[axis];
            if counter[axis] < dims[axis] {
                break;
            }
            base -= strides[axis] * dims[axis];
            counter[axis] = 0;
            axis += 1;
        }
    }
}
