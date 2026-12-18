//! Slice kernels for already materialized, untracked, dense host tensors.

#[cfg(test)]
use super::note_eager_payload_read;
use super::{lassq_norm, IdxTensor, IdxTensorError, IdxTensorStorage, StructuredPayload};
use crate::{AnyScalar, DynIndex, IndexLike};
use num_complex::{Complex32, Complex64};
use std::sync::Arc;
use tenferro::DType;
use tensor4all_tensorbackend::{
    dense_native_tensor_from_col_major_owned, ScalarTensorElement, StorageKind, StorageScalar,
};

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
        // Preserve the runtime mismatch errors of the general path.
        self.same_ordered_indices(other)
            && match (self.eager_value(), other.eager_value()) {
                (Some(a), Some(b)) => Arc::ptr_eq(a.runtime(), b.runtime()),
                (None, None) => true,
                _ => false,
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

    // Scale uses the payload's width, adding complexity when needed. Leave
    // changes of dtype, tracked coefficients, and coefficients that need
    // eager adoption to the existing route, preserving its error handling.
    pub(super) fn vector_coefficient<T: StorageScalar>(scalar: &AnyScalar) -> Option<T> {
        if scalar.tracks_grad() || (scalar.is_complex() && !T::IS_COMPLEX) {
            return None;
        }
        scalar.as_tensor().ok()?.eager_value()?;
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

    pub(super) fn try_dense_scale(
        &self,
        scalar: &AnyScalar,
    ) -> Option<std::result::Result<Self, IdxTensorError>> {
        fn scale<T: StorageScalar>(
            tensor: &IdxTensor,
            scalar: &AnyScalar,
        ) -> Option<std::result::Result<IdxTensor, IdxTensorError>> {
            let values = tensor.dense_vector_slice::<T>()?;
            let coefficient = IdxTensor::vector_coefficient::<T>(scalar)?;
            let scaled = values.iter().map(|&x| coefficient * x).collect();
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
        match self.storage.dtype()? {
            DType::F32 => scale::<f32>(self, scalar),
            DType::F64 => scale::<f64>(self, scalar),
            DType::C32 => scale::<Complex32>(self, scalar),
            DType::C64 => scale::<Complex64>(self, scalar),
            _ => None,
        }
    }

    pub(super) fn try_dense_axpby(
        &self,
        a: &AnyScalar,
        other: &Self,
        b: &AnyScalar,
    ) -> Option<std::result::Result<Self, IdxTensorError>> {
        if !self.compatible_vector_pair(other)
            || matches!(
                (&self.storage, &other.storage),
                (
                    IdxTensorStorage::Materialized(_),
                    IdxTensorStorage::Materialized(_)
                )
            )
        {
            // Two materialized operands already have a compact-storage kernel
            // with its own widened arithmetic and dtype promotion rules.
            return None;
        }
        fn axpby<T: StorageScalar>(
            lhs: &IdxTensor,
            a: &AnyScalar,
            rhs: &IdxTensor,
            b: &AnyScalar,
        ) -> Option<std::result::Result<IdxTensor, IdxTensorError>> {
            let x = lhs.dense_vector_slice::<T>()?;
            let y = rhs.dense_vector_slice::<T>()?;
            let a = IdxTensor::vector_coefficient::<T>(a)?;
            let b = IdxTensor::vector_coefficient::<T>(b)?;
            let combined = x.iter().zip(y).map(|(&x, &y)| a * x + b * y).collect();
            Some(lhs.publish_vector(lhs.indices.clone(), combined))
        }
        match self.storage.dtype()? {
            DType::F32 => axpby::<f32>(self, a, other, b),
            DType::F64 => axpby::<f64>(self, a, other, b),
            DType::C32 => axpby::<Complex32>(self, a, other, b),
            DType::C64 => axpby::<Complex64>(self, a, other, b),
            _ => None,
        }
    }

    pub(super) fn try_dense_inner_product(
        &self,
        other: &Self,
    ) -> Option<std::result::Result<AnyScalar, IdxTensorError>> {
        if !self.compatible_vector_pair(other) || self.indices.is_empty() {
            return None;
        }
        fn inner_product<T: StorageScalar + ScalarTensorElement>(
            lhs: &IdxTensor,
            rhs: &IdxTensor,
        ) -> Option<std::result::Result<AnyScalar, IdxTensorError>> {
            let x = lhs.dense_vector_slice::<T>()?;
            let y = rhs.dense_vector_slice::<T>()?;
            let value = x
                .iter()
                .zip(y)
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
            DType::F32 => inner_product::<f32>(self, other),
            DType::F64 => inner_product::<f64>(self, other),
            DType::C32 => inner_product::<Complex32>(self, other),
            DType::C64 => inner_product::<Complex64>(self, other),
            _ => None,
        }
    }
}
