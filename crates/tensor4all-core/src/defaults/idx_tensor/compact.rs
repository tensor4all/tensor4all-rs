//! Compact-payload inspection and construction on [`IdxTensor`].
//!
//! The backend `Storage` type stays inside `tensor4all-core`: downstream
//! crates and the C API read and build compact payloads through the methods
//! here instead of naming it (tensor4all-rs#1380).

use std::sync::Arc;

use tensor4all_tensorbackend::{Storage, StorageError, StorageKind, StorageScalar};

use super::{IdxTensor, IdxTensorError};
use crate::defaults::DynIndex;

/// Whether every compact payload value is exactly one, read in place.
///
/// A payload that cannot be borrowed contiguously answers `false`; callers
/// treat that as "not known to be all ones", never as an error.
pub(crate) fn payload_is_all_ones(storage: &Storage) -> bool {
    use num_complex::{Complex32, Complex64};
    if let Ok(Some(slice)) = storage.payload_f64_col_major_view_if_contiguous() {
        slice.iter().all(|&v| v == 1.0_f64)
    } else if let Ok(Some(slice)) = storage.payload_c64_col_major_view_if_contiguous() {
        slice.iter().all(|&v| v == Complex64::new(1.0, 0.0))
    } else if let Ok(Some(slice)) = storage.payload_f32_col_major_view_if_contiguous() {
        slice.iter().all(|&v| v == 1.0_f32)
    } else if let Ok(Some(slice)) = storage.payload_c32_col_major_view_if_contiguous() {
        slice.iter().all(|&v| v == Complex32::new(1.0, 0.0))
    } else {
        false
    }
}

/// Layout metadata of an [`IdxTensor`]'s compact payload.
///
/// A compact payload stores only the independent values of a tensor: a dense
/// tensor stores every element, a diagonal tensor one value per diagonal
/// position, and a structured tensor one value per combination of its payload
/// axes. Logical axes that share an axis class share one payload axis.
///
/// Obtain it with [`IdxTensor::compact_layout`]; read the values in the same
/// payload order with [`IdxTensor::payload_to_vec`]. Build a structured tensor
/// from the same three pieces of metadata with [`IdxTensor::from_structured`].
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_tensorbackend::StorageKind;
///
/// let i = DynIndex::new_dyn(3);
/// let j = DynIndex::new_dyn(3);
/// let diag = IdxTensor::from_diag(vec![i, j], vec![1.0_f64, 2.0, 3.0]).unwrap();
/// let layout = diag.compact_layout().unwrap();
/// assert_eq!(layout.kind(), StorageKind::Diagonal);
/// assert_eq!(layout.payload_dims(), &[3]);
/// assert_eq!(layout.payload_strides(), &[1]);
/// assert_eq!(layout.axis_classes(), &[0, 0]);
/// assert_eq!(layout.payload_len(), 3);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactLayout {
    kind: StorageKind,
    payload_dims: Vec<usize>,
    payload_strides: Vec<isize>,
    axis_classes: Vec<usize>,
    payload_len: usize,
}

impl CompactLayout {
    fn of(storage: &Storage) -> Self {
        Self {
            kind: storage.storage_kind(),
            payload_dims: storage.payload_dims().to_vec(),
            payload_strides: storage.payload_strides().to_vec(),
            axis_classes: storage.axis_classes().to_vec(),
            payload_len: storage.payload_len(),
        }
    }

    /// Return the storage kind: dense, diagonal, or general structured.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_tensorbackend::StorageKind;
    ///
    /// let t = IdxTensor::from_dense(vec![DynIndex::new_dyn(2)], vec![1.0_f64, 2.0]).unwrap();
    /// assert_eq!(t.compact_layout().unwrap().kind(), StorageKind::Dense);
    /// ```
    pub fn kind(&self) -> StorageKind {
        self.kind
    }

    /// Return the payload dimensions, one per axis class.
    ///
    /// For a dense tensor these equal the logical dimensions; a diagonal
    /// tensor has a single payload axis.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    ///
    /// let t = IdxTensor::from_dense(
    ///     vec![DynIndex::new_dyn(2), DynIndex::new_dyn(3)],
    ///     vec![0.0_f64; 6],
    /// )
    /// .unwrap();
    /// assert_eq!(t.compact_layout().unwrap().payload_dims(), &[2, 3]);
    /// ```
    pub fn payload_dims(&self) -> &[usize] {
        &self.payload_dims
    }

    /// Return the payload strides, in stored scalar elements.
    ///
    /// The strides describe the compact payload buffer, not the logical dense
    /// tensor.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    ///
    /// let t = IdxTensor::from_dense(
    ///     vec![DynIndex::new_dyn(2), DynIndex::new_dyn(3)],
    ///     vec![0.0_f64; 6],
    /// )
    /// .unwrap();
    /// assert_eq!(t.compact_layout().unwrap().payload_strides(), &[1, 2]);
    /// ```
    pub fn payload_strides(&self) -> &[isize] {
        &self.payload_strides
    }

    /// Return the axis class of every logical axis.
    ///
    /// Logical axes with the same class share one payload axis. A dense
    /// tensor has `[0, 1, ...]`; a diagonal tensor repeats `0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    ///
    /// let i = DynIndex::new_dyn(2);
    /// let j = DynIndex::new_dyn(2);
    /// let t = IdxTensor::from_diag(vec![i, j], vec![1.0_f64, 2.0]).unwrap();
    /// assert_eq!(t.compact_layout().unwrap().axis_classes(), &[0, 0]);
    /// ```
    pub fn axis_classes(&self) -> &[usize] {
        &self.axis_classes
    }

    /// Return the number of stored payload elements.
    ///
    /// This is the length of the backing payload buffer. For a strided
    /// payload with gaps (for example `payload_dims = [2, 2]` with
    /// `payload_strides = [3, 1]`, five elements) it includes the gap
    /// elements, while [`IdxTensor::payload_to_vec`] returns only the
    /// `payload_dims.iter().product()` referenced values.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    ///
    /// let i = DynIndex::new_dyn(4);
    /// let j = DynIndex::new_dyn(4);
    /// let t = IdxTensor::from_diag(vec![i, j], vec![1.0_f64; 4]).unwrap();
    /// assert_eq!(t.compact_layout().unwrap().payload_len(), 4);
    /// ```
    pub fn payload_len(&self) -> usize {
        self.payload_len
    }

    /// Validate structured payload metadata and return the payload length it
    /// requires.
    ///
    /// Use it to reject a payload of the wrong length before reading or
    /// allocating it, as the C API does with untrusted buffers. The arguments
    /// are those of [`IdxTensor::from_structured`].
    ///
    /// # Errors
    ///
    /// Returns [`IdxTensorError::Operation`] when the axis classes are not
    /// canonical (first occurrences numbered `0, 1, ...`), when the payload
    /// rank does not match the axis classes, when dimensions and strides have
    /// different lengths, when a stride is negative, or when a size product
    /// overflows `usize`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::CompactLayout;
    ///
    /// // A rank-3 copy tensor [left, site, right] with left == right.
    /// let required = CompactLayout::structured_payload_len(&[2, 3], &[1, 2], &[0, 1, 0]).unwrap();
    /// assert_eq!(required, 6);
    /// assert!(CompactLayout::structured_payload_len(&[2], &[-1], &[0]).is_err());
    /// ```
    pub fn structured_payload_len(
        payload_dims: &[usize],
        payload_strides: &[isize],
        axis_classes: &[usize],
    ) -> Result<usize, IdxTensorError> {
        Storage::validate_structured_metadata(payload_dims, payload_strides, axis_classes)
            .map_err(|error| IdxTensorError::operation("structured payload layout", error))
    }
}

impl IdxTensor {
    /// Return the layout of this tensor's compact payload.
    ///
    /// A tensor whose authoritative payload is eager is snapshotted to
    /// compact storage first, as [`Self::payload_to_vec`] does; use
    /// [`Self::storage_kind`] when only the kind is needed, which never
    /// snapshots.
    ///
    /// # Errors
    ///
    /// Returns [`IdxTensorError::Storage`] when the eager payload cannot be
    /// converted to compact storage, when its dtype has no compact
    /// representation, or when a deferred eager operation failed.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_tensorbackend::StorageKind;
    ///
    /// let left = DynIndex::new_dyn(2);
    /// let site = DynIndex::new_dyn(3);
    /// let right = DynIndex::new_dyn(2);
    /// let t = IdxTensor::from_copy_selector(left, site, right, 1, 2.5_f64).unwrap();
    /// let layout = t.compact_layout().unwrap();
    /// assert_eq!(layout.kind(), StorageKind::Structured);
    /// assert_eq!(layout.axis_classes(), &[0, 1, 0]);
    /// assert_eq!(layout.payload_dims(), &[2, 3]);
    /// assert_eq!(layout.payload_len(), 6);
    /// ```
    pub fn compact_layout(&self) -> Result<CompactLayout, IdxTensorError> {
        Ok(CompactLayout::of(self.to_storage()?.as_ref()))
    }

    /// Copy the compact payload values, in payload column-major order.
    ///
    /// The values are those of the payload described by
    /// [`Self::compact_layout`], not the logical dense tensor: a diagonal
    /// tensor returns its diagonal. Use [`Self::to_vec`] for the logical
    /// dense values. The scalar type must be the stored one; nothing is
    /// widened or narrowed. The result has one value per payload position,
    /// `payload_dims.iter().product()` elements, so for a strided payload
    /// with gaps it is shorter than [`CompactLayout::payload_len`].
    ///
    /// # Errors
    ///
    /// Returns [`IdxTensorError::PayloadScalarTypeMismatch`] when `T` is not
    /// the stored scalar type (check with [`IdxTensorError::is_payload_scalar_type_mismatch`]),
    /// and [`IdxTensorError::Storage`] when the payload cannot be snapshotted
    /// to compact storage.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    ///
    /// let i = DynIndex::new_dyn(2);
    /// let j = DynIndex::new_dyn(2);
    /// let t = IdxTensor::from_diag(vec![i, j], vec![1.0_f64, 2.0]).unwrap();
    /// assert_eq!(t.payload_to_vec::<f64>().unwrap(), vec![1.0, 2.0]);
    /// assert_eq!(t.to_vec::<f64>().unwrap(), vec![1.0, 0.0, 0.0, 2.0]);
    /// assert!(t
    ///     .payload_to_vec::<f32>()
    ///     .unwrap_err()
    ///     .is_payload_scalar_type_mismatch());
    /// ```
    pub fn payload_to_vec<T: StorageScalar>(&self) -> Result<Vec<T>, IdxTensorError> {
        let storage = self.to_storage()?;
        T::payload_vec(storage.as_ref()).map_err(|error| match error {
            StorageError::ScalarKindMismatch { .. } => IdxTensorError::PayloadScalarTypeMismatch,
            other => IdxTensorError::operation("payload readback", anyhow::Error::new(other)),
        })
    }

    /// Build a tensor from a structured compact payload.
    ///
    /// Logical axis `k` of the result is `indices[k]`; it reads payload axis
    /// `axis_classes[k]`, so logical axes with the same class move together
    /// (a Kronecker delta between them). The payload holds
    /// [`CompactLayout::structured_payload_len`] values addressed by
    /// `payload_strides`, in stored scalar elements; with column-major
    /// strides `[1, d0, d0 * d1, ...]` it is the column-major payload array.
    /// Dense (`axis_classes = [0, 1, ...]`) and diagonal (`[0, 0, ...]`)
    /// payloads are the special cases the result reports as such.
    ///
    /// # Arguments
    ///
    /// - `indices`: unique logical indices; `indices[k].dim` must equal
    ///   `payload_dims[axis_classes[k]]`.
    /// - `payload`: the payload values, in any floating scalar type.
    /// - `payload_dims`: one dimension per axis class.
    /// - `payload_strides`: one non-negative stride per payload axis.
    /// - `axis_classes`: one class per logical axis, numbered canonically
    ///   (the first new class is `0`, the next `1`, ...).
    ///
    /// # Errors
    ///
    /// Returns [`IdxTensorError::Operation`] when the metadata is invalid (see
    /// [`CompactLayout::structured_payload_len`]) or the payload length does
    /// not match it, and another [`IdxTensorError`] when the indices are not
    /// unique or do not match the payload dimensions.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_tensorbackend::StorageKind;
    ///
    /// // T[l, s, r] = payload[l, s] when l == r, else 0.
    /// let l = DynIndex::new_dyn(2);
    /// let s = DynIndex::new_dyn(2);
    /// let r = DynIndex::new_dyn(2);
    /// let t = IdxTensor::from_structured(
    ///     vec![l, s, r],
    ///     vec![1.0_f64, 2.0, 3.0, 4.0],
    ///     vec![2, 2],
    ///     vec![1, 2],
    ///     vec![0, 1, 0],
    /// )
    /// .unwrap();
    /// assert_eq!(t.storage_kind(), StorageKind::Structured);
    /// assert_eq!(
    ///     t.to_vec::<f64>().unwrap(),
    ///     vec![1.0, 0.0, 3.0, 0.0, 0.0, 2.0, 0.0, 4.0],
    /// );
    /// ```
    pub fn from_structured<T: StorageScalar>(
        indices: Vec<DynIndex>,
        payload: Vec<T>,
        payload_dims: Vec<usize>,
        payload_strides: Vec<isize>,
        axis_classes: Vec<usize>,
    ) -> Result<Self, IdxTensorError> {
        let storage = Storage::new_structured(payload, payload_dims, payload_strides, axis_classes)
            .map_err(|error| IdxTensorError::operation("structured construction", error))?;
        Self::from_storage(indices, Arc::new(storage))
    }

    /// Return a copy of this tensor whose payload is compact host storage.
    ///
    /// The copy has the same indices, values and storage kind. Its payload is
    /// detached from any eager runtime, so indexed reads on it enter no
    /// execution engine. It is also detached from automatic differentiation:
    /// the copy never tracks gradients, even when `self` does
    /// ([`Self::tracks_grad`]). Use it to read a result produced on an
    /// explicit session back as an ordinary host tensor.
    ///
    /// # Errors
    ///
    /// Returns [`IdxTensorError::Storage`] when the eager payload cannot be
    /// converted to compact storage, when its dtype has no compact
    /// representation, or when a deferred eager operation failed.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    ///
    /// let i = DynIndex::new_dyn(2);
    /// let j = DynIndex::new_dyn(2);
    /// let t = IdxTensor::from_diag(vec![i, j], vec![1.0_f64, 2.0]).unwrap();
    /// let host = t.to_compact().unwrap();
    /// assert_eq!(host.indices(), t.indices());
    /// assert_eq!(host.storage_kind(), t.storage_kind());
    /// assert_eq!(host.to_vec::<f64>().unwrap(), vec![1.0, 0.0, 0.0, 2.0]);
    /// ```
    pub fn to_compact(&self) -> Result<Self, IdxTensorError> {
        Self::from_storage(self.indices.clone(), self.to_storage()?)
    }

    /// Return the index groups of a Kronecker-delta tensor, or `None`.
    ///
    /// A tensor qualifies when its storage is diagonal or structured and every
    /// compact payload value is exactly one. It then equals the product, over
    /// the returned groups, of a Kronecker delta that ties the indices of one
    /// group together (a group of one index is a factor of ones). Groups are
    /// numbered by axis class, and each lists its indices in axis order. Use
    /// it to apply a structured identity or bridge algebraically instead of
    /// contracting it.
    ///
    /// # Returns
    ///
    /// `None` for dense storage, for a payload with any value other than one,
    /// for a payload that cannot be snapshotted or read in place, and for a
    /// tensor that tracks gradients ([`Self::tracks_grad`]): applying such a
    /// tensor algebraically would drop its gradient, so it must be contracted.
    /// A `None` is "not known to be a delta", not an error.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{structured_identity_tensor, DynIndex, IdxTensor};
    ///
    /// let (a, b) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
    /// let id = structured_identity_tensor(&[a.clone()], &[b.clone()], false).unwrap();
    /// assert_eq!(id.delta_index_groups(), Some(vec![vec![a.clone(), b.clone()]]));
    ///
    /// let diag = IdxTensor::from_diag(vec![a, b], vec![1.0_f64, 2.0]).unwrap();
    /// assert_eq!(diag.delta_index_groups(), None);
    /// ```
    pub fn delta_index_groups(&self) -> Option<Vec<Vec<DynIndex>>> {
        if self.storage_kind() == StorageKind::Dense || self.tracks_grad() {
            return None;
        }
        let storage = self.to_storage().ok()?;
        if !payload_is_all_ones(storage.as_ref()) {
            return None;
        }
        let classes = storage.axis_classes();
        if classes.len() != self.indices.len() {
            return None;
        }
        let n_classes = classes.iter().copied().max().map_or(0, |max| max + 1);
        let mut groups: Vec<Vec<DynIndex>> = vec![Vec::new(); n_classes];
        for (index, &class) in self.indices.iter().zip(classes) {
            groups[class].push(index.clone());
        }
        Some(groups)
    }
}
