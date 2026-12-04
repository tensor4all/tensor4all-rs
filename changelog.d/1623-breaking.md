- `tensor4all-core`: `IdxTensor` no longer exposes the backend `Storage` type
  (#1380). Removed: `IdxTensor::new`, `from_indices`, `from_storage` and
  `from_structured_storage` (which took `Arc<Storage>`), and `storage` and
  `to_storage` (which returned it). A zero-length axis, which
  `from_dense_compact` refuses, is built with `from_structured` and one axis
  class per axis. Migration: build tensors with
  `IdxTensor::from_dense` or `from_diag`, and compact host tensors with
  `IdxTensor::from_dense_compact` or the new `IdxTensor::from_structured(indices,
  payload, payload_dims, payload_strides, axis_classes)`. Read the layout with
  the new `IdxTensor::compact_layout` (a `CompactLayout` with `kind`,
  `payload_dims`, `payload_strides`, `axis_classes` and `payload_len`) and the
  values with `IdxTensor::payload_to_vec::<T>()`. Turn a session result into a
  host tensor with `IdxTensor::to_compact`, and detect a Kronecker-delta tensor
  with `IdxTensor::delta_index_groups`. `CompactLayout::structured_payload_len`
  validates structured metadata before a payload is read. The C API is
  unchanged.
