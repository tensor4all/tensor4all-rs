- `tensor4all-simplett`: SVD compression by `SvdTruncationPolicy`, with the
  truncation error of the call (#1538). `SimpleTensorTrain::compress_svd_with_policy`,
  `compress_svd_with_policy_and_session` and `compressed_svd_with_policy` take a
  policy and an optional rank cap, and return an `SvdTruncationReport` with the
  norm of the singular values dropped at each bond and their total in quadrature,
  which bounds the Frobenius error of the compression. For a per-bond Frobenius
  budget `δ`, use `SvdTruncationPolicy::new(δ²).with_absolute().with_squared_values()
  .with_discarded_tail_sum()`. The tolerance-based `compress` and
  `compress_svd_with_session` are unchanged. `tensor4all-core` adds
  `SvdTruncationPolicy::retained_rank`, the rank rule its SVD wrappers apply, and
  `tensor4all-simplett` re-exports `SvdTruncationPolicy`, `SingularValueMeasure`,
  `ThresholdScale` and `TruncationRule`, so callers of the new API need no
  direct `tensor4all-core` dependency.
