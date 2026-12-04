- `tensor4all-partitionedtreetn`, `tensor4all-quanticstransform`: exact adaptive
  merge-refine and the patched Fourier transform on a caller-owned host engine (#1607).
  `schedule_merge_refine_with_engine`, `ReconstructionTarget::from_partition_with_engine`
  and `patched_fourier_transform_with_engine` take the engine as their last argument and
  never enter the process-global backend. They support `OperatorApplication::Exact` and
  reject device engines and gradient-tracking inputs. The scheduler and target report these
  as `InvalidOptions`; the Fourier front end wraps them in
  `QuanticsTransformError::Reconstruction` and reports a non-`Exact` application as
  `InvalidConfiguration`.
