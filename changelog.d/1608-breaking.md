- `tensor4all-partitionedtreetn`, `tensor4all-quanticstransform`: `schedule_merge_refine`,
  `ReconstructionTarget::from_partition` and `patched_fourier_transform` now take a
  caller-owned host engine, `exec: &mut dyn ExecutionEngine`, as their last argument and
  never enter the process-global backend (#1608). Their implicit-backend forms are
  removed; pass an engine such as `&mut CpuEngine::serial()`. All merge policies and
  `OperatorApplication::Exact`, `Measured` (Naive, Zip-up, Fit, SRC) and `Certified`
  are supported, including partial operators with spectator sites. Device engines and
  gradient-tracking inputs are refused: the scheduler and target report them as
  `InvalidOptions`, and the Fourier front end wraps them in
  `QuanticsTransformError::Reconstruction`. Operator tensors stored as compact
  diagonals or other structured payloads are refused rather than densified, where
  the removed forms accepted them; build operator tensors densely. Measured Zip-up
  keeps a spectator identity out of its QR sweep, so a truncated leaf can differ
  slightly from the removed form's.
