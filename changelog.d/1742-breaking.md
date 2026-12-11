- `tensor4all-itensorlike`: `TensorTrain::set_llim` and `TensorTrain::set_rlim`
  now return `Result<()>` instead of `()` and validate caller-supplied limits
  with checked `i32` arithmetic alongside `TensorTrain::with_ortho`, returning
  `TensorTrainError::InvalidOrthogonalityLimits` without panicking or clearing
  the canonical region on out-of-range inputs (`#1741`).
