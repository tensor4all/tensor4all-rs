- `tensor4all-itensorlike`: `TensorTrain::set_llim` and `TensorTrain::set_rlim`
  now return `Result<()>` instead of `()` and validate caller-supplied limits
  with checked `i32` arithmetic alongside `TensorTrain::with_ortho`, returning
  `TensorTrainError::InvalidOrthogonalityLimits` without panicking or clearing
  the canonical region on out-of-range inputs (`#1741`). This also adds the
  public `TensorTrainError::InvalidOrthogonalityLimits` variant to the
  non-`#[non_exhaustive]` `TensorTrainError` enum (affecting exhaustive `match`
  arms) and tightens `TensorTrain::with_ortho` to return `Err` on out-of-range
  `(llim, rlim)` pairs it previously accepted and ignored (such as `(0, 0)` or
  `(-1, 3)` on a 1-site train).
