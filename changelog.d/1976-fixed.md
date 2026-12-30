- `tensor4all-tensorbackend`: the SRC error estimators accept finite factors with
  very large or very small entries (#1975). Factors such as `1e20 * I` in `f32` or
  `1e154 * I` in `f64` returned an error, although the estimate is representable.
