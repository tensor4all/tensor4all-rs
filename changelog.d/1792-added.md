- `tensor4all-quanticstransform`: `fourier_operator_error_bound` returns a proved bound on
  the distance between the Fourier MPO and the exact DFT on the same grid (#1777). Pass its
  `defect` to `OperatorApplication::isometric_with_defect` to have
  `patched_fourier_transform` include the operator's isometry defect in `error_bound`. The
  default `OperatorApplication::isometric` still charges no defect and behaves as before. The
  bound is informative up to about 30 bits per axis and excludes discretization error.
  Rust does not specify the accuracy of `f64::sin` and `f64::cos`, so the bound checks every
  value it relies on exactly and returns the new `QuanticsTransformError::InaccurateTrigonometry`,
  not a bound, if one is off by more than `2^-51`; `num-bigint` is therefore no longer an
  optional dependency.
