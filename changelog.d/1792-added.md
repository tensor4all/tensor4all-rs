- `tensor4all-quanticstransform`: `fourier_operator_error_bound` returns a proved bound on
  the distance between the Fourier MPO and the exact DFT on the same grid (#1777). Pass its
  `defect` to `OperatorApplication::isometric_with_defect` to have
  `patched_fourier_transform` include the operator's isometry defect in `error_bound`. The
  default `OperatorApplication::isometric` still charges no defect and behaves as before. The
  bound is informative up to about 30 bits per axis and excludes discretization error.
