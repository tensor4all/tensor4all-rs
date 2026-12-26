- `tensor4all-core`: `hermitian_krylov_expm_multiply` takes the longest substep each
  Krylov space resolves instead of retrying with more equal substeps, and
  orthogonalizes with about half the work (#1902). `tol` now limits the error of the
  whole exponential, `error_estimate` is the sum over all substeps, and
  `max_time_splits` is the largest number of substeps.
