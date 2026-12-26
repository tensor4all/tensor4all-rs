- `tensor4all-core`, `tensor4all-tensorbackend`: `hermitian_krylov_expm_multiply` and
  `hermitian_lanczos_lowest_eigenpair` orthogonalize dense vectors with the kernels of the
  dense library, through the new trait `HostVectorScalar` (#1920). Complex vectors gain most.
  The last digits of the results may now differ between processors.
