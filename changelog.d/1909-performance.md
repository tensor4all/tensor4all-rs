- `tensor4all-core`: `hermitian_krylov_expm_multiply` spends less time outside the
  operator (#1909). It computes only the needed rows of the projected eigenvectors, and
  dense vectors are orthogonalized in place near a breakdown, also in
  `hermitian_lanczos_lowest_eigenpair`. The projected eigenproblem of the exponential no
  longer needs an execution context unless its own eigensolver fails to converge.
