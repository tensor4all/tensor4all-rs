- The Hermitian Lanczos and Krylov exponential solvers now classify invalid
  options as `KrylovError::InvalidOptions` and non-Hermitian projected
  operators as `KrylovError::NonHermitian`; backend failures retain their
  original source as `KrylovError::Operation`.
