- `tensor4all-core`: `hermitian_krylov_expm_multiply` no longer reports convergence with a
  wrong result when the exponential strongly damps the start vector (#1898). This also
  affected imaginary-time TDVP. `error_estimate` now accumulates the residual over the
  whole step and is close to the true error of a substep; it was often several times too
  large, so errors now lie closer to `tol`. Output that overflows is an error instead of
  NaN or infinity.
