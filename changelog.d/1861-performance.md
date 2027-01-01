- `tensor4all-core`: a truncated SVD of a tall or wide `f64` or `Complex64`
  matrix (`min(m, n) >= 64` and aspect ratio above `11/6`) on the CPU applies
  the orthogonal QR factor only to the singular vectors it keeps (#1861,
  #1830). This covers `svd_with`, `svd_with_in` and the SVD of `factorize`.
  Singular values match up to rounding (and non-degenerate singular vectors up
  to per-vector phase; repeated singular values span the same subspace when not
  split by truncation). Smaller, gradient-tracking, GPU-resident and
  `f32`/`Complex32` operands keep the thin SVD.
