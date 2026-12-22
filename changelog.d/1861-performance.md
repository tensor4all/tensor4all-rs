- `tensor4all-core`: a truncated SVD of a tall or wide `f64` or `Complex64`
  matrix (aspect ratio above 11/6) on the CPU applies the orthogonal QR factor
  only to the singular vectors it keeps (#1861, #1830). This covers `svd_with`,
  `svd_with_in` and the SVD of `factorize`. Singular values and the kept factors
  are unchanged up to rounding and the phase of each vector. Gradient-tracking,
  GPU-resident and `f32`/`Complex32` operands keep the thin SVD.
