- `tensor4all-quanticstransform`: `shift_operator` with `r == 63` and a
  negative offset no longer overflows while normalizing the offset. The
  modulus `2^63` is computed and applied in `i128`, so periodic and
  anti-periodic shifts of `-1` return the correct operator instead of
  panicking in overflow-checked builds.
