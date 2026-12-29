- `tensor4all-core`: truncated QR (`qr`, `qr_with`, `qr_with_in`,
  `qr_with_on_session`) returns `QrError::ComputationError` when `R` has a NaN
  or infinite entry. It dropped such a row and returned `Ok` before. Rows whose
  squared norm overflows are now ranked correctly instead of dropping every
  smaller row.
