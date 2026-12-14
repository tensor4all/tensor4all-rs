- `tensor4all-simplett`: `AbstractTensorTrain::norm2`/`norm`/`log_norm` no
  longer return `inf` for a finite norm whose square is above `sqrt(f64::MAX)`.
  The squared norm was squared again before taking the square root; the value
  is now taken with `abs_val()` directly, and `log_norm` divides by the real
  scale with `div_real` so complex division cannot overflow in its denominator.
