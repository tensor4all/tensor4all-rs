- `tensor4all-core`: `TensorVectorSpace::magnitude_range_in` reads the largest and
  the smallest nonzero entry modulus in a caller-owned execution context (#1885).
  The SRC error check uses it to rescale operands by powers of two only where a
  product would overflow or underflow. `SrcErrorCheck::computed` now fails when
  the entries span too wide a range for that, instead of returning a wrong norm.
