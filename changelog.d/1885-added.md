- `tensor4all-core`: `TensorVectorSpace::component_range` and
  `component_range_in` read the largest and the smallest nonzero absolute value
  among the real and imaginary parts, the latter in a caller-owned execution
  context (#1885). The SRC error check uses them to rescale operands by powers
  of two only where a product would overflow or underflow.
  `SrcErrorCheck::computed` now fails when the parts span too wide a range for
  that, instead of returning a wrong norm.
