- `tensor4all-core`: `TensorVectorSpace::component_range` and
  `component_range_in` read the largest and the smallest nonzero absolute value
  among the real and imaginary parts, the latter in a caller-owned execution
  context (#1885). The SRC error check uses them to rescale operands by powers
  of two only where a product would overflow or underflow.
  `SrcErrorCheck::computed` now fails when the parts span too wide a range for
  that, instead of returning a wrong norm.
- `tensor4all-treetn`: when `SrcImageNorm::Computed` contracts in single
  precision, the SRC error check now treats relative errors below about 1.4e-3
  (`16 * f32::EPSILON` in the squared error) as roundoff, instead of about 6e-8
  (#1885). Double precision and `SrcImageNorm::Given` are unchanged.
