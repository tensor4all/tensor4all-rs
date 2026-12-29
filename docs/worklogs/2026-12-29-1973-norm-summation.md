# Accurate sums of squares for the tensor norm (#1973)

## Decisions

- **Fix the sum, not the check.** Every caller of `norm` benefits, and the
  roundoff allowance of `SrcErrorCheck` stays as strict as it was.
- **Short plain blocks, compensation between them.** A block of 64 real
  components is added in eight lanes, and the block sums are added with their
  rounding errors. The error does not grow with the length, and the lanes are
  faster than the old loop. Compensating every term is exact to rounding too, but
  about 2.5 times slower than the blocks. Pairwise summation is about as fast, but
  its error grows slowly with the length.
- **Extreme values** are divided by one power of two and summed the same way.
  Payloads that are not contiguous are added one by one with compensation.
- **`Lassq`** remains for `isapprox` and for extreme values that are not
  contiguous. Its scale is now a power of two, because rescaling by any other
  factor rounds, and it carries the rounding error of its sum. `isapprox`
  compares the ratio of the norms instead of their logarithms, which lost about
  three digits near the ends of the range.

## Verification conclusions and constraints

- The cases of the issue are accurate to 1.3e-15, and `SrcErrorCheck` accepts all
  four of its examples without a change of its own.
- Timing passed the limits fixed beforehand, after two inconclusive comparisons
  and one amendment of the repetition count: see the
  [experiment](../experiments/2026-12-29-1973-norm-summation.md). Dense norms from
  1024 to 1048576 elements take 0.22 to 0.82 of the time. Tensors of at most 16
  elements take up to 4% longer.
- Not changed: sums of squares outside this reduction, such as the residual norm
  that `hermitian_cgs2_in_place` only compares with a threshold, the column norms
  of the SRC estimator in `tensor4all-tensorbackend`, and inner products.
