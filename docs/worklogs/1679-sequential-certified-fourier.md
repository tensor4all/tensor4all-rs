# Sequential certified Fourier application

## Decisions

- Apply the normalized multi-axis Fourier product as ordered one-axis operators
  to each leaf, retaining the state topology. A scheduler entry for a product
  of disjoint unitary subset operators owns the shared leaf allowance and its
  certificate accounting; the fused path remains available for other modes.
- Divide the remaining leaf allowance among the remaining axes. Carry unused
  allowance forward and conservatively round the remaining budget down so
  floating-point subtraction cannot spend beyond the application allocation.

## Verification conclusions and constraints

- Small real and complex patched inputs cover interleaved, permuted, reversed,
  shared-node and three-axis layouts against dense DFTs, independently computed
  per-pass certificates, and the fused scheduler.
- The summed bound assumes each constructed factor is unitary. Normalization
  alone does not ensure this for a Fourier MPO approximated by interpolation or
  rank compression; construction error and any resulting amplification are
  outside the report. Performance figures from the issue are external evidence;
  this change does not add a new local timing claim.
