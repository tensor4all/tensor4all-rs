# Cost of vectors and scalars in the Krylov solvers (#1938)

## Decisions

- **Transposed operator output (#1940).** The block orthogonalization of the
  Hermitian solvers gathers a transposed `w` into the copy it works on. In two
  TDVP runs all 775 contraction results were contiguous, but 751 had another
  index order than the state, so one transposing copy is unavoidable. It is made
  by the consumer that needs contiguous data. Making it in the contraction or in
  `permute_indices` would also charge callers that only contract again, which
  reads strided operands without a copy.
- **Scalar tensors on demand (#1941).** `AnyScalar` builds its rank-0 tensor when
  a tensor or gradient operation needs it. This was preferred to a second,
  number-only code path for the Hessenberg problem of GMRES, because every user
  of `AnyScalar` benefits and there is one implementation to maintain.
- Clones of a scalar share the tensor through an `Arc`. Without that, scaling
  many tensors by clones of one scalar built a tensor each time: 23% slower for a
  4×4 diagonal tensor. The `Arc` costs about 12 ns per new scalar.
- **Block orthogonalization of GMRES.** GMRES calls the existing
  `try_orthogonalize_cgs2_complex`. For a vector that does not come from a
  Hermitian recurrence it adds a second full pass, so no new public operation was
  needed. `orthogonalize_cgs2` was tried first: it has no breakdown guard and uses
  the portable loops, and made these solves 1.1 to 2.0 times slower.
- Explicit sessions use the same kernels on runtime-free host storage. They accept
  only double precision, because the per-vector route computes single-precision
  projections in double precision.
- Without `global-defaults` there is no runtime for the tensor. `from_value` still
  records that error at once there, so fallible operations report what they
  reported before.

## Verification conclusions

Timings are on an AMD Ryzen 9 6900HX, one thread, isolated runs, against main at
74564a3b.

- #1940: two-site TDVP sweeps take 0.42 to 0.74 of the time (bond dimension 16 to
  64, real and complex vectors). The states agree to 1.6e-14.
- #1941: a new scalar takes 19 ns instead of 818 ns, and an addition 151 ns
  instead of 949 ns. `square_linsolve` takes 0.49 to 0.89 of the time with the same
  residuals, and TDVP states are bit for bit the same.
- Block orthogonalization of GMRES: together with the other two parts,
  `square_linsolve` takes 0.19 to 0.68 of the time for real and complex vectors,
  and 0.20 to 0.71 with four threads. The residuals agree to rounding. With random
  operators the ratio is 0.46 to 0.91; the operator dominates there when its bond
  dimension is 16 or more.
- Near a breakdown, down to an independent part of 1e-14, the loss of orthogonality
  is no larger than twice that of two passes of modified Gram-Schmidt, or it is at
  rounding level.
- A product of a tracked scalar and a new one takes about 3% longer, because the
  tensor is needed anyway.

## Remaining constraints

- The block paths accept only untracked, dense host tensors of one dtype and
  runtime. All other operands take the per-vector route, which keeps gradients.
