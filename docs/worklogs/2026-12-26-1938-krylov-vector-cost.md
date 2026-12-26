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
- A product of a tracked scalar and a new one takes about 3% longer, because the
  tensor is needed anyway.

## Remaining constraints

- The block paths accept only untracked, dense host tensors of one dtype and
  runtime. All other operands take the per-vector route, which keeps gradients.
