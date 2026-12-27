- `tensor4all-core`: the Hermitian Krylov solvers use their block orthogonalization
  also when the operator returns its result as a transposed contraction (#1940). The
  projected operators of TDVP and DMRG do that, so there the faster path from #1901
  almost never ran. Two-site TDVP sweeps with bond dimension 16 to 64 take 0.42 to
  0.74 times as long; the states agree to rounding.
