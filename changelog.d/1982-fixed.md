- `tensor4all-tensorbackend`: the rank-deficient SRC estimator now accepts
  finite factors with columns of very different scales (#1980). Each column of
  the sketch factor is scaled to unit norm before stacking its rank threshold,
  and each inverse-adjoint distance is weighted by the original column norm, so
  tiny columns no longer overflow the solve. `ScaledSumSquares::ratio_to` keeps
  full precision at extreme scales.
