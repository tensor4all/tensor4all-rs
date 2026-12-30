- `tensor4all-tensorbackend`: the rank-deficient SRC estimator now accepts
  finite factors with columns of very different scales (#1980). A column much
  smaller than the largest no longer produces a threshold whose inverse
  overflows or a singular solve, and `ScaledSumSquares::ratio_to` keeps full
  precision at extreme scales.
