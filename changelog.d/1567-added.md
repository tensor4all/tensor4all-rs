- `tensor4all-tensorci`: `TCI2OptimizationResult::to_folded` returns a scalar fit as a
  1 × 1 `FoldedMatrixTT` with the cores of `to_tensor_train` unchanged, so scalar and
  matrix fits fold through one call (#1564).
