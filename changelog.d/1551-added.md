- `tensor4all-tensorci`: `FoldedMatrixTT` is constructible and its cores are accessible (#1551, #1537).
  `FoldedMatrixTT::new` validates cores against a `MatrixShape`;
  `from_tensor_train` folds any unit-boundary `[rows, d_1, .., d_L, cols]` chain and
  `to_tensor_train` unfolds it (the round trip from folded is exact, the other direction
  keeps the function, not the cores). `site_tensor`, `site_tensors`,
  `into_site_tensors`, `link_dims`, `link_dim`, `site_dim` and `rank` mirror the
  `AbstractTensorTrain` names; the cores are stored as `simplett::Tensor3`.
  `FoldedMatrixTT::evaluate` no longer copies the first slab; results are bit-identical.
