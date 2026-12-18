- Reduce the overhead of dense, contiguous, untracked `IdxTensor` vector
  operations (`norm`, `norm_squared`, `scale`, `axpby`, and `inner_product`).
  Norms retain scaled accumulation for extreme magnitudes.
