- `tensor4all-core`: the dense host permutation of an `IdxTensor` (the reorder before
  QR, SVD and factorization of a non-identity index order) copies with precomputed
  strides and no per-element allocation, instead of one element at a time with two
  `Vec`s per element (#1557, #1538). Results are bit-identical. Speeds up treetn
  factorizations, notably chain compression at small bond dimension.
