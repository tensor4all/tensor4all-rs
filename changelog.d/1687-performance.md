- `tensor4all-treetn`, `tensor4all-partitionedtreetn`, and `tensor4all-quanticstransform`:
  normalized multi-axis patched Fourier transforms with certified application
  now apply one axis at a time using per-factor spectral-norm bounds
  (`M_k >= ||A_k||_2`), weighted error propagation across later passes, and
  fallback to the fused path when tight bounds are uneconomical, while
  avoiding redundant forward SVDs and dense gap-delta contractions in
  certified chain application.
