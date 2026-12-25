- `tensor4all-treetn`: SRC contraction returns different results for a given
  seed (#1871). Each random probe vector now has the fixed length `sqrt(dim)`
  instead of a Gaussian length. Adaptive SRC on long chains and trees therefore
  loses a localized part of the result, without a warning, for fewer seeds. It
  can still happen: `SrcOptions::rtol` is a stopping tolerance, not an error
  bound.
