- `tensor4all-treetn`: SRC with `final_svd` no longer runs a QR on every edge
  before its final SVD sweep (#1888). Results differ in rounding; the default
  without `final_svd` is unchanged.
