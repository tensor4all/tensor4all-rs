- `tensor4all-treetn`: SRC contraction results whose requested centre is a chain
  endpoint now carry canonical metadata that matches their tensors, so
  `TreeTN::norm()` returns the represented norm instead of an unrelated factor
  norm (#1635).
