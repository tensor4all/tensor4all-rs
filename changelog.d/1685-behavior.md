- `tensor4all-treetn`: on the general tree zip-up schedule, partial
  `apply_linear_operator` under `ApplyOptions::zipup()` now passes through
  untouched identity subtrees hanging directly on the contraction `center` at
  any SVD threshold and any `max_bond_dim` (extending the exact zero-threshold
  uncapped pass-through of #1197; #1682). Because the marked subtree is
  all-identity, every node in it is emitted without factorization and its root
  bond reaching `center` alters no truncation decision (even when the operator
  acts on `center` or other branches), while untouched subtrees under a
  factorized non-center node keep the ordinary contraction and SVD path.
