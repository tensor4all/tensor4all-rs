- `tensor4all-treetn`: partial `apply_linear_operator` under `ApplyOptions::zipup()`
  on the general tree schedule now passes through untouched identity subtrees
  hanging directly on the contraction `center` at any SVD threshold and any
  `max_bond_dim` (previously limited to exact zero-threshold uncapped zip-up;
  #1682). Every node in such a subtree is emitted without factorization and the
  subtree's root bond enters only `center` (which the zip-up never factorizes),
  so untouched subtrees attached directly to `center` come out unchanged without
  altering any truncation decision on the operator's region, while untouched
  subtrees under a factorized non-center node keep the ordinary contraction and
  SVD path.
