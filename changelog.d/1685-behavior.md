- `tensor4all-treetn`: on the general tree zip-up schedule, partial
  `apply_linear_operator` under `ApplyOptions::zipup()` now passes through
  untouched identity subtrees hanging directly on the contraction `center` at
  any SVD threshold and any `max_bond_dim` (extending the exact zero-threshold
  uncapped pass-through of #1197; #1682). Marked subtrees are emitted unchanged
  and keep their input bond dimensions — including bonds a truncating zip-up
  would otherwise have cut or capped (such as under a gap `center` or inside a
  marked subtree with multiple bonds leaving it) — while untouched subtrees
  under a factorized non-center node keep the ordinary contraction and SVD path.
