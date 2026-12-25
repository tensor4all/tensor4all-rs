- `tensor4all-treetn`: `LinearOperatorIndexApplyError` and
  `LinearOperatorTaggedApplyError` no longer implement `Eq` (#1875); compare them
  with `PartialEq`. `LinearOperatorIndexApplyError` and `TreeTNOperationError` have
  the new variant `SrcErrorAboveLimit`, and `SrcOptions` has the new field
  `error_check`, so an exhaustive `match` or struct literal must add it.
