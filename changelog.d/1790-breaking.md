- `tensor4all-treetn`: `LinearOperator::new` and `LinearOperator::new_multi` check
  their index mappings and return `Result<LinearOperator, TreeTNOperationError>`
  (#1781). Each mapping's node must be a node of the MPO, its internal index a
  site index of the MPO at that node with the dimension of its true index and the
  dimension the MPO holds it with (index equality ignores the dimension), and no
  internal index may be mapped twice. Before, any mapping was stored and only
  failed, or silently did nothing, when the operator was used. Add `?` at each
  call; an operator that is refused now had a mapping its MPO cannot serve.
