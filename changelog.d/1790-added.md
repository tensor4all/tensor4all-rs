- `tensor4all-treetn`: `LinearOperator::map_mpo` edits an operator's MPO in one
  consuming call and checks the index mappings against the result (#1781), for
  example to scale an operator or conjugate its tensors. On a callback error, or
  when the edited MPO no longer serves a mapping, it returns an error and no
  operator; clone the operator first to keep the original.
