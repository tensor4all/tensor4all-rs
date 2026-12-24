- `tensor4all-treetn` and `tensor4all-itensorlike`: the tensors of a network can no
  longer be changed in place (#1395). `TreeTN::tensor_mut`, `TensorTrain::tensor_mut`
  and `TensorTrain::tensors_mut` are removed. Build the new tensor from `tensor` and
  put it in place with `TreeTN::replace_tensor` or `TensorTrain::set_tensor`.
  `TreeTN::bond_index_mut` is no longer public. To rename a bond at the same
  dimension, use `TensorIndex::replaceind` on the network: it returns a network with the
  new index in both endpoint tensors and in the bond bookkeeping. For fresh ids on every
  bond, use `TreeTN::sim_link_indices_mut`. `TreeTN::replace_edge_bond` is not a
  replacement for a rename: it updates the bookkeeping only, not the endpoint tensors.
