- `tensor4all-partitionedtreetn`: fast-path unit-bond scalar-times-identity prefactor
  patches in `PartitionedTreeTN::contract`, `contract_selected`, `contract_on_lanes`,
  and `contract_selected_on_lanes` (#1589, #1410). Scaling is applied to a single
  tensor of the other operand via `TreeTN::scale_mut` / `TreeTN::scale_mut_on_session`
  after site-index replacement, preserving link dimensions with no new public API surface.
