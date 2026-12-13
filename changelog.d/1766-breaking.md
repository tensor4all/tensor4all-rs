- `tensor4all-partitionedtreetn`: `schedule_merge_refine_certified_product` and
  `schedule_merge_refine_certified_product_on_lanes` are renamed
  `schedule_merge_refine_product` and `schedule_merge_refine_product_on_lanes`,
  since they now accept `OperatorApplication::Isometric` as well as
  `OperatorApplication::Certified`. `OperatorApplication` gains the variant
  `Isometric`, so an exhaustive `match` needs an arm for it. `ApplyOptions`
  (tensor4all-treetn) gains the
  public field `initial_max_bond_dim`, so struct literals without
  `..Default::default()` must set it.
