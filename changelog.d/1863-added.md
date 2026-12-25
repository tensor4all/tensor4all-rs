- `tensor4all-partitionedtreetn`: `PartitionedTreeTN::contract_selected_from_initial`,
  with `_on_session` and `_on_lanes` counterparts (#1863). With
  `ContractionMethod::Fit`, each wanted output formed by one pair starts its Fit
  from the patch of an earlier result under the same key, for example the
  previous iteration of an outer loop, instead of the zip-up start. Outputs with
  no earlier patch, outputs summed from several pairs and exactly contracted
  pairs get the patch `contract_selected` returns. `tensor4all-treetn` adds
  `contract_fit_from_initial_on_session`, the session counterpart of
  `contract_fit_from_initial`, and `FitOptions: From<&ContractionOptions>`.
