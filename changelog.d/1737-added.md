- `tensor4all-partitionedtreetn`: `_on_session` forms of the partitioned
  patch operations — `contract_selected_on_session`,
  `axpby_truncated_on_session`, `truncate_adaptive_on_session`,
  `truncate_adaptive_with_budget_sites_on_session`,
  `try_map_patches_on_session`, `try_map_patch_groups_on_session`,
  `try_from_projectors_on_session`, and `partitioned_linsolve_on_session`
  (`PatchLocal` route only; the `GlobalKrylov` route returns an error naming
  the alternatives). Each runs its patches one after another on the
  caller-held `Session` and returns the same result as its serial form, so a
  lane item can run a dependent chain of partitioned operations on the
  session it was handed.
