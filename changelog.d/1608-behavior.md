- `tensor4all-treetn`: on an explicit session, `swap_site_indices_on_session`,
  `restructure_to_on_session` (and `fuse_to_on_session`), and
  `LinearOperator::restructure_to_on_session` now contract a diagonal or
  structured factor whose values are all equal (a scaled Kronecker delta, such
  as the compact identity on a spectator node) as an exact identity instead of
  refusing it (#1608). Non-uniform diagonal or structured payloads are still
  refused.
