- `tensor4all-treetn`: on an explicit session, `swap_site_indices_on_session`,
  `restructure_to_on_session` (and `fuse_to_on_session`), and
  `LinearOperator::restructure_to_on_session` now contract a diagonal or
  structured factor whose values are all equal (a scaled Kronecker delta, such
  as the compact identity on a spectator node) into its dense neighbour as an
  exact identity instead of refusing it (#1608). The neighbour is still checked
  for session admission and its dtype is promoted as in a dense contraction.
  Non-uniform diagonal or structured payloads, and compact factors with no
  dense neighbour, are still refused.
  The same applies where these session contractions are reached from
  `tensor4all-partitionedtreetn`, for example a uniform diagonal prefactor in
  `PartitionedTreeTN::contract_on_lanes`, which now matches the serial
  `contract` instead of being refused.
