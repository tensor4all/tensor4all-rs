- `tensor4all-treetn`: the per-bond step shared by exact canonicalization and
  `TreeTN::compress_chain_on_session` no longer allocates connection-index vectors and
  hash sets to re-validate and rewrite unchanged site spaces, and reuses the source tensor's
  index list. Results and errors are unchanged (#1538).
