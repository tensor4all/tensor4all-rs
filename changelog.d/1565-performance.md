- `tensor4all-treetn`: `TreeTN::replace_tensor` and the per-bond step of the edge sweep
  (canonicalization, truncation and `TreeTN::compress_chain_on_session`) no longer allocate
  connection-index vectors and hash sets, and skip rewriting a site space that does not
  change (#1565, #1538). Checks, error variants and texts are intended to be unchanged;
  results are compared bit for bit by the chain-compression tests.
