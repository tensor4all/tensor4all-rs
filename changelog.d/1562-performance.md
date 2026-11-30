- `tensor4all-treetn`: `TreeTN::compress_chain_on_session` decides each bond's retained rank
  from the singular values before building the factors, so it no longer materializes
  full-rank factors and copies the kept part (#1562, #1538). Results are bit-identical;
  the truncation rule is unchanged. About 11-18% faster chain compression from
  bond dimension 16 on (Apple M3).
