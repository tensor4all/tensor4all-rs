- `tensor4all-partitionedtreetn`: `OperatorApplication::Isometric` no longer
  tightens the SVD threshold on every fit retry (#1845). A retry still doubles
  the zip-up start cap, but tightens the threshold tenfold only when a larger
  start cannot change the fit. A fit that needs retries now keeps about the rank
  one SVD truncation at its budget keeps: in the regression test, a 2D patched
  Fourier transform with 4 input patches, the leaf bonds are 21–22, the same
  range as the SVD's, instead of 23. Accepted images can therefore have larger errors than
  before, still within their budget: there the fits charge 35% of their
  allowance instead of 1.9%. The error contract is unchanged.
