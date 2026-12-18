- `tensor4all-partitionedtreetn`: `OperatorApplication::Isometric` no longer
  tightens the SVD threshold on every fit retry (#1845). A retry still doubles
  the zip-up start cap, but tightens the threshold tenfold only when a larger
  start cannot change the fit. Accepted leaf images now keep about the rank one
  SVD truncation at their budget keeps, instead of up to twice that, and spend
  most of their budget: on a 2D patched Fourier transform with 159 and 303
  leaves, Σχ³ of the Level-0 images fell 2.6–3.1×. The error contract is
  unchanged.
