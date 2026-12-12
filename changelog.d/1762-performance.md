- `tensor4all-partitionedtreetn`: uniform merge-refine volume-budget region
  dropping now evaluates multi-term region norms in two lane-parallel stages
  (per-term norms with triangle-inequality bounds followed by pairwise Gram
  inner products, falling back to an exact sum only near the threshold),
  avoiding `O((Σ D_i)^3)` direct-sum QR sweeps and saturating lanes (#1762).
