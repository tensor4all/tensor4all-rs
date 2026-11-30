- `tensor4all-treetn`: `TreeTNCachedEvaluator` raw message and center kernels
  (`f64` and `Complex64`) now accept trees containing site-free nodes whenever
  every node carries at most one site index and has at least one neighbor
  (#1559, #1560). Multi-site nodes, `f32`/`Complex32` networks, mixed scalar
  kinds, and single-node trees remain on the generic contraction path.
