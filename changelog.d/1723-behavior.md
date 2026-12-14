- `tensor4all-tensorci`: with `batched_f: Some(..)`, the global pivot search now
  calls `batched_f` once per walk start and once per coordinate scan, instead of
  calling `f` point by point (#1723). Results are bit-identical when
  `batched_f(points)[k] == f(&points[k])` bit for bit. For `crossinterpolate2_matrix`,
  the source receives fewer, larger calls. `MatrixSamplingStats` counters may
  differ only when the cache is at its byte limit.
