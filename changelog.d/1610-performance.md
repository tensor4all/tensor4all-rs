- `tensor4all-tensorci`: the batched branch of `crossinterpolate2` and
  `crossinterpolate2_matrix` with Full pivoting allocates each panel index once
  instead of allocating and reallocating it (#1609). Requests, ranks, sweeps
  and results are unchanged; on Apple M3 (one thread, cheap test functions)
  the fits ran 2-20 % faster in the issue's measurements.
