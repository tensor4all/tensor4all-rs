- `tensor4all-tensorci`: the batched branch of `crossinterpolate2` and
  `crossinterpolate2_matrix` with Full pivoting allocates each panel index once
  instead of allocating and reallocating it (#1609). Requests, ranks, sweeps
  and results are unchanged; in the issue's measurements the fits ran 1-20 %
  faster (Apple M3 and AMD Ryzen 7 9800X3D, one thread, cheap test functions).
