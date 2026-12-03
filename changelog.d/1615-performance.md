- `tensor4all-tensorci`: `crossinterpolate2_matrix` stores the matrix blocks of
  its evaluated points contiguously instead of one shared allocation per point
  (#1611). Requests, ranks, sweeps, results and the `source_points`,
  `entry_requests` and `cache_hits` counters are unchanged.
  `MatrixSamplingStats::payload_bytes` now counts the matrix data only, without
  the reference-count header per point, and the blocks of evicted points stay in
  the buffer and keep counting.
