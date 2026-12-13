- `tensor4all-treersi` adds the opt-in, bench-only `phase-timing` feature and
  its `phase_timing` module (#1753): with the feature on, every tree RSI run
  adds its per-phase wall time (setup, sketch with the nested `to_probe` and
  `diag_probe` contractions, exact, candidate, local matmul, Hadamard, row ID,
  gather, publish) to a thread-local registry read with `snapshot()`. Off by
  default; the default build is unchanged.
