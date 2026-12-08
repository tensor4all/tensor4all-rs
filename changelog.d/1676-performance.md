- `tensor4all-core`: `hermitian_krylov_expm_multiply` reuses the Krylov basis of
  its input vector when it retries with smaller time steps, instead of
  rebuilding it (#1675). Results and the accepted-step diagnostics are
  unchanged. On a retried step the operator is applied about one third fewer
  times, and runtime falls by about the same fraction (180 to 120 calls,
  0.67-0.70x time in release); calls that never retry are unaffected. While a
  retry is possible, up to two Krylov bases are held at once, so peak memory of
  a retried call on a large vector can grow (1.45x at 65,536 entries).
