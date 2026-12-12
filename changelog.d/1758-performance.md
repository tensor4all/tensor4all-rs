- Adaptive SRC contraction (`contract_src` on chains and trees) no longer
  copies its whole incremental-QR state on every growth step (#696, #1758).
  The `Q`, `R` and `R^{-†}` bookkeeping now grows in place, so its copy cost
  is linear in the final sketch width instead of quadratic. Results are
  bit-identical. At final widths 256–1024 (f64, release, one thread) the
  growth copies fall from about 17–20% of SRC time to under 1%, and SRC runs
  17–23% faster.
