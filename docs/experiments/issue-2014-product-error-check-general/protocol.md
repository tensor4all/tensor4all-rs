# Issue #2014 generalized product-check prototype

## Predeclared experiment

- Baseline: `faabeff89a862b604a3fe41e4d356e95ec849719` (merged #2015).
- Candidate: `2babbb5c` (sequential-contraction prototype and its local
  benchmark/correctness harness).
- Harness: the ignored unit-test Criterion probe in
  `crates/tensor4all-treeaci/src/product_error_check/tests/sequential.rs`.
- Profile: release, with `CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0`.
  Every case is one local non-root node; setup and allocations for input cores,
  child messages, and site weights are outside the timed closure. Scalar is
  `f64`, physical dimension is 2, all parent and child bond dimensions equal
  `chi`, and thread settings are one.
- Hardware: AMD Ryzen 9 6900HX under WSL2/Hyper-V. `ai-run measure` owns CPUs
  8-15; the observer and this session are pinned to CPUs 0-7. Frequency and
  boost policy are not exposed.
- Cases, all at `chi = 2, 4, 8`:
  - two inputs, three child messages: old generic vs sequential;
  - three inputs, two child messages: old generic vs sequential for `chi=2,4`,
    and sequential at `chi=8`;
  - two inputs, two child messages: existing specialized dispatch vs sequential.
- Statistics: Criterion mean and 95% confidence interval, 15 samples, 1 s
  warmup, 3 s target measurement time. The complete case set runs in one
  `ai-run measure` session.
- Non-regression gate for replacing the existing specialization: the upper CI
  of the sequential mean is at most 110% of the existing-specialization upper
  CI at each `chi`. The generalized cases must be faster than the old generic
  path at each measured `chi`; the `chi=8` three-input old-path cell is
  estimated from its `chi=4` mean using the exact `chi^9` loop-count ratio
  (`512x`) and is labelled as an estimate.
- No selective retries, post-hoc cell changes, or threshold changes. Only
  `verdict=CLEAN` is reportable.
