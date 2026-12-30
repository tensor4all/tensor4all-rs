# Issue #2014 generalized product-check contraction

This experiment compares the Cartesian fallback, a sequential prototype, and
the production sequential dispatch on the same local-node cases. The results
support decision **(b)**: keep the two-input/two-child specialization and the
chain fast path, and use the sequential routine for the generic fallback.

## Highlights

- For two inputs and three child messages, production is 6.26x, 111.3x, and
  1,113.5x faster than the paired Cartesian reference at `chi = 2, 4, 8`.
- For three inputs and two child messages, production is 10.16x and 213.2x
  faster at `chi = 2, 4`. At `chi = 8`, the reference was not timed; the
  current estimate is 15.872 s and is explicitly not a measured result.
- The three-input production path grows about 47.96x from `chi = 4` to `8`.
  The prototype grew about 179.5x. The fixed-order leading operation count
  predicts 64x; finite-size and cache effects can change measured ratios.
- The existing two-input/two-child specialization remains about 8.8–9.0x
  faster than forcing the production sequential path on those cases.

## Measurement conditions

The prototype and production runs each used an exclusive allocation of logical
CPUs 8–15. During the prototype run, other work averaged 0.22 busy CPUs on the
other eight logical CPUs (2.75% capacity), and foreign CPU use on the measured
set was 0.22%. During the production run, those values were 0.32 busy CPUs
elsewhere (4.0% capacity) and 0.6% foreign CPU use on the measured set. Both
runs reported zero memory-stall time and no memory pressure. See
[`protocol.md`](protocol.md) for the full setup.

## Results

[`results.csv`](results.csv) contains each measured mean, its 95% confidence
interval, and sample count for both runs. Rows with zero samples are estimates;
their scaled ranges are not confidence intervals measured at `chi = 8`. The
earlier `16.318 s` value is also an estimate, not a measured `chi = 8` time.
The detailed interpretation and temporary-storage counts are in
[`summary.md`](summary.md).
