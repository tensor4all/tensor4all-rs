# Issue #2014 contraction measurement protocol

## Cases and setup

- Baseline: `faabeff89a862b604a3fe41e4d356e95ec849719` (merged #2015).
- Prototype: sequential-contraction prototype and correctness harness at
  `2babbb5c76caac117bad3dfdf4d147e120766e8e`.
- Production: the checked-product implementation in `403d6097`; the measured
  dispatch calls the production fallback directly.
- Each timed case contracts one non-root node. Input cores, child messages,
  and site weights are prepared outside the timed closure. Scalars are `f64`,
  physical dimension is 2, and all parent and child bond dimensions are the
  same `chi`.
- Cases: two inputs with three child messages at `chi = 2, 4, 8`; three inputs
  with two child messages at `chi = 2, 4, 8` for the sequential paths and
  `chi = 2, 4` for the Cartesian reference; and two inputs with two child
  messages at `chi = 2, 4, 8` for the existing specialization and sequential
  comparison.
- Criterion used 15 samples, a 1 s warmup, and a 3 s target measurement time
  per case. The prototype suite and production suite each ran once. The
  production suite took 113.3 s.
- Both runs were on an AMD Ryzen 9 6900HX under WSL2/Hyper-V, using an exclusive
  allocation of logical CPUs 8–15. CPU frequency and boost policy were not
  exposed.

## Run conditions

The prototype run used 2.04 CPU seconds of foreign work on logical CPUs 8–15
(0.22% foreign CPU use) and averaged 0.22 busy CPUs on the other eight logical
CPUs (2.75% capacity). Its sampled memory peak was about 36 MiB, with zero
memory-stall time.

The production run used 5.41 CPU seconds of foreign work on logical CPUs 8–15
(0.6% foreign CPU use) and averaged 0.32 busy CPUs on the other eight logical
CPUs (4.0% capacity). Its sampled memory peak was about 32 MiB, with zero
memory-stall time. Both runs passed the predeclared cleanliness checks and
showed no memory pressure.

## Estimates

The original review reported `16.318 s` for the old three-input `chi = 8`
fallback. This was an estimate from a `31.872 ms` `chi = 4` mean scaled by
`512 = 2^9`; it was never timed at `chi = 8`. Its scaled range of
`16.271–16.356 s` is not a measured confidence interval.

In the paired production suite, the old fallback's `chi = 4` mean was
`30.999 ms`. Scaling that mean by 512 gives an updated estimate of `15.872 s`
for `chi = 8`, with a scaled range of `15.838–15.907 s`. This also was not
measured at `chi = 8`; the range is not a confidence interval from that case.

[`results.csv`](results.csv) records the mean, 95% confidence interval, and
sample count for every measured case. Estimated rows have zero samples and an
`interval_kind` that says their range was scaled rather than measured.
