# Issue #2014 general contraction prototype

## Decision

Choose **(b)**: keep the existing two-input, degree-three specialization and
the chain fast path; use the sequential contraction for the generic fallback.
The generalized path is much faster than the Cartesian fallback, while the
prototype is 11.1–13.6x slower than the existing specialization on its
two-input, two-child cases.

## Paired local-node timings

Criterion means and 95% confidence intervals. Times are per local node
contraction, with two physical values and uniform parent/child bond `chi`.
`generic -> sequential` compares the old Cartesian loop with the prototype.

| Inputs, child messages | `chi` | Generic mean [95% CI] | Sequential mean [95% CI] | Generic / sequential |
| --- | ---: | ---: | ---: | ---: |
| 2, 3 | 2 | 33.107 µs [32.999, 33.214] | 6.9350 µs [6.9185, 6.9510] | 4.77x |
| 2, 3 | 4 | 8.1529 ms [8.0819, 8.2487] | 102.98 µs [102.71, 103.31] | 79.2x |
| 2, 3 | 8 | 2.0972 s [2.0931, 2.1027] | 2.2082 ms [2.2062, 2.2106] | 949.7x |
| 3, 2 | 2 | 64.892 µs [64.728, 65.062] | 12.580 µs [12.524, 12.631] | 5.16x |
| 3, 2 | 4 | 31.872 ms [31.779, 31.946] | 871.60 µs [870.30, 873.33] | 36.6x |
| 3, 2 | 8 | **estimate: 16.318 s** [16.271, 16.356] | 156.61 ms [156.35, 156.88] | **estimate: 104.2x** |

The three-input `chi=8` generic cell was not run: its loop count is
268,435,456 output/site/child tuples per node and probe. Its estimate uses the
measured `chi=4` mean and CI multiplied by `2^9 = 512`. The two-input,
three-child generic `chi=8` cell was measured (33,554,432 tuples).

For three inputs and two child messages, the sequential prototype grew from
0.87160 ms at `chi=4` to 156.61 ms at `chi=8`, about 179.7x (`chi^7.49`). Its
fixed-order leading work formula is `O(d chi^6)`, which predicts 64x. The
larger prototype runtime ratio includes per-output coordinate-vector
allocations and finite-size/cache effects; it is not an inherent lower bound.
The production implementation reuses coordinate buffers, and a different
contraction order may change the asymptotic exponent.

The existing two-input, two-child specialization is faster than the
sequential prototype:

| `chi` | Existing specialization | Sequential prototype | Sequential slowdown |
| ---: | ---: | ---: | ---: |
| 2 | 248.06 ns [244.41, 254.24] | 2.9693 µs [2.9649, 2.9747] | 12.0x |
| 4 | 1.3373 µs [1.3336, 1.3410] | 18.246 µs [18.203, 18.291] | 13.6x |
| 8 | 16.103 µs [16.032, 16.159] | 179.51 µs [179.16, 179.86] | 11.1x |

## Temporary storage

The counts below are peak simultaneously live intermediate buffers for the
sequential prototype. They exclude copied cores, retained child messages, the
output message, and O(inputs + children) axis metadata. For uniform dimensions
and physical size `d=2`, the degree-four/two-input and degree-three/three-input
cases peak at `4 chi^4` and `2 chi^5 + 2 chi^4` scalar elements respectively.
At `chi=8`, that is 16,384 `f64` values (128 KiB) and 73,728 `f64` values
(576 KiB). The existing two-input degree-three specialization uses `2 chi^3`
temporary values (8 KiB at `chi=8`), versus `4 chi^3` (16 KiB) for the
sequential prototype.

## Reproduction

- Baseline code: `faabeff89a862b604a3fe41e4d356e95ec849719`.
- Prototype/harness commit: `2babbb5c76caac117bad3dfdf4d147e120766e8e`.
- Full case protocol: [`protocol.md`](protocol.md).
- ai-run noise/memory report: [`ai-run-measurement.json`](ai-run-measurement.json),
  `verdict=CLEAN`.
- Raw Criterion JSON samples and estimates: [`criterion/`](criterion/).
