# Issue #2014 generalized product-check contraction

## Setup

This is the predeclared local-node evaluation for replacing the Cartesian
fallback with a sequential contraction. The baseline is
`faabeff89a862b604a3fe41e4d356e95ec849719`; the test-only prototype and
Criterion harness are at `2babbb5c76caac117bad3dfdf4d147e120766e8e`. Each timed
case contracts one non-root node with `f64` cores, physical dimension 2, and
uniform parent and child bond dimension `chi`. Core and message setup is
outside the timed closure.

The run used Criterion with 15 samples, 1 second warmup, and a 3 second target
measurement per case. `ai-run measure` pinned the job to logical CPUs 8–15 on
an AMD Ryzen 9 6900HX under WSL2/Hyper-V. Frequency and boost policy were not
exposed. The recorded `ai-run` verdict is `CLEAN`; the full report is in
[`ai-run-measurement.json`](ai-run-measurement.json). The case protocol is in
[`protocol.md`](protocol.md), and raw Criterion samples and estimates are in
[`criterion/`](criterion/).

## Paired timings

Criterion mean and 95% confidence interval. Times are per local contraction.

| Inputs, child messages | `chi` | Old Cartesian mean [95% CI] | Sequential prototype mean [95% CI] | Old / sequential |
| --- | ---: | ---: | ---: | ---: |
| 2, 3 | 2 | 33.107 µs [32.999, 33.214] | 6.9350 µs [6.9185, 6.9510] | 4.77x |
| 2, 3 | 4 | 8.1529 ms [8.0819, 8.2487] | 102.98 µs [102.71, 103.31] | 79.2x |
| 2, 3 | 8 | 2.0972 s [2.0931, 2.1027] | 2.2082 ms [2.2062, 2.2106] | 949.7x |
| 3, 2 | 2 | 64.892 µs [64.728, 65.062] | 12.580 µs [12.524, 12.631] | 5.16x |
| 3, 2 | 4 | 31.872 ms [31.779, 31.946] | 871.60 µs [870.30, 873.33] | 36.6x |
| 3, 2 | 8 | not run | 156.61 ms [156.35, 156.88] | **old time estimated below** |

The old three-input `chi=8` case was not run. Its **estimated** runtime is
`16.318 s`, calculated from the measured `chi=4` mean (`31.872 ms`) multiplied
by `512 = 2^9`, the old fallback's `chi^9` loop-count ratio. Scaling the
`chi=4` Criterion interval gives `16.271–16.356 s`; those endpoints are not a
confidence interval measured at `chi=8`. The corresponding `104.2x` speedup is
also an estimate because its old-time denominator is estimated.

For three inputs and two child messages, the sequential prototype grew from
`0.87160 ms` at `chi=4` to `156.61 ms` at `chi=8`, about `179.7x` or `chi^7.49`
(rounded to `180x`, `chi^7.5`). The leading operation-count formula for this
fixed order is `O(d chi^6)`, which predicts `64x` from `chi=4` to 8. The larger
prototype runtime ratio includes its coordinate-vector allocation on each
output and finite-size/cache effects; it is not an inherent lower bound. The
production implementation reuses coordinate buffers. A different contraction
order may also change the asymptotic exponent, but this evaluation does not
establish which order is optimal.

The old fallback visits `d chi^(n(q+1))` output/site/child-combination tuples
at a non-root node with `n` inputs and `q` child messages. The sequential
schedule costs `O(d chi^(q+1))` for `n=1`, or `O(d chi^(2+q(n-1)))` for `n>=2`
and `q>=1`; the root has no parent factor and costs `O(d chi^q)` for `n=1` or
`O(d chi^(1+q(n-1)))` for `n>=2, q>=1`. These formulas describe this schedule,
not a lower bound over all possible orders.

## Specialization comparison

| `chi` | Existing two-input/two-child specialization | Sequential prototype | Sequential slowdown |
| ---: | ---: | ---: | ---: |
| 2 | 248.06 ns [244.41, 254.24] | 2.9693 µs [2.9649, 2.9747] | 12.0x |
| 4 | 1.3373 µs [1.3336, 1.3410] | 18.246 µs [18.203, 18.291] | 13.6x |
| 8 | 16.103 µs [16.032, 16.159] | 179.51 µs [179.16, 179.86] | 11.1x |

This supports decision **(b)**: preserve the existing two-input,
two-child specialization and chain fast path, and replace only the generic
fallback.

## Temporary storage

Counts are peak simultaneously live intermediate buffers in the prototype;
they exclude copied cores, retained child messages, the output message, and
axis metadata. With physical dimension `d=2`, the two-input/three-child and
three-input/two-child cases peak at `4 chi^4` and `2 chi^5 + 2 chi^4` scalar
elements. At `chi=8`, that is 16,384 `f64` values (128 KiB) and 73,728 `f64`
values (576 KiB). The existing two-input/two-child specialization uses
`2 chi^3` temporary values (8 KiB at `chi=8`), against `4 chi^3` (16 KiB) for
the prototype. The production workspace estimator uses actual bond dimensions
and includes both intermediate arrays that coexist at a sequential step.
