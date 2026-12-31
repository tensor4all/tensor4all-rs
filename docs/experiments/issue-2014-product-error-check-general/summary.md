# Issue #2014 generalized product-check contraction

## Decision

Choose **(b)**: keep the two-input/two-child specialization and chain fast
path, and use the sequential routine for the generic fallback. The production
sequential path wins decisively on the generalized cases, while the existing
two-input/two-child specialization remains about 8.8–9.0x faster than forcing
the generic sequential routine on its cases.

## Timing results

Times are Criterion means with 95% confidence intervals, per local node
contraction. Every measured case used 15 samples. `q` is the number of child
messages; `n` is the number of input cores. See [`results.csv`](results.csv)
for the full precision and sample count for every row.

| Inputs `n` | Child messages `q` | `chi` | Cartesian reference | Sequential prototype | Production dispatch | Reference / production |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 3 | 2 | 32.371 µs [32.160, 32.638] | 6.952 µs [6.932, 6.975] | 5.171 µs [5.131, 5.226] | 6.26x |
| 2 | 3 | 4 | 8.154 ms [8.123, 8.195] | 102.981 µs [102.781, 103.206] | 73.284 µs [72.989, 73.690] | 111.3x |
| 2 | 3 | 8 | 2.071 s [2.063, 2.082] | 2.220 ms [2.210, 2.232] | 1.860 ms [1.852, 1.870] | 1,113.5x |
| 3 | 2 | 2 | 62.515 µs [62.350, 62.687] | 12.548 µs [12.511, 12.586] | 6.151 µs [6.134, 6.167] | 10.16x |
| 3 | 2 | 4 | 30.999 ms [30.935, 31.069] | 872.650 µs [870.597, 875.000] | 145.395 µs [144.997, 145.817] | 213.2x |
| 3 | 2 | 8 | estimate: 15.872 s | 156.615 ms [156.351, 156.885] | 6.972 ms [6.911, 7.075] | estimate: 2,277x |

The three-input production path grows about `47.96x` from `chi = 4` to `8`
(approximately `chi^5.58`). The prototype grew `179.5x` (approximately
`chi^7.49`) on the same pair. The fixed-order leading operation count is
`O(d chi^6)`, which predicts `64x`; finite-size and cache effects can move a
measured ratio around that count. The prototype allocated a coordinate vector
for each output. The production kernel reuses coordinate buffers, and its
lower measured ratio indicates that those allocations contributed to the
prototype's excess growth. This comparison does not isolate allocation cost
from the other implementation and cache differences.

The earlier `16.318 s` value for the old three-input `chi = 8` fallback is an
**estimate**, not a measured time. It scaled an earlier `chi = 4` mean of
`31.872 ms` by `512`. The paired production run again skipped the old `chi = 8`
case; its measured `chi = 4` mean of `30.999 ms` gives an updated estimate of
`15.872 s`, with scaled endpoints of `15.838–15.907 s`. Those endpoints are
not a confidence interval measured at `chi = 8`. The estimated `2,277x`
speedup also uses the estimated old-path denominator.

## Existing specialization comparison

| `chi` | Existing specialization | Prototype sequential | Production sequential forced | Production sequential / specialization |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 258.5 ns [257.3, 259.7] | 2.977 µs [2.970, 2.985] | 2.339 µs [2.333, 2.346] | 9.05x |
| 4 | 1.383 µs [1.376, 1.391] | 18.254 µs [18.220, 18.287] | 12.220 µs [12.198, 12.244] | 8.83x |
| 8 | 15.791 µs [15.746, 15.840] | 179.347 µs [179.045, 179.633] | 138.415 µs [138.159, 138.702] | 8.77x |

## Cost and workspace

Let `n` be the number of inputs, `q` the number of child messages, `d` the
product of the local physical dimensions, and `chi` a uniform bond dimension.
The old Cartesian path visits `O(d chi^(n(q+1)))` combinations at a non-root
node and `O(d chi^(nq))` at the root.

For the implemented sequential order, a non-root node costs `O(d chi^(q+1))`
when `n = 1`, or `O(d chi^(2 + q(n−1)))` when `n ≥ 2` and `q ≥ 1`. With no
children, it costs `O(d chi^n)` for `n ≥ 2`. At the root, the costs are
`O(d chi^q)` for `n = 1`, `O(d chi^(1 + q(n−1)))` for `n ≥ 2` and `q ≥ 1`,
and `O(d)` for `q = 0`. These formulas describe this contraction order; they
are not lower bounds over all orders. A different order can change both the
exponent and workspace.

For `d = 2`, the two-input/three-child and three-input/two-child cases peak at
`4 chi^4` and `2 chi^5 + 2 chi^4` simultaneously live intermediate scalar
elements. At `chi = 8`, these are 16,384 `f64` values (128 KiB) and 73,728
`f64` values (576 KiB). They exclude copied cores, retained child messages,
the output, and axis metadata. The existing two-input/two-child specialization
uses `2 chi^3` temporary values (8 KiB at `chi = 8`); production sequential
uses `4 chi^3` (16 KiB) for that shape.

The full measurement setup and run conditions are in
[`protocol.md`](protocol.md); the concise result index is
[`README.md`](README.md).
