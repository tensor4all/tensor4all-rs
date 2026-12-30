# Issue #2014 product error check branch contraction

## Setup

The paired Criterion run compares the checked and unchecked product calls at
the baseline and candidate commits. It covers a 16-site chain with input bond
2 and 15-node balanced binary trees with input bonds 2, 4, and 8. Every case
uses two `f64` inputs, physical dimension 2, output bond cap 8, tolerance
`1e-8`, at least 2 and at most 8 sweeps. The checked call uses 10 probes and
relative tolerance `1e6` so it measures a passing check. Input construction is
outside the timed operation.

The baseline algorithm is `88d42f57d569d78524505ad944ded5fd4bb949fc`, with
benchmark instrumentation from `6bc00b9b953f1b212f1a4b02c24708d24f7e38cd`.
The candidate is `46eea5287dc7cb58505e08967d5027729819803a`. Both complete runs
were clean and used the same executable settings, 15 samples, 1-second warmup,
and 3-second target measurement time. The machine was an AMD Ryzen 9 6900HX
under WSL2/Hyper-V, pinned to logical CPUs 8–15. Rayon, BLAS, OpenMP, OpenBLAS,
and MKL thread counts were set to one. Frequency and boost policy are not
exposed by this environment.

## Paired timings

Criterion mean estimates and 95% confidence intervals are in milliseconds.

| Topology / input bond | Check | Baseline mean [95% CI] (ms) | Candidate mean [95% CI] (ms) |
| --- | --- | ---: | ---: |
| 16-site chain / 2 | Off | 16.954 [16.907, 17.024] | 16.634 [16.593, 16.674] |
| 16-site chain / 2 | 10 probes | 17.486 [17.425, 17.569] | 17.281 [17.198, 17.348] |
| 15-node binary tree / 2 | Off | 11.775 [11.697, 11.914] | 11.569 [11.545, 11.596] |
| 15-node binary tree / 2 | 10 probes | 12.415 [12.320, 12.564] | 11.861 [11.821, 11.901] |
| 15-node binary tree / 4 | Off | 15.618 [15.588, 15.661] | 15.456 [15.357, 15.588] |
| 15-node binary tree / 4 | 10 probes | 37.312 [37.197, 37.474] | 16.559 [16.478, 16.662] |
| 15-node binary tree / 8 | Off | 4.7645 [4.7493, 4.7770] | 4.7123 [4.6833, 4.7406] |
| 15-node binary tree / 8 | 10 probes | 1,321.8 [1,320.7, 1,323.1] | 10.096 [10.075, 10.119] |

The published issue #2014 acceptance checks all pass: the bond-8 checked mean
is below 50 ms; checked bond-2 and bond-4 means are below baseline +10%; and
the two chain cases and all unchecked branch cases are below baseline +5%.

## Absolute added check time

Added time is the checked mean minus the unchecked mean for the same input
bond. Endpoint ranges below subtract the corresponding individual 95% CI
endpoints; they are descriptive envelopes, not confidence intervals for the
difference.

| Input bond `chi` | Baseline added time (ms) | Candidate added time (ms) | Candidate endpoint range (ms) | Change in added time from previous `chi` (baseline / candidate, ms) |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0.640 | 0.292 | 0.225–0.356 | — |
| 4 | 21.694 | 1.103 | 0.890–1.305 | +21.054 / +0.811 |
| 8 | 1,317.035 | 5.384 | 5.334–5.436 | +1,295.341 / +4.281 |

The bond-8 unchecked call ends in two sweeps at the rank cap, with 14 saturated
edges; the checked call has the same termination and sweep count. Bond 4 takes
three sweeps and converges. Those different stopping paths make total
checked/unchecked ratios misleading. The absolute added time grows by 0.811 ms
from bond 2 to 4 and 4.281 ms from bond 4 to 8 in the candidate.

The optimized two-input degree-three node path contracts each child message
into its matching core slice before combining the slices. For equal bond
dimension this changes the node work per probe from `O(d chi^6)` to
`O(d chi^4)` and needs `O(chi^3)` reusable transformed-slice storage. Degree
four and other input counts still use the generic Cartesian contraction. At
a non-root node with `n` input cores and `q` children, that loop visits
`d chi^(n(q+1))` output/site/child-combination tuples for uniform bond
dimension `chi`. At `d=2, chi=8`, this is 33,554,432 tuples for a two-input
degree-four node and 268,435,456 for a three-input degree-three node per node
and probe. These are operation counts from the existing loop, not timings.
The current benchmark validates only the two-input, two-child kernel. A
general contraction-order plan for rank-`n` messages needs its own correctness,
workspace, and shape-specific performance validation in the shared checker.

The machine-readable measurements, commit IDs, diagnostics, and CLEAN run
summaries are in [`measurement.json`](measurement.json).
