# Issue 1983 product error check benchmark

This is the historical baseline measured for issue #1983. The two-input,
degree-three branch contraction was optimized later under issue #2014; see the
[paired follow-up results](../issue-2014-product-error-check/README.md).

## Setup

The Criterion benchmark compares `hadamard_many` with
`hadamard_many_with_error_check` in the same build. Input construction stays
outside the timed operation, and the returned result is black-boxed. It covers
a 16-site chain and 15-node balanced binary trees. Each case uses two `f64`
inputs, physical dimension 2, a maximum output bond of 8, and at most 8 sweeps.
The tree cases use input bond dimensions 2 and 8. The checked path uses 10
probes and a deliberately loose limit so the benchmark measures a passing
check rather than failure handling.

The run used an AMD Ryzen 9 6900HX under WSL2/Hyper-V, pinned to logical CPUs
8–15. Rayon, BLAS, OpenMP, OpenBLAS, and MKL thread counts were set to one.
WSL did not expose a frequency or boost policy, so this is a host-specific cost
comparison rather than a portable coefficient. The final isolated run was clean:
foreign CPU use was 0.63%, other busy CPUs averaged 0.36, and memory stalls were
0.02%.

## Results

Each row reports Criterion's mean estimate and 95% confidence interval in
milliseconds. The measurement used 15 samples, a 1-second warmup, and a
3-second target measurement time. The ratio compares checked and unchecked
calls from the same library build.

| Topology / input bond | Check | Mean [95% CI] (ms) | Checked / unchecked | Added time |
| --- | --- | ---: | ---: | ---: |
| 16-site chain / 2 | Off | 16.708 [16.654, 16.762] | — | — |
| 16-site chain / 2 | 10 probes | 17.192 [17.106, 17.322] | 1.029x (+2.90%) | +0.484 ms |
| 15-node binary tree / 2 | Off | 12.073 [11.782, 12.409] | — | — |
| 15-node binary tree / 2 | 10 probes | 12.348 [12.308, 12.390] | 1.023x (+2.27%) | +0.275 ms |
| 15-node binary tree / 8 | Off | 4.698 [4.685, 4.709] | — | — |
| 15-node binary tree / 8 | 10 probes | 1307.588 [1296.879, 1319.643] | 278.35x (+27,735%) | +1302.890 ms |

The rank-2 tree confidence intervals overlap, so its small measured difference
does not establish an overhead at this fixture size. The bond-8 tree shows the
branching cost clearly: at this baseline, the generic Cartesian contraction
is `O(d chi^6)` per degree-three node for two inputs. The later issue #2014 run
measures the shared `O(d chi^4)` branch path. The machine-readable summary is in
[`measurement.json`](measurement.json).
