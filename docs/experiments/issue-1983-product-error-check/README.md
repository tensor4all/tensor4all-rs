# Issue 1983 product error check benchmark

## Setup

The Criterion benchmark compares `hadamard_many` with
`hadamard_many_with_error_check`. Input construction stays outside the timed
operation, and the returned result is black-boxed. The chain has 16 binary
sites; the balanced tree has 15 nodes. Both use two `f64` inputs with bond
dimension 2, a maximum output bond of 8, and at most 8 sweeps. The checked path
uses 10 probes and a deliberately loose limit so the benchmark measures a
passing check rather than failure handling.

The run used an AMD Ryzen 9 6900HX under WSL2/Hyper-V, pinned to logical CPUs
8–15. Rayon, BLAS, OpenMP, OpenBLAS, and MKL thread counts were set to one.
WSL did not expose a frequency or boost policy, so this is a host-specific cost
comparison rather than a portable coefficient. The final isolated run was clean:
foreign CPU use was 0.63%, other busy CPUs averaged 0.17, and memory stalls were
0%.

## Results

Each row reports Criterion's lower bound, central estimate, and upper bound in
milliseconds. The measurement used 15 samples, a 1-second warmup, and a
3-second target measurement time.

| Topology | Check | Lower (ms) | Estimate (ms) | Upper (ms) | Added time | Relative overhead |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 16-site chain | Off | 16.622 | 16.769 | 17.039 | — | — |
| 16-site chain | 10 probes | 17.089 | 17.253 | 17.522 | 0.484 ms | 2.89% |
| 15-node binary tree | Off | 11.506 | 11.544 | 11.568 | — | — |
| 15-node binary tree | 10 probes | 12.135 | 12.157 | 12.186 | 0.613 ms | 5.31% |

The machine-readable summary is in [`measurement.json`](measurement.json).
