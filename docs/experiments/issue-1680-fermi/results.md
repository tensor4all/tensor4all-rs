# Fermi-surface lane validation results (#1680)

The [Fermi-surface validation protocol](protocol.md) was run on the same AMD
Ryzen 9 6900HX host (x86-64 Linux under WSL2) inside an isolated measurement cgroup on CPUs
8–15 with `CpuEngine::serial()` lanes and single-threaded BLAS/Rayon environment
variables. Both fixtures were reconstructed independently from `G(kx, ky) = 1 /
(i * pi * T + 2 * cos(kx) + 2 * cos(ky))` on `[0, 2*pi)^2` and fingerprinted in
[source-sha256.txt](source-sha256.txt):

- `R=12, T=0.01`: 7,288 Chebyshev patches merged to 272 patches,
  `norm = 23016.63551362233`, 500-point sampled relative RMS error
  `2.530e-5 <= 1e-4`, `bond_range = [6, 16]`, `depth_range = [2, 7]`.
- `R=14, T=0.003`: 26,560 Chebyshev patches merged to 660 patches,
  `norm = 183608.64447115638`, 500-point sampled relative RMS error
  `2.562e-5 <= 1e-4`, `bond_range = [6, 16]`, `depth_range = [2, 8]`.

All reported runs are single observations (`n = 1` per configuration), so they
do not establish confidence intervals.

## Front-end path verification (`output_depth = 0`, `--mem 8G`)

For both fixtures, `patched_fourier_transform_on_lanes` (`frontend-leaf`) and
direct `schedule_merge_refine_certified_product_on_lanes` (`product-leaf`) at
1 lane produced identical `MergeRefineReport` fields and byte-identical tensor
and projector signatures (`sha256` prefix `32461c37a81e` for `R=12`,
`ecfd7ab13060` for `R=14`), confirming the front end selected the certified 1D
product path.

Adding 1/2/4/8-lane `frontend-leaf` measurements (`--mem 8G`, all `CLEAN`,
bitwise identical signatures and reports across all lane counts within each
fixture) isolates level-0 scaling on the reconstructed Fermi-surface patches:

| Case | Lanes | QFT (s) | Wall (s) | vs 1 lane | Peak mem (GiB) | Peak anon (GiB) | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `R=12` (`product-leaf`) | 1 | 61.245 | 65.64 | — | 0.746 | 0.360 | [r12-product-leaf-report.json](r12-product-leaf-report.json) |
| `R=12` (`frontend-leaf`) | 1 | 61.042 | 65.29 | 1.000 | 0.792 | 0.452 | [r12-frontend-leaf-report.json](r12-frontend-leaf-report.json) |
| `R=12` (`frontend-leaf`) | 2 | 34.112 | 38.63 | 0.559 | 0.819 | 0.436 | [r12-frontend-leaf-l2-report.json](r12-frontend-leaf-l2-report.json) |
| `R=12` (`frontend-leaf`) | 4 | 20.455 | 24.78 | 0.335 | 0.958 | 0.639 | [r12-frontend-leaf-l4-report.json](r12-frontend-leaf-l4-report.json) |
| `R=12` (`frontend-leaf`) | 8 | 14.405 | 18.73 | 0.236 | 1.209 | 0.848 | [r12-frontend-leaf-l8-report.json](r12-frontend-leaf-l8-report.json) |
| `R=14` (`product-leaf`) | 1 | 242.939 | 255.56 | — | 2.285 | 1.421 | [r14-product-leaf-report.json](r14-product-leaf-report.json) |
| `R=14` (`frontend-leaf`) | 1 | 243.169 | 256.01 | 1.000 | 2.297 | 1.198 | [r14-frontend-leaf-report.json](r14-frontend-leaf-report.json) |
| `R=14` (`frontend-leaf`) | 2 | 132.552 | 145.99 | 0.545 | 2.414 | 1.329 | [r14-frontend-leaf-l2-report.json](r14-frontend-leaf-l2-report.json) |
| `R=14` (`frontend-leaf`) | 4 | 80.260 | 93.01 | 0.330 | 2.634 | 1.533 | [r14-frontend-leaf-l4-report.json](r14-frontend-leaf-l4-report.json) |
| `R=14` (`frontend-leaf`) | 8 | 57.649 | 70.20 | 0.237 | 2.832 | 1.628 | [r14-frontend-leaf-l8-report.json](r14-frontend-leaf-l8-report.json) |

## Full adaptive schedule (`--mem 8G` predeclared configuration)

### `R=12, T=0.01`

All four lane counts completed `CLEAN` within the 8 GiB limit, with bitwise
identical output signatures (`sha256` prefix `03054c9d78c6`) and identical
`MergeRefineReport` (`applied_operator_count = 272`, `additions = 799`,
`projections = 3324`, `compressions = 799`, `term_count = 1`,
`max_bond_dim = 318`, `max_transient_bond_dim = 736`,
`error_bound = 2.1596255823007304 <= 2.3016635513622328`):

| Lanes | QFT (s) | Wall (s) | vs 1 lane | Peak mem (GiB) | Peak anon (GiB) | Report |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 476.921 | 481.05 | 1.000 | 2.923 | 2.870 | [r12-full-l1-report.json](r12-full-l1-report.json) |
| 2 | 448.538 | 452.64 | 0.940 | 3.168 | 3.118 | [r12-full-l2-report.json](r12-full-l2-report.json) |
| 4 | 436.199 | 440.53 | 0.915 | 3.294 | 3.244 | [r12-full-l4-report.json](r12-full-l4-report.json) |
| 8 | 430.405 | 434.72 | 0.902 | 3.592 | 3.562 | [r12-full-l8-report.json](r12-full-l8-report.json) |

Level-0 parallelization cuts the leaf stage by 46.6 s (`61.042 s -> 14.405 s`),
accounting for essentially all of the end-to-end savings (`476.921 s -> 430.405 s`,
`-46.516 s`). The remaining ~416 s (87% of 1-lane runtime) is spent in serial
merge-refine levels 1–12.

### `R=14, T=0.003` (`--mem 8G` failure)

Under the predeclared 8 GiB process limit, even the 1-lane full schedule hit the
memory limit during the serial merge-refine stage and was killed by the kernel:

- 1 lane (`--mem 8G`): `exit = 137`, `wall = 511.96 s`,
  `mem_peak = 8.000 GiB` (`anon = 7.935 GiB`), `oom_kills = 1`,
  `verdict = CONTAMINATED` ([r14-full-l1-report.json](r14-full-l1-report.json)).

## Separate configuration: `R=14, T=0.003` full 1-lane under `--mem 15G`

To determine the actual memory requirement and runtime of the full `R=14`
schedule within the host's 15.5 GiB available memory budget, 1-lane was run as a
separate configuration under `--mem 15G`:

- 1 lane (`--mem 15G`): `CLEAN`, `qft_seconds = 5602.834 s`, `wall = 5615.02 s`,
  `mem_peak = 12.491 GiB` (`anon = 12.333 GiB`),
  `applied_operator_count = 660`, `additions = 1907`, `projections = 8168`,
  `compressions = 1907`, `term_count = 1`, `max_bond_dim = 323`,
  `max_transient_bond_dim = 1409`,
  `error_bound = 16.825433395767526 <= 18.360864447115638`
  ([r14-full-mem15g-l1-report.json](r14-full-mem15g-l1-report.json)).

Here level 0 (`243.169 s`) accounts for 4.3% of the 1-lane full runtime; levels
1–14 account for ~95.7% (~5360 s) and drive the 12.49 GiB peak memory. Full
2-, 4-, and 8-lane runs for `R=14` under `--mem 15G` were not executed (~90 min
each).

## Isometric Level-0 follow-up

The subsequent Isometric zip-up + Fit measurements are recorded separately in
[isometric-follow-up.md](isometric-follow-up.md). They use a later isolated
prototype with `SqrtEdgesWithRetry`, `output_split_depth = 2`, an MPO cap of
100, and the level-wide Stage 2 sibling-pair pool. That Stage 2 pool is a
separate follow-up to #1689, so its full-schedule timings are context for the
Level-0 study and must not be attributed to this PR's Level-0-only parallelism.
