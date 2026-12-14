# Tree-RSI sketch scaling (#1753)

Related: [#1753](https://github.com/tensor4all/tensor4all-rs/issues/1753) (decides [#1158](https://github.com/tensor4all/tensor4all-rs/issues/1158) step 2).

Every number in this file comes from the committed tree at
`1499f6f608557e846485b2e2924eac435508fa8d`: the harness
[`benchmarks/rust/benchmark_treersi_sketch.rs`](../rust/benchmark_treersi_sketch.rs)
in its default build (clean columns) and with `--features treersi-phase-timing`
(phase columns), submitted through the committed
[`cell.sbatch`](../rust/benchmark_treersi_sketch/slurm/cell.sbatch) /
[`submit.sh`](../rust/benchmark_treersi_sketch/slurm/submit.sh), and tabulated by
[`treersi_sketch_tables.py`](../rust/treersi_sketch_tables.py). The tables
below are that script's output, unedited.

## Reproduce

On `evo2`, from the repository root of a clean checkout of the commit above:

```bash
T4A_BIOS_CPB=Disabled benchmarks/rust/benchmark_treersi_sketch/slurm/submit.sh all
python3 benchmarks/rust/treersi_sketch_tables.py ~/work/treersi-sketch-1753/job-{66..105}-*.log
```

The interim tables below were generated verbatim from the eight completed jobs
(`job-{66..73}-*.log`, all four decisive `chi_max = 4096` cells), committed
together with `submit-20261213T175324+0900.squeue` under
[`raw/2026-12-13-treersi-sketch-1753/`](raw/2026-12-13-treersi-sketch-1753/):

```bash
python3 benchmarks/rust/treersi_sketch_tables.py
```

`submit.sh all` submits one exclusive `bench`-partition job per cell and build
(`--cpus-per-task=16 --exclusive`, `--warmup 1 --reps 3`; the phase build adds
`--skip-components`). The raw record files for the tabulated cells (Slurm jobs
`66`–`73`) and the `squeue` snapshot taken at submit are committed in
[`benchmarks/results/raw/2026-12-13-treersi-sketch-1753/`](raw/2026-12-13-treersi-sketch-1753/).

## Environment

- **Host**: `EVO-X2` (`evo2`), Slurm partition `bench`, one node, exclusive allocation of its 16 CPUs.
- **CPU**: AMD RYZEN AI MAX+ 395 w/ Radeon 8060S. **BIOS CPB = Disabled** (the host owner's firmware setting; it is not readable from sysfs, and `/dev/cpu/*/msr` is root-only, so `cell.sbatch` states it from `T4A_BIOS_CPB` rather than reading it; sysfs `cpufreq/boost` is not used to judge boost). **SMT off**: `smt/control = notsupported`, `smt/active = 0`, `lscpu` 1 thread per core, `nproc = 16` = all 16 cores. `cpuinfo_max_freq = 3000000 kHz`, driver `amd-pstate-epp`, governor `performance`.
- **Clock, measured**: `scaling_cur_freq` of the job's first CPU (`cpu0`), read three times while a busy loop holds that CPU, at job start and at job end: `2960816..2981469 kHz` (`2.96..2.98 GHz`) over jobs `66`–`73`. The per-tick busiest-core `scaling_cur_freq`, sampled every 250 ms over the allowed CPUs while the harness ran: `2870353..3019712 kHz`. Per-job values are in the metadata table below. An earlier revision of this file said "~2.4 GHz fixed"; no reading supports it and it is withdrawn.
- **OS / Kernel**: Ubuntu 24.04, `Linux EVO-X2 7.0.0-44-generic`
- **Toolchain**: `rustc 1.100.0 (0ef1bc386 2026-11-09)` (recorded on every row)
- **Build**: `cargo build --release --locked`, distribution baseline target (`unset RUSTFLAGS`, no `-C target-cpu=native`), `CARGO_BUILD_JOBS=4`, separate target directories for the clean and phase builds.
- **Queue**: at submit (`2026-12-13T17:53:24+09:00`) the `bench` partition was `idle` with no job queued or running; jobs `66`–`105` run back to back, one at a time.
- **Measurement window**: `2026-12-13T17:53:30+09:00..2026-12-13T23:43:15+09:00` (jobs `66`–`73`)
- **GPU (A100 on primerose)**: **not measured** — primerose `sbatch` is the owner's operation and no measuring slot has a route to it. No CPU-vs-A100 claim is made.

## Removed rows

Every row of the previous revision of this file is removed: its phase columns
came from an uncommitted instrumented checkout that the committed tree cannot
reproduce, and its decisive `chi_max = 4096` cells were single runs. The tables
below replace all of them with the measurement above.

**Interim revision.** Only the cells whose records exist are tabulated: all four decisive `chi_max = 4096` cells — `f64` (1 and 16 threads, jobs `66`–`69`) and `c64` (1 and 16 threads, jobs `70`–`73`). Every `chi_max = 256..2048` cell (jobs `74`–`105`) is running or queued on `evo2` from the same commit and the same scripts; they are added when their records exist. No number for them is given here.

## Workload and Sketch Width `k`

- Hadamard product of two independent deterministic random 28-site `d = 2` chains rooted at node `27`, with bond dimensions tapered to `min(chi_max, 2^cut, 2^(28 - cut))`.
- Sketch width per `crates/tensor4all-treersi/src/plan.rs`: `k = ceil(chi_max / d) + oversampling` with `d = 2` and `oversampling = 5`:
  - `chi_max = 256` -> `k = 133` (19 sketched edges, 8 exact edges, 12 full-rank sketched edges)
  - `chi_max = 512` -> `k = 261` (18 sketched edges, 9 exact edges, 10 full-rank sketched edges)
  - `chi_max = 1024` -> `k = 517` (17 sketched edges, 10 exact edges, 8 full-rank sketched edges)
  - `chi_max = 2048` -> `k = 1029` (16 sketched edges, 11 exact edges, 6 full-rank sketched edges)
  - `chi_max = 4096` -> `k = 2053` (15 sketched edges, 12 exact edges, 4 full-rank sketched edges, including 3 full-size `8192 x 4106` interior sketched edges)

## CPU Matrix (`evo2`)

| dtype | threads | `chi_max` | `k` | reps (clean/inst) | Clean Total RSI (s, median (min..max)) | Inst Total RSI (s) | Overhead | Sketch (s) | **Sketch (%)** (min..max) | `to_probe` (s) | `diag_probe` (s) | Row-ID (s) | **Row-ID (%)** | All Dense Contractions (%) | Edge Sketch (s) | Edge Row-ID (s) | busiest-core kHz (clean) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `f64` | 1 | 4096 | 2053 | 3/3 | 411.9128 (410.8732..412.7930) | 409.1741 (409.0906..409.4832) | -0.66% | 30.1102 | **7.36%** (7.35..7.36) | 21.5881 | 3.1344 | 276.9908 | **67.65%** | 29.94 | 1.648850 | 57.955485 | 2953075..3011272 |
| `f64` | 16 | 4096 | 2053 | 3/3 | 331.5282 (331.3609..331.9508) | 329.4100 (329.2421..329.9313) | -0.64% | 14.2940 | **4.34%** (4.34..4.34) | 5.9459 | 2.9373 | 274.4047 | **83.27%** | 14.02 | 0.140775 | 55.957582 | 2881188..3015418 |
| `c64` | 1 | 4096 | 2053 | 3/3 | 1125.4032 (1123.6278..1131.1297) | 1136.1026 (1135.9436..1137.7512) | +0.95% | 89.2802 | **7.85%** (7.85..7.86) | 75.2635 | 4.2903 | 723.8592 | **63.72%** | 34.76 | 6.592253 | 150.404652 | 2971128..3013605 |
| `c64` | 16 | 4096 | 2053 | 3/3 | 529.2918 (528.3179..529.5429) | 529.4413 (527.7228..530.6421) | +0.03% | 19.7806 | **3.74%** (3.74..3.79) | 11.6108 | 2.3111 | 446.1042 | **84.40%** | 13.03 | 0.536257 | 146.988149 | 2917714..3012784 |

*Columns*:
- `Clean Total RSI` is the default build's end-to-end `hadamard_many_with_rng_in` wall time, median (min..max) of 3 runs after 1 warmup. `Inst Total RSI` is the same in the `treersi-phase-timing` build; `Overhead` compares the two medians.
- `Sketch` is the `sketch_environments` phase (`contract_axis_to_probe` + `contract_axis_diag_probe` + normalization), `Row-ID` the rank-decision row interpolation. Both shares are of the phase build's run, median (min..max) over the 3 runs. Row ID's pivot search is sequential, but its dense kernels run on the cell's `threads`-thread session.
- `All Dense Contractions` sums `sketch + exact + candidate + local_matmul`.
- `Edge Sketch` / `Edge Row-ID` are the clean build's standalone single-edge primitives at the full interior shape `(d * chi_max) x (d * k)` (`to_probe` GEMM + `diag_probe` einsum; readback excluded).
- `busiest-core kHz` is the range of the per-tick maximum `scaling_cur_freq` over the allowed CPUs, sampled every 250 ms while the clean runs executed.

### Phase breakdown at `chi_max = 4096` (`k = 2053`, phase build, medians of 3 runs)

| dtype | threads | Total (s) | Setup (s) | Sketch (s) | `to_probe` (s) | `diag_probe` (s) | Exact (s) | Candidate (s) | Local MatMul (s) | Hadamard (s) | Row-ID (s) | Gather (s) | Publish (s) | Unattributed (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `f64` | 1 | 409.17 | 4.43 | 30.11 | 21.59 | 3.13 | 4.83 | 43.94 | 43.69 | 2.31 | 276.99 | 2.26 | 0.40 | 0.40 |
| `f64` | 16 | 329.41 | 3.48 | 14.29 | 5.95 | 2.94 | 2.99 | 15.05 | 13.81 | 2.32 | 274.40 | 2.27 | 0.40 | 0.44 |
| `c64` | 1 | 1136.10 | 7.35 | 89.28 | 75.26 | 4.29 | 12.68 | 141.68 | 151.30 | 4.23 | 723.86 | 3.68 | 0.69 | 1.68 |
| `c64` | 16 | 529.44 | 6.14 | 19.78 | 11.61 | 2.31 | 3.40 | 25.99 | 19.80 | 2.92 | 446.10 | 3.32 | 0.70 | 0.91 |

## Per-row metadata

One line per cell and build. Start/end bracket the harness process (after the
build); the one-core-load clock is `scaling_cur_freq` of the job's first CPU
read three times while a busy loop holds that CPU, at job start and at job end.

| dtype | threads | `chi_max` | build | job | start (Asia/Tokyo) | end (Asia/Tokyo) | host | `nproc` | governor | BIOS CPB | SMT | one-core-load kHz start | one-core-load kHz end | busiest-core kHz during runs (min/median/max) | warmup/reps | rustc | commit | squeue at submit | command |
|---|---:|---:|---|---:|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `f64` | 1 | 4096 | clean | 66 | 2026-12-13T17:53:30+09:00 | 2026-12-13T18:25:02+09:00 | `EVO-X2` | 16 | performance | Disabled | `notsupported` | cpu0:2980303,2979336,2979844 | cpu0:2980827,2980744,2980800 | 2953075/2981022/3011272 | 1/3 | `rustc 1.100.0 (0ef1bc386 2026-11-09)` | `1499f6f60855` | `at=20261213T175324+0900 node=idle jobs=none file=submit-20261213T175324+0900.squeue` | `~/work/treersi-sketch-1753/target-clean/release/examples/benchmark_treersi_sketch --chis 4096 --dtypes f64 --threads 1 --warmup 1 --reps 3 --output ~/work/treersi-sketch-1753/job-66-clean.log --append` |
| `f64` | 1 | 4096 | phases | 67 | 2026-12-13T18:25:09+09:00 | 2026-12-13T18:52:31+09:00 | `EVO-X2` | 16 | performance | Disabled | `notsupported` | cpu0:2981434,2978724,2980006 | cpu0:2978825,2979240,2979317 | 2969185/2981515/3008501 | 1/3 | `rustc 1.100.0 (0ef1bc386 2026-11-09)` | `1499f6f60855` | `at=20261213T175324+0900 node=idle jobs=none file=submit-20261213T175324+0900.squeue` | `~/work/treersi-sketch-1753/target-phases/release/examples/benchmark_treersi_sketch --chis 4096 --dtypes f64 --threads 1 --warmup 1 --reps 3 --skip-components --output ~/work/treersi-sketch-1753/job-67-phases.log --append` |
| `f64` | 16 | 4096 | clean | 68 | 2026-12-13T18:52:34+09:00 | 2026-12-13T19:18:33+09:00 | `EVO-X2` | 16 | performance | Disabled | `notsupported` | cpu0:2981462,2980971,2979706 | cpu0:2978433,2977359,2980353 | 2881188/2980310/3015418 | 1/3 | `rustc 1.100.0 (0ef1bc386 2026-11-09)` | `1499f6f60855` | `at=20261213T175324+0900 node=idle jobs=none file=submit-20261213T175324+0900.squeue` | `~/work/treersi-sketch-1753/target-clean/release/examples/benchmark_treersi_sketch --chis 4096 --dtypes f64 --threads all --warmup 1 --reps 3 --output ~/work/treersi-sketch-1753/job-68-clean.log --append` |
| `f64` | 16 | 4096 | phases | 69 | 2026-12-13T19:18:36+09:00 | 2026-12-13T19:40:39+09:00 | `EVO-X2` | 16 | performance | Disabled | `notsupported` | cpu0:2979368,2978418,2980694 | cpu0:2975465,2960816,2974573 | 2870353/2976585/3016734 | 1/3 | `rustc 1.100.0 (0ef1bc386 2026-11-09)` | `1499f6f60855` | `at=20261213T175324+0900 node=idle jobs=none file=submit-20261213T175324+0900.squeue` | `~/work/treersi-sketch-1753/target-phases/release/examples/benchmark_treersi_sketch --chis 4096 --dtypes f64 --threads all --warmup 1 --reps 3 --skip-components --output ~/work/treersi-sketch-1753/job-69-phases.log --append` |
| `c64` | 1 | 4096 | clean | 70 | 2026-12-13T19:40:42+09:00 | 2026-12-13T21:06:28+09:00 | `EVO-X2` | 16 | performance | Disabled | `notsupported` | cpu0:2973847,2974254,2975863 | cpu0:2979332,2977769,2981070 | 2971128/2981315/3013605 | 1/3 | `rustc 1.100.0 (0ef1bc386 2026-11-09)` | `1499f6f60855` | `at=20261213T175324+0900 node=idle jobs=none file=submit-20261213T175324+0900.squeue` | `~/work/treersi-sketch-1753/target-clean/release/examples/benchmark_treersi_sketch --chis 4096 --dtypes c64 --threads 1 --warmup 1 --reps 3 --output ~/work/treersi-sketch-1753/job-70-clean.log --append` |
| `c64` | 1 | 4096 | phases | 71 | 2026-12-13T21:06:31+09:00 | 2026-12-13T22:22:26+09:00 | `EVO-X2` | 16 | performance | Disabled | `notsupported` | cpu0:2976726,2979853,2979966 | cpu0:2981068,2978546,2976771 | 2970756/2981481/3011022 | 1/3 | `rustc 1.100.0 (0ef1bc386 2026-11-09)` | `1499f6f60855` | `at=20261213T175324+0900 node=idle jobs=none file=submit-20261213T175324+0900.squeue` | `~/work/treersi-sketch-1753/target-phases/release/examples/benchmark_treersi_sketch --chis 4096 --dtypes c64 --threads 1 --warmup 1 --reps 3 --skip-components --output ~/work/treersi-sketch-1753/job-71-phases.log --append` |
| `c64` | 16 | 4096 | clean | 72 | 2026-12-13T22:22:29+09:00 | 2026-12-13T23:07:47+09:00 | `EVO-X2` | 16 | performance | Disabled | `notsupported` | cpu0:2978417,2979856,2977734 | cpu0:2981469,2979812,2980560 | 2917714/2979122/3012784 | 1/3 | `rustc 1.100.0 (0ef1bc386 2026-11-09)` | `1499f6f60855` | `at=20261213T175324+0900 node=idle jobs=none file=submit-20261213T175324+0900.squeue` | `~/work/treersi-sketch-1753/target-clean/release/examples/benchmark_treersi_sketch --chis 4096 --dtypes c64 --threads all --warmup 1 --reps 3 --output ~/work/treersi-sketch-1753/job-72-clean.log --append` |
| `c64` | 16 | 4096 | phases | 73 | 2026-12-13T23:07:50+09:00 | 2026-12-13T23:43:15+09:00 | `EVO-X2` | 16 | performance | Disabled | `notsupported` | cpu0:2980155,2980053,2978523 | cpu0:2980052,2981177,2980435 | 2888679/2980639/3019712 | 1/3 | `rustc 1.100.0 (0ef1bc386 2026-11-09)` | `1499f6f60855` | `at=20261213T175324+0900 node=idle jobs=none file=submit-20261213T175324+0900.squeue` | `~/work/treersi-sketch-1753/target-phases/release/examples/benchmark_treersi_sketch --chis 4096 --dtypes c64 --threads all --warmup 1 --reps 3 --skip-components --output ~/work/treersi-sketch-1753/job-73-phases.log --append` |

## Decision Rule Evaluation (#1158 Step 2)

Owner-accepted rule: implement #1158 step 2 **only if both** hold:
- **(a)** at `chi_max = 4096` on CPU, the sketch is **>= 50%** of total RSI time:
  - `f64`: sketch is **7.36%** (1 thread) and **4.34%** (16 threads) of total RSI (phase build, median of 3); Row-ID is 67.65% / 83.27%. **Not met.**
  - `c64`: sketch is **7.85%** (1 thread) and **3.74%** (16 threads) of total RSI (phase build, median of 3); Row-ID is 63.72% / 84.40%. **Not met.**
- **(b)** on the GPU path, transfers are **>= 50%** of GPU sketch time:
  - **A100: not measured** (primerose `sbatch` is the owner's operation).

**Recommendation**: (a) fails on all four decisive `chi_max = 4096` cells (`f64` and `c64`, 1 and 16 threads), with sketch share at most 7.85% (below 50% by a factor of at least 6.3); Row-ID, not the sketch, dominates (63.72%–84.40%). (b) is not measured. Check (a) is complete, and because the rule requires both (a) and (b), #1158 step 2 is not implemented.
