# Tree-RSI sketch scaling (#1753)

Related: [#1753](https://github.com/tensor4all/tensor4all-rs/issues/1753) (decides [#1158](https://github.com/tensor4all/tensor4all-rs/issues/1158) step 2).

## Environment

- **CPU Host**: `EVO-X2` (`evo2`), Slurm partition `bench` (exclusive node allocation, `cpus-per-task=16`)
- **CPU**: AMD RYZEN AI MAX+ 395 w/ Radeon 8060S. Read before/after every Slurm job by an external check script (not committed): `nproc = 16`, `governor = performance`, sysfs `cpufreq/boost = 0`, and `cpu0` `scaling_cur_freq` under a one-core full load `2964340..2979829 kHz` (`2.964..2.980 GHz`). The clock these jobs ran at is that measured `~2.97 GHz`; an earlier revision of this file said "real clock ~2.4 GHz fixed", which no reading supports, and is withdrawn.
- **Unverified (未確認)**: the BIOS CPB switch and the SMT state. Neither is readable from the sysfs files the check script read, and neither was recorded. `nproc = 16` is the CPU count of the job's affinity mask; the cluster inventory lists `evo2` with 32 hardware threads, so 16 is consistent with SMT off or with a 16-CPU allocation, and these records cannot tell which.
- **OS / Kernel**: Ubuntu 24.04.5 LTS, `Linux EVO-X2 7.0.0-44-generic`
- **Toolchain (`evo2`)**: `rustc 1.100.0 (0ef1bc386 2026-11-09)`, `cargo 1.100.0 (3acc79c0c 2026-11-05)`
- **Build target**: release build at the distribution baseline target (`unset RUSTFLAGS`, no `-C target-cpu=native`, no model-specific flags, `CARGO_BUILD_JOBS=4`; clean build Slurm job `43`, temporary instrumented build Slurm job `44`)
- **Library base revision**: `bb277173b37b7443c82460ffde76c3a590081c90` (the measured library had zero changes under `crates/`; the later `phase-timing` feature of this PR is additive and off in the clean build)
- **Measurement window**: `2026-12-12T23:40:03Z..2026-12-13T02:02:09Z` (`2026-12-13 08:40..11:02 JST`)
- **Slurm accounting note**: `sacct` on `evo2` reports `Slurm accounting storage is disabled`; every run was scheduled via `sbatch --partition=bench --cpus-per-task=16` and verified via `squeue`, `scontrol show job`, `SLURM_JOB_ID`-stamped logs (`record=done job_id=...`), and error-free `.err` files (`0` bytes for jobs `47..=56`; cargo-build-only stderr for `45..=46`) under `~/work/treersi-sketch-1753/` on `evo2`.
- **GPU (A100 on primerose)**: **A100: not measured** — primerose `sbatch` is the owner's operation and the measuring worker slot (`evo-w1`) has no route to primerose. No CPU-vs-A100 comparison claim is made.

The benchmark source is [`benchmarks/rust/benchmark_treersi_sketch.rs`](../rust/benchmark_treersi_sketch.rs), catalogued in [`benchmarks/README.md`](../README.md#tree-rsi-sketch-scaling-1753).

## Workload and Sketch Width `k`

- Hadamard product of two independent deterministic random 28-site `d = 2` chains rooted at node `27`, with bond dimensions tapered to `min(chi_max, 2^cut, 2^(28 - cut))`.
- Sketch width per `crates/tensor4all-treersi/src/plan.rs`: `k = ceil(chi_max / d) + oversampling` with `d = 2` and `oversampling = 5`:
  - `chi_max = 256` -> `k = 133` (19 sketched edges, 8 exact edges, 12 full-rank sketched edges)
  - `chi_max = 512` -> `k = 261` (18 sketched edges, 9 exact edges, 10 full-rank sketched edges)
  - `chi_max = 1024` -> `k = 517` (17 sketched edges, 10 exact edges, 8 full-rank sketched edges)
  - `chi_max = 2048` -> `k = 1029` (16 sketched edges, 11 exact edges, 6 full-rank sketched edges)
  - `chi_max = 4096` -> `k = 2053` (15 sketched edges, 12 exact edges, 4 full-rank sketched edges, including 3 full-size `8192 x 4106` interior sketched edges)

## Reproducibility status

| What | Regenerable from this tree? | How |
|---|---|---|
| Clean Total RSI, Edge Sketch, Edge Row-ID | yes | default build of `benchmark_treersi_sketch` (`record=rsi_total`, `record=edge_components`) |
| Sketch (s, %), `to_probe`, `diag_probe`, Row-ID (s, %), All Dense Contractions, the `chi_max = 4096` phase table | yes, **from the committed `treersi-phase-timing` feature** | `--features treersi-phase-timing` build (`record=rsi_phases`), tabulated by `benchmarks/rust/treersi_sketch_tables.py` |
| The instrumented numbers printed below (jobs 44/46/48/50/52/55/56) | **no (再測不能 from this tree)** | they came from an uncommitted checkout (`~/work/treersi-sketch-1753/repo-inst` on `evo2`) whose timers also split row ID into `rrlu`/`trsm` inside `tensor4all-core`; the committed feature has no `rrlu`/`trsm` split |
| Host, CPU, `nproc`, governor, boost, SMT, sampled `scaling_cur_freq`, rustc, commit, command | yes, on every record | printed by the harness itself |
| Exact sbatch scripts and command lines of jobs 43–56 | **reconstructed only** | [`jobs-43-56-reconstructed.md`](../rust/benchmark_treersi_sketch/slurm/jobs-43-56-reconstructed.md); the committed scripts for new runs are [`cell.sbatch`](../rust/benchmark_treersi_sketch/slurm/cell.sbatch) and [`remeasure-decisive.sh`](../rust/benchmark_treersi_sketch/slurm/remeasure-decisive.sh) |

**Not yet re-measured.** The cells that decide condition (a) — `chi_max = 4096`, `f64` 1t (7.31%), `f64` 16t (4.32%), `c64` 1t (7.77%), `c64` 16t (3.71%) — are single runs (`--reps 1`, and `--warmup 0` for every instrumented one and for the clean `c64` ones). They must be re-measured on `evo2` with `remeasure-decisive.sh` (`--warmup 1 --reps 3`, clean and phase builds) and this table replaced by the output of `treersi_sketch_tables.py`. The worker slot that made this revision (`evo-w6`, on `evo`) has no route to the `evo2` Slurm partition, so no new `evo2` number is in this file.

## CPU Matrix (`evo2`, first measurement; `cpu0` `scaling_cur_freq` read `2.964..2.980 GHz`)

> **Provenance (first measurement)**: The **Clean** columns (`Clean Total RSI`, `Edge Sketch`, `Edge Row-ID`) were measured on the unmodified library at `bb277173b37b` using the committed harness `benchmark_treersi_sketch`. The **Instrumented** phase-breakdown columns (`Inst Total RSI`, `Sketch`, `to_probe`, `diag_probe`, `Serial Row-ID`, `All Dense Contractions`) were measured on a separate measurement-only instrumented checkout (`~/work/treersi-sketch-1753/repo-inst` on `evo2`) with disjoint `Instant` + `AtomicU64` timers inside `tensor4all-treersi` and `tensor4all-core`; that checkout is never committed, and its internal phase breakdown (including the `rrlu`/`trsm` split) is not reproducible from the committed tree. The committed, additive `phase-timing` feature (`--features treersi-phase-timing`) produces the same columns without that split, but has not yet been run on `evo2`. Clean vs. instrumented total RSI wall times agree within `-1.01%..+1.60%` across all 20 cells.
>
> Rep counts: `chi = 256..1024` clean `warmup=1, reps=3` (job `45`), inst `warmup=1, reps=2` (job `46`); `chi = 2048 f64` clean `warmup=1, reps=2` (job `47`), inst `warmup=1, reps=1` (job `48`); `chi = 2048 c64` clean `warmup=1, reps=1` (job `49`), inst `warmup=0, reps=1` (job `50`); `chi = 4096 f64` clean `warmup=1, reps=1` (job `51`), inst `warmup=0, reps=1` (job `52`); `chi = 4096 c64` clean `warmup=0, reps=1` (jobs `53`, `54`), inst `warmup=0, reps=1` (jobs `55`, `56`).

| dtype | threads | `chi_max` | `k` | Clean Job ID | Inst Job ID | Clean Total RSI (s) | Inst Total RSI (s) | Overhead | Sketch (s) | **Sketch (%)** | `to_probe` (s) | `diag_probe` (s) | Serial Row-ID (s) | **Row-ID (%)** | All Dense Contractions (%) | Edge Sketch (s) | Edge Row-ID (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `f64` | 1 | 256 | 133 | 45 | 46 | 0.5528 | 0.5500 | -0.51% | 0.1072 | **19.48%** | 0.0404 | 0.0233 | 0.1508 | **27.41%** | 60.47% | 0.000473 | 0.011470 |
| `f64` | 1 | 512 | 261 | 45 | 46 | 2.4356 | 2.4321 | -0.14% | 0.4007 | **16.47%** | 0.1749 | 0.0776 | 0.8310 | **34.17%** | 55.05% | 0.003525 | 0.075703 |
| `f64` | 1 | 1024 | 517 | 45 | 46 | 11.2248 | 11.2564 | +0.28% | 1.5900 | **14.13%** | 0.8152 | 0.2723 | 4.7840 | **42.50%** | 50.07% | 0.026581 | 0.538727 |
| `f64` | 1 | 2048 | 1029 | 47 | 48 | 70.9779 | 70.5431 | -0.61% | 6.8196 | **9.67%** | 4.2897 | 0.8986 | 41.3266 | **58.58%** | 37.08% | 0.202689 | 6.250446 |
| `f64` | 1 | 4096 | 2053 | 51 | 52 | 413.5578 | 414.5151 | +0.23% | 30.2910 | **7.31%** | 21.7587 | 3.0765 | 282.1040 | **68.06%** | 29.66% | 1.639413 | 58.033303 |
| `f64` | 16 | 256 | 133 | 45 | 46 | 0.5263 | 0.5254 | -0.17% | 0.1027 | **19.55%** | 0.0322 | 0.0267 | 0.1548 | **29.46%** | 57.24% | 0.000096 | 0.011879 |
| `f64` | 16 | 512 | 261 | 45 | 46 | 2.1228 | 2.1247 | +0.09% | 0.3524 | **16.59%** | 0.1181 | 0.0843 | 0.8190 | **38.55%** | 49.75% | 0.000636 | 0.074457 |
| `f64` | 16 | 1024 | 517 | 45 | 46 | 9.1346 | 9.1283 | -0.07% | 1.1845 | **12.98%** | 0.4082 | 0.2706 | 4.6573 | **51.02%** | 40.01% | 0.003309 | 0.516907 |
| `f64` | 16 | 2048 | 1029 | 47 | 48 | 57.2915 | 56.7117 | -1.01% | 4.1706 | **7.35%** | 1.6410 | 0.8851 | 40.5841 | **71.56%** | 23.19% | 0.024390 | 6.153673 |
| `f64` | 16 | 4096 | 2053 | 51 | 52 | 331.3321 | 331.0245 | -0.09% | 14.3116 | **4.32%** | 5.9625 | 2.8607 | 276.3013 | **83.47%** | 13.89% | 0.141215 | 57.531804 |
| `c64` | 1 | 256 | 133 | 45 | 46 | 1.3010 | 1.3005 | -0.04% | 0.1886 | **14.50%** | 0.0823 | 0.0280 | 0.5278 | **40.58%** | 50.22% | 0.001683 | 0.039996 |
| `c64` | 1 | 512 | 261 | 45 | 46 | 6.5271 | 6.5365 | +0.14% | 0.7956 | **12.17%** | 0.4267 | 0.1028 | 3.2217 | **49.29%** | 44.25% | 0.013259 | 0.292629 |
| `c64` | 1 | 1024 | 517 | 45 | 46 | 36.0446 | 36.1064 | +0.17% | 3.7457 | **10.37%** | 2.4363 | 0.3682 | 20.1535 | **55.82%** | 40.00% | 0.098333 | 2.245024 |
| `c64` | 1 | 2048 | 1029 | 49 | 50 | 205.6796 | 207.1283 | +0.70% | 17.8961 | **8.64%** | 13.3657 | 1.3453 | 127.4298 | **61.52%** | 35.86% | 0.786389 | 18.314990 |
| `c64` | 1 | 4096 | 2053 | 53 | 55 | 1134.5239 | 1148.5331 | +1.23% | 89.1900 | **7.77%** | 75.1328 | 4.1909 | 738.9151 | **64.34%** | 34.28% | 6.585143 | 149.192042 |
| `c64` | 16 | 256 | 133 | 45 | 46 | 0.6832 | 0.6894 | +0.91% | 0.1155 | **16.75%** | 0.0504 | 0.0131 | 0.2732 | **39.63%** | 44.98% | 0.000340 | 0.039860 |
| `c64` | 16 | 512 | 261 | 45 | 46 | 3.0285 | 3.0771 | +1.60% | 0.3968 | **12.90%** | 0.1785 | 0.0494 | 1.6088 | **52.28%** | 35.65% | 0.001462 | 0.286355 |
| `c64` | 16 | 1024 | 517 | 45 | 46 | 15.6900 | 15.8859 | +1.25% | 1.4919 | **9.39%** | 0.7344 | 0.1801 | 10.4508 | **65.79%** | 26.03% | 0.009543 | 2.199611 |
| `c64` | 16 | 2048 | 1029 | 49 | 50 | 98.7581 | 99.6936 | +0.95% | 5.5692 | **5.59%** | 3.0464 | 0.5707 | 78.9485 | **79.19%** | 16.34% | 0.068814 | 17.971460 |
| `c64` | 16 | 4096 | 2053 | 54 | 56 | 527.2592 | 528.0529 | +0.15% | 19.5694 | **3.71%** | 11.4069 | 2.1727 | 447.3818 | **84.72%** | 12.80% | 0.534485 | 144.270888 |

*Notes*:
- `Sketch` is the full `sketch_environments` phase (`contract_axis_to_probe` + `contract_axis_diag_probe` + `Scaled::new` normalization/cloning).
- `All Dense Contractions` sums `sketch + exact + candidate + local_matmul` (i.e., every dense GEMM/einsum contraction stage across the whole RSI run).
- `Edge Sketch` and `Edge Row-ID` are the clean standalone single-edge primitive timings (`to_probe_s + diag_probe_s` and `matrix_luci_row_interpolation_owned_on_session`) emitted by `benchmark_treersi_sketch` at full interior shape `(d * chi_max) x (d * k)`. In this first measurement `diag_probe_s` also contained building the two tensor views and the readback of the result; the current harness times the einsum alone (`diag_probe_einsum_s`) and the readback separately (`diag_probe_readback_s`).
- "Serial Row-ID" means the row interpolation of each local matrix: its pivot search is sequential, but its dense kernels run on the cell's `threads`-thread session, which is why it still shrinks slightly with 16 threads.

### Detailed Disjoint Phase Breakdown at `chi_max = 4096` (`k = 2053`)

| dtype | threads | Inst Job ID | Total (s) | Setup (s) | Sketch (s, %) | `to_probe` (GEMM) (s) | `diag_probe` (`perm`/`check`/`einsum`) (s) | Exact (s) | Candidate (s) | Local MatMul (s) | Hadamard (s) | Serial Row-ID (s, %) [`rrlu`/`trsm`] | Gather (s) | Publish (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `f64` | 1 | 52 | 414.52 | 4.28 | 30.29 (7.31%) | 21.76 (21.03) | 3.08 (1.32 / 1.46 / 0.29) | 4.82 | 44.12 | 43.71 | 2.36 | 282.10 (68.06%) [274.10 / 7.50] | 2.21 | 0.39 |
| `f64` | 16 | 52 | 331.02 | 3.48 | 14.31 (4.32%) | 5.96 (5.22) | 2.86 (1.34 / 1.46 / 0.06) | 2.96 | 14.87 | 13.85 | 2.33 | 276.30 (83.47%) [271.67 / 4.12] | 2.26 | 0.40 |
| `c64` | 1 | 55 | 1148.53 | 6.94 | 89.19 (7.77%) | 75.13 (73.88) | 4.19 (1.63 / 1.96 / 0.60) | 12.68 | 139.89 | 151.94 | 4.20 | 738.92 (64.34%) [714.53 / 22.45] | 3.62 | 0.70 |
| `c64` | 16 | 56 | 528.05 | 5.88 | 19.57 (3.71%) | 11.41 (10.14) | 2.17 (1.21 / 0.49 / 0.48) | 3.13 | 24.98 | 19.89 | 2.77 | 447.38 (84.72%) [438.17 / 8.49] | 3.27 | 0.69 |

## GPU Matrix (A100 on primerose)

**A100: not measured** — primerose `sbatch` is the owner's operation and the measuring worker slot (`evo-w1`) has no route to primerose. The harness supports `--features cuda --backend cuda` (compile-checked locally with `cargo check --features cuda` and `cargo clippy --features cuda --no-deps -- -D warnings`), splitting `contract_axis_to_probe` and `contract_axis_diag_probe` into `upload_cuda` (H2D), `Session::einsum` + `cuda.synchronize()` (kernel), and `download` (D2H) using host timers bracketed by `cuda.synchronize()`; the split needs no library change (the only change under `crates/` is the additive `phase-timing` feature). Both CUDA records also carry the GPU driver and clocks (`gpu_*`, from `nvidia-smi`) and the sampled host `scaling_cur_freq`.

## Decision Rule Evaluation (#1158 Step 2)

Owner-accepted rule: implement #1158 step 2 **only if both** hold:
- **(a)** at `chi_max = 4096` on CPU, the sketch is **>= 50%** of total RSI time:
  - Measured on `evo2`: **7.31%** (`f64`, 1t), **4.32%** (`f64`, 16t), **7.77%** (`c64`, 1t), **3.71%** (`c64`, 16t) — **NOT MET** (all cells are single-digit %; serial row-ID takes `64.34%–84.72%`, and even all dense contractions combined are `12.80%–34.28%`).
- **(b)** on the GPU path, transfers are **>= 50%** of GPU sketch time:
  - **A100: not measured** (primerose `sbatch` is the owner's operation).

**Recommendation**: Because the rule is a conjunction ("only if (a) and (b)") and condition (a) fails decisively across every `chi_max = 4096` CPU cell (`3.71%–7.77% << 50%`), **#1158 stops after step 1** (do not implement step 2). This rests on the single-run first measurement above; it stays provisional until the four decisive cells are re-measured with `--warmup 1 --reps 3` (see [Reproducibility status](#reproducibility-status)). With every first-measurement sketch share below 8% against a 50% threshold, a reversal would need a more than sixfold error, so the re-measurement is expected to confirm it, but that is not yet shown.

## `evo2` Clock Checks (Before and After Every Job)

Read by the external check script (not committed): `nproc = 16`, `cpus_allowed = 0-15`, `governor = performance`, sysfs `boost = 0`, and one-core-full-load `cpu0` `scaling_cur_freq` (3 samples per check). BIOS CPB and SMT state were not read (未確認). The current harness records these values itself on every record, sampling `scaling_cur_freq` of every allowed CPU while the record's runs execute.

```text
job=45 label=before utc=2026-12-12T23:40:03Z nproc=16 gov=performance boost=0 freq_khz=2966940,2964340,2967101
job=45 label=after  utc=2026-12-12T23:46:31Z nproc=16 gov=performance boost=0 freq_khz=2970151,2972675,2970937
job=46 label=before utc=2026-12-12T23:46:36Z nproc=16 gov=performance boost=0 freq_khz=2968789,2972392,2968537
job=46 label=after  utc=2026-12-12T23:51:09Z nproc=16 gov=performance boost=0 freq_khz=2972875,2970264,2971656
job=47 label=before utc=2026-12-12T23:51:11Z nproc=16 gov=performance boost=0 freq_khz=2970543,2971805,2970533
job=47 label=after  utc=2026-12-12T23:58:17Z nproc=16 gov=performance boost=0 freq_khz=2977181,2976123,2979254
job=48 label=before utc=2026-12-12T23:58:19Z nproc=16 gov=performance boost=0 freq_khz=2978258,2975806,2979268
job=48 label=after  utc=2026-12-13T00:02:37Z nproc=16 gov=performance boost=0 freq_khz=2975256,2975095,2975072
job=49 label=before utc=2026-12-13T00:02:39Z nproc=16 gov=performance boost=0 freq_khz=2976222,2977308,2974784
job=49 label=after  utc=2026-12-13T00:14:08Z nproc=16 gov=performance boost=0 freq_khz=2976142,2977967,2978098
job=50 label=before utc=2026-12-13T00:14:10Z nproc=16 gov=performance boost=0 freq_khz=2978782,2977668,2977505
job=50 label=after  utc=2026-12-13T00:19:22Z nproc=16 gov=performance boost=0 freq_khz=2979365,2977902,2979297
job=51 label=before utc=2026-12-13T00:19:24Z nproc=16 gov=performance boost=0 freq_khz=2979829,2979608,2978930
job=51 label=after  utc=2026-12-13T00:48:18Z nproc=16 gov=performance boost=0 freq_khz=2974756,2974154,2974878
job=52 label=before utc=2026-12-13T00:48:20Z nproc=16 gov=performance boost=0 freq_khz=2975179,2974537,2975211
job=52 label=after  utc=2026-12-13T01:00:52Z nproc=16 gov=performance boost=0 freq_khz=2975473,2976408,2977581
job=53 label=before utc=2026-12-13T01:00:54Z nproc=16 gov=performance boost=0 freq_khz=2976312,2976508,2977104
job=53 label=after  utc=2026-12-13T01:22:33Z nproc=16 gov=performance boost=0 freq_khz=2976631,2976899,2975970
job=54 label=before utc=2026-12-13T01:22:35Z nproc=16 gov=performance boost=0 freq_khz=2973129,2975552,2975315
job=54 label=after  utc=2026-12-13T01:33:55Z nproc=16 gov=performance boost=0 freq_khz=2978012,2978123,2978885
job=55 label=before utc=2026-12-13T01:33:57Z nproc=16 gov=performance boost=0 freq_khz=2978712,2975084,2976569
job=55 label=after  utc=2026-12-13T01:53:13Z nproc=16 gov=performance boost=0 freq_khz=2977153,2977911,2975700
job=56 label=before utc=2026-12-13T01:53:14Z nproc=16 gov=performance boost=0 freq_khz=2976028,2977176,2977289
job=56 label=after  utc=2026-12-13T02:02:09Z nproc=16 gov=performance boost=0 freq_khz=2977310,2975927,2977933
```
