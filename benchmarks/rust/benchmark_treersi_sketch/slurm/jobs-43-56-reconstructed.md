# `evo2` jobs 43–56 of the first #1753 measurement (reconstructed)

**Reconstructed, not the original files.** The sbatch scripts and the exact
harness command lines of Slurm jobs 43–56 were not committed and are not
reachable from this repository; they stay in `~/work/treersi-sketch-1753/` on
`evo2`. The rows below are rebuilt from the metadata recorded in
`benchmarks/results/2026-12-13-treersi-sketch-1753.md` (job ids, build ids,
warmup/rep counts, cells). Flags that the results do not state (for example
the order of `--chis` or whether `--threads 1,all` or `1,16` was written) are
the reconstruction's choice and may differ from what ran. The harness of that
time printed no environment fields, so the clocks of those jobs come only from
the external before/after checks quoted in the results file.

Every job ran `sbatch --partition=bench --cpus-per-task=16` on `evo2` at base
`bb277173b37b7443c82460ffde76c3a590081c90` with the harness of PR head
`e9d741e68566e634de612cf066b3b94fc24c6f78`.

| job | build | reconstructed harness arguments |
|---:|---|---|
| 43 | clean (`repo-clean`) | `cargo build --release -p tensor4all-benchmarks --example benchmark_treersi_sketch` |
| 44 | instrumented (`repo-inst`, uncommitted timers in `tensor4all-treersi` and `tensor4all-core`) | same build in the instrumented checkout |
| 45 | clean | `--chis 256,512,1024 --dtypes f64,c64 --threads 1,all --warmup 1 --reps 3` |
| 46 | instrumented | `--chis 256,512,1024 --dtypes f64,c64 --threads 1,all --warmup 1 --reps 2` |
| 47 | clean | `--chis 2048 --dtypes f64 --threads 1,all --warmup 1 --reps 2` |
| 48 | instrumented | `--chis 2048 --dtypes f64 --threads 1,all --warmup 1 --reps 1` |
| 49 | clean | `--chis 2048 --dtypes c64 --threads 1,all --warmup 1 --reps 1` |
| 50 | instrumented | `--chis 2048 --dtypes c64 --threads 1,all --warmup 0 --reps 1` |
| 51 | clean | `--chis 4096 --dtypes f64 --threads 1,all --warmup 1 --reps 1` |
| 52 | instrumented | `--chis 4096 --dtypes f64 --threads 1,all --warmup 0 --reps 1` |
| 53 | clean | `--chis 4096 --dtypes c64 --threads 1 --warmup 0 --reps 1` |
| 54 | clean | `--chis 4096 --dtypes c64 --threads all --warmup 0 --reps 1` |
| 55 | instrumented | `--chis 4096 --dtypes c64 --threads 1 --warmup 0 --reps 1` |
| 56 | instrumented | `--chis 4096 --dtypes c64 --threads all --warmup 0 --reps 1` |

The instrumented build of jobs 44/46/48/50/52/55/56 is not the committed
`treersi-phase-timing` feature: its timers also split the row ID into
`rrlu`/`trsm` inside `tensor4all-core`, which the committed feature does not.
Its numbers cannot be regenerated from this tree. The committed replacement is
`cell.sbatch phases ...`; `remeasure-decisive.sh` submits the cells that decide
#1158 step 2 with `--warmup 1 --reps 3` in both builds.
