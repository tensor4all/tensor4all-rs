#!/usr/bin/env bash
# Submit the re-measurement of the cells that decide #1158 step 2
# (condition (a): chi_max = 4096, f64/c64, 1 thread and all 16 cores), each in a
# clean and a phase-timing build, with --warmup 1 --reps 3.
#
#   benchmarks/rust/benchmark_treersi_sketch/slurm/remeasure-decisive.sh
#
# Run from the repository root on the measuring host (evo2, partition `bench`).
# Afterwards:
#   python3 benchmarks/rust/treersi_sketch_tables.py \
#     ~/work/treersi-sketch-1753/job-*-clean.log ~/work/treersi-sketch-1753/job-*-phases.log
set -euo pipefail

script="$(dirname "$0")/cell.sbatch"
# cell.sbatch builds in SLURM_SUBMIT_DIR, so submit from the repository root.
if [[ ! -f Cargo.toml || ! -f benchmarks/rust/benchmark_treersi_sketch.rs ]]; then
  echo "run from the tensor4all-rs repository root" >&2
  exit 2
fi
partition="${T4A_BENCH_PARTITION:-bench}"
cpus="${T4A_BENCH_CPUS:-16}"

for build in clean phases; do
  for dtype in f64 c64; do
    for threads in 1 all; do
      sbatch --partition="$partition" --cpus-per-task="$cpus" --exclusive \
        "$script" "$build" --chis 4096 --dtypes "$dtype" --threads "$threads" \
        --warmup 1 --reps 3
    done
  done
done
