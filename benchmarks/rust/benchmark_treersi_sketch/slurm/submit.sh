#!/usr/bin/env bash
# Submit the #1753 CPU matrix to the measuring host's Slurm partition: one
# `cell.sbatch` job per table cell and build (clean, then phases), every job
# `--warmup 1 --reps 3`.
#
#   benchmarks/rust/benchmark_treersi_sketch/slurm/submit.sh [decisive|all]
#
# `decisive` (default) submits the four cells that decide #1158 step 2
# (`chi_max = 4096`, f64/c64, 1 thread and all 16 cores); `all` submits those
# first and then the rest of the matrix (`chi_max = 2048`, then 256..1024).
#
# Run from the repository root of a clean checkout of the commit under test on
# the measuring host (`evo2`, partition `bench`). The squeue/sinfo snapshot
# taken here is written to $T4A_BENCH_OUT/submit-<stamp>.squeue and passed to
# every job, which prints it in its `record=job_env` lines.
#
# Environment: T4A_BENCH_PARTITION (default bench), T4A_BENCH_CPUS (default 16),
# T4A_BENCH_OUT (default ~/work/treersi-sketch-1753), T4A_BIOS_CPB (the
# firmware CPB setting of the host as configured by its owner; evo2: Disabled).
# Afterwards:
#   python3 benchmarks/rust/treersi_sketch_tables.py $T4A_BENCH_OUT/job-<ids>-*.log
set -euo pipefail

scope="${1:-decisive}"
case "$scope" in
  decisive | all) ;;
  *) echo "usage: submit.sh [decisive|all]" >&2; exit 2 ;;
esac
script="$(dirname "$0")/cell.sbatch"
# cell.sbatch builds in SLURM_SUBMIT_DIR, so submit from the repository root.
if [[ ! -f Cargo.toml || ! -f benchmarks/rust/benchmark_treersi_sketch.rs ]]; then
  echo "run from the tensor4all-rs repository root" >&2
  exit 2
fi
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
  echo "refusing to submit from a checkout with uncommitted changes" >&2
  exit 2
fi
partition="${T4A_BENCH_PARTITION:-bench}"
cpus="${T4A_BENCH_CPUS:-16}"
out="${T4A_BENCH_OUT:-$HOME/work/treersi-sketch-1753}"
mkdir -p "$out"

stamp="$(TZ=Asia/Tokyo date '+%Y%m%dT%H%M%S%z')"
snapshot="$out/submit-$stamp.squeue"
{
  echo "submitted_at=$(TZ=Asia/Tokyo date '+%Y-%m-%dT%H:%M:%S%:z') commit=$(git rev-parse HEAD)"
  sinfo -p "$partition" -o '%P %a %D %T %N'
  squeue -p "$partition" -o '%i %j %T %M %R'
} > "$snapshot"
# One line for the records: node state and the jobs already in the partition.
node_state="$(sinfo -h -p "$partition" -o '%T' | sort -u | paste -sd/)"
queued="$(squeue -h -p "$partition" -o '%i:%T' | paste -sd,)"
export T4A_SUBMIT_SQUEUE="at=$stamp node=${node_state:-unknown} jobs=${queued:-none} file=$(basename "$snapshot")"
export T4A_BIOS_CPB="${T4A_BIOS_CPB:-unknown}"
cat "$snapshot"

cells=()
for dtype in f64 c64; do
  for threads in 1 all; do
    cells+=("4096 $dtype $threads")
  done
done
if [[ "$scope" == all ]]; then
  for chi in 2048 1024 512 256; do
    for dtype in f64 c64; do
      for threads in 1 all; do
        cells+=("$chi $dtype $threads")
      done
    done
  done
fi

for cell in "${cells[@]}"; do
  read -r chi dtype threads <<< "$cell"
  for build in clean phases; do
    extra=()
    # The standalone edge primitives are tabulated from the clean build only.
    [[ "$build" == phases ]] && extra=(--skip-components)
    sbatch --parsable --partition="$partition" --cpus-per-task="$cpus" --exclusive \
      --export=ALL --job-name="treersi-1753-$chi-$dtype-$threads-$build" \
      --output="$out/%x-%j.out" --error="$out/%x-%j.err" \
      "$script" "$build" --chis "$chi" --dtypes "$dtype" --threads "$threads" \
      --warmup 1 --reps 3 "${extra[@]}" |
      sed "s/^/submitted job=/; s/\$/ cell=$chi-$dtype-$threads build=$build/"
  done
done
