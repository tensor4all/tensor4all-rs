#!/usr/bin/env bash
# One benchmark_treersi_sketch measurement job (tensor4all-rs#1753).
#
#   sbatch --partition=bench --cpus-per-task=16 --exclusive \
#     benchmarks/rust/benchmark_treersi_sketch/slurm/cell.sbatch BUILD [HARNESS ARGS...]
#
# BUILD is `clean` (default features: the production wall time) or `phases`
# (`--features treersi-phase-timing`: the phase attribution of the same runs).
# Each build has its own target directory, so the two never rebuild each other.
# Run from the repository root of the commit under test. Records go to
# $T4A_BENCH_OUT (default ~/work/treersi-sketch-1753) as job-<id>-<build>.log;
# every record carries host, CPU model, nproc, governor, boost, SMT state,
# the sampled scaling_cur_freq, rustc, commit and the exact command line.
#SBATCH --job-name=treersi-sketch-1753
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
set -euo pipefail

build="${1:?usage: cell.sbatch clean|phases [harness args...]}"
shift
case "$build" in
  clean) features=() ;;
  phases) features=(--features treersi-phase-timing) ;;
  *) echo "unknown build $build (expected clean or phases)" >&2; exit 2 ;;
esac

repo="${SLURM_SUBMIT_DIR:-$PWD}"
out="${T4A_BENCH_OUT:-$HOME/work/treersi-sketch-1753}"
mkdir -p "$out"
cd "$repo"
if [[ ! -f Cargo.toml || ! -f benchmarks/rust/benchmark_treersi_sketch.rs ]]; then
  echo "submit from the tensor4all-rs repository root (got $repo)" >&2
  exit 2
fi

# Distribution baseline target: no target-cpu=native, no model-specific flags.
unset RUSTFLAGS
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
export CARGO_TARGET_DIR="${T4A_BENCH_TARGET:-$out/target}-$build"

cargo build --release --locked -p tensor4all-benchmarks "${features[@]}" \
  --example benchmark_treersi_sketch

"$CARGO_TARGET_DIR/release/examples/benchmark_treersi_sketch" "$@" \
  --output "$out/job-${SLURM_JOB_ID:-local}-$build.log"
echo "record=done job_id=${SLURM_JOB_ID:-local} build=$build"
