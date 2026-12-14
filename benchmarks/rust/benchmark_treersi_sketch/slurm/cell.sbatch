#!/usr/bin/env bash
# One benchmark_treersi_sketch measurement job (tensor4all-rs#1753).
#
#   sbatch --partition=bench --cpus-per-task=16 --exclusive \
#     benchmarks/rust/benchmark_treersi_sketch/slurm/cell.sbatch BUILD [HARNESS ARGS...]
#
# Normally submitted by `submit.sh`, one job per table cell and build, so the
# job's wall clock and clock checks belong to exactly one table row.
#
# BUILD is `clean` (default features: the production wall time) or `phases`
# (`--features treersi-phase-timing`: the phase attribution of the same runs).
# Each build has its own target directory, so the two never rebuild each other.
# Submit from the repository root of a clean checkout of the commit under test;
# a checkout with uncommitted changes to tracked files is refused.
#
# Records go to $T4A_BENCH_OUT (default ~/work/treersi-sketch-1753) as
# job-<id>-<build>.log, in this order:
#   record=job_env phase=start   (written by this script)
#   record=config / rsi_total / rsi_phases / edge_components   (the harness)
#   record=job_env phase=end     (written by this script)
# `job_env` carries the Asia/Tokyo wall clock with offset, host, nproc,
# governor, the BIOS CPB state, SMT state, `scaling_cur_freq` of the busy CPU
# under a one-core full load, rustc, commit, the exact harness command line and
# the squeue snapshot taken by submit.sh at submit time.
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
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
  echo "refusing to measure a checkout with uncommitted changes" >&2
  git status --short --untracked-files=no >&2
  exit 2
fi

export PATH="$HOME/.cargo/bin:$PATH"
# Distribution baseline target: no target-cpu=native, no model-specific flags.
unset RUSTFLAGS
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
export CARGO_TARGET_DIR="${T4A_BENCH_TARGET:-$out/target}-$build"

cargo build --release --locked -p tensor4all-benchmarks "${features[@]}" \
  --example benchmark_treersi_sketch

bin="$CARGO_TARGET_DIR/release/examples/benchmark_treersi_sketch"
log="$out/job-${SLURM_JOB_ID:-local}-$build.log"
cmd=("$bin" "$@" --output "$log" --append)
: > "$log"

# Quotes a record value the way the harness does (whitespace, `"` or `=`).
q() {
  local v="$1"
  if [[ -z "$v" ]]; then
    printf '""'
  elif [[ "$v" =~ [[:space:]\"=] ]]; then
    v="${v//\\/\\\\}"
    v="${v//\"/\\\"}"
    printf '"%s"' "$v"
  else
    printf '%s' "$v"
  fi
}

sysfs() { cat "$1" 2>/dev/null || echo unavailable; }

# scaling_cur_freq of the first allowed CPU while a busy loop holds that CPU:
# the clock a one-thread run executes at. Three readings, 0.2 s apart.
one_core_load_khz() {
  local cpu
  cpu="$(grep Cpus_allowed_list /proc/self/status | awk '{print $2}' | cut -d, -f1 | cut -d- -f1)"
  taskset -c "$cpu" bash -c 'end=$((SECONDS + 2)); while (( SECONDS < end )); do :; done' &
  local pid=$! readings=()
  sleep 0.5
  for _ in 1 2 3; do
    readings+=("$(sysfs "/sys/devices/system/cpu/cpu$cpu/cpufreq/scaling_cur_freq")")
    sleep 0.2
  done
  wait "$pid" || true
  local IFS=,
  printf 'cpu%s:%s' "$cpu" "${readings[*]}"
}

job_env() {
  local phase="$1"
  local cpu0=/sys/devices/system/cpu/cpu0/cpufreq
  local line
  line="record=job_env phase=$phase job_id=${SLURM_JOB_ID:-local} build=$build"
  line+=" wall_clock=$(TZ=Asia/Tokyo date '+%Y-%m-%dT%H:%M:%S%:z')"
  line+=" host=$(q "$(hostname)") nproc=$(nproc)"
  line+=" cpus_allowed=$(grep Cpus_allowed_list /proc/self/status | awk '{print $2}')"
  line+=" governor=$(q "$(sysfs "$cpu0/scaling_governor")")"
  line+=" scaling_driver=$(q "$(sysfs "$cpu0/scaling_driver")")"
  line+=" cpuinfo_max_khz=$(q "$(sysfs "$cpu0/cpuinfo_max_freq")")"
  # Core performance boost is a firmware switch; sysfs `cpufreq/boost` does not
  # reflect it on this host, so the configured state is stated, not read.
  line+=" bios_cpb=$(q "${T4A_BIOS_CPB:-unknown}")"
  line+=" smt_control=$(q "$(sysfs /sys/devices/system/cpu/smt/control)")"
  line+=" smt_active=$(q "$(sysfs /sys/devices/system/cpu/smt/active)")"
  line+=" loadavg=$(q "$(cut -d' ' -f1-3 /proc/loadavg)")"
  line+=" one_core_load_khz=$(one_core_load_khz)"
  line+=" rustc=$(q "$(rustc -V)")"
  line+=" commit=$(git rev-parse HEAD)"
  line+=" submit_squeue=$(q "${T4A_SUBMIT_SQUEUE:-unrecorded}")"
  line+=" command=$(q "${cmd[*]}")"
  echo "$line" | tee -a "$log"
}

job_env start
"${cmd[@]}"
job_env end
echo "record=done job_id=${SLURM_JOB_ID:-local} build=$build log=$log"
