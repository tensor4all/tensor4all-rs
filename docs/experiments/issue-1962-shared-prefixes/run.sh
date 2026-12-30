#!/usr/bin/env bash
# The paired run of docs/worklogs/2026-12-30-1962-shared-prefixes.md: builds both revisions, then times them.
# Usage: run.sh <dir> build|time   (<dir>/base/repo and <dir>/cand/repo: clean exports of the two revisions)
# `build` compiles both harnesses from one lock file; `time` writes one complete run to stdout.
set -euo pipefail
dir=$1 mode=$2 here=$(cd "$(dirname "$0")" && pwd)
rounds=10 reps=3

if [ "$mode" = build ]; then
  for side in base cand; do
    mkdir -p "$dir/$side/harness/src"
    cp "$here"/{main,reference}.rs "$dir/$side/harness/src/"
    cp "$here/harness-Cargo.toml" "$dir/$side/harness/Cargo.toml"
    cp "$here/harness-Cargo.lock" "$dir/$side/harness/Cargo.lock"
    (cd "$dir/$side/harness" && cargo build --release --locked --quiet)
  done
  exit
fi

binary() { echo "$dir/$1/harness/target/release/shared_prefixes"; }
busy_ticks() { awk '/^cpu[0-7] /{t += $2+$3+$4+$7+$8+$9} END{print t}' /proc/stat; }
# CPUs busy among cores 0-7 (the L3 group of the pinned cores) over 2 s while nothing of this run is active.
busy() {
  local before
  before=$(busy_ticks)
  sleep 2
  awk -v d=$(($(busy_ticks) - before)) -v hz="$(getconf CLK_TCK)" 'BEGIN{printf "%.2f", d / hz / 2}'
}
cpu() { cat "/sys/devices/system/cpu/$1" 2>/dev/null || echo unknown; }
state() {
  echo "STATE $1 $(date -u +%FT%TZ) load1 $(cut -d' ' -f1 /proc/loadavg) l3_busy_cpus $(busy)" \
    "governor $(cpu cpu0/cpufreq/scaling_governor) boost $(cpu cpufreq/boost) core0_khz $(cpu cpu0/cpufreq/scaling_cur_freq)"
}
timed() { # side threads topologies...
  local side=$1 threads=$2
  shift 2
  RAYON_NUM_THREADS=$threads taskset -c "0-$((threads - 1))" "$(binary "$side")" "$threads" "$reps" "$@"
}

echo "HOST $(LC_ALL=C lscpu | awk -F: '/^Model name/{gsub(/^ +/,"",$2); print $2}') kernel $(uname -r) $(rustc --version)"
for side in base cand; do echo "BINARY $side sha256 $(sha256sum "$(binary "$side")" | cut -d' ' -f1)"; done
sleep 60
for round in $(seq $rounds); do
  order="base cand"
  [ $((round % 2)) = 0 ] && order="cand base"
  for threads in 1 4; do
    for side in $order; do
      state "before $side threads $threads round $round"
      echo "RUN $side threads $threads round $round"
      BATCH_NS=100000 timed "$side" "$threads" comb binary
      BATCH_NS=10000 BATCH_ARMS=flat,flat_wide timed "$side" "$threads" hub
      echo "END load1 $(cut -d' ' -f1 /proc/loadavg)"
    done
  done
done
state "after all"
echo "COMPLETE"
