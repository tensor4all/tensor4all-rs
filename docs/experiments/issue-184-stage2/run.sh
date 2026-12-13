#!/bin/bash
set -u
BIN=target/release/examples/benchmark_fermi_lanes
FIX=${FIXTURE:?R12 fixture from benchmark_fermi_lanes prepare DIR 12 0.01}
D=${OUT:-target/issue-184-stage2}
ENVS="RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HDF5_USE_FILE_LOCKING=FALSE"
run() { # name lanes mode [split]
  local name=$1; shift
  ai-run measure --mem 8G --report $D/$name-report.json --label "184-pool $name" -- \
    env $ENVS $BIN bench $FIX $1 $2 $D/$name.sig ${3:-} > $D/$name.jsonl 2> $D/$name.log
  echo "$name exit=$? $(grep -o '"verdict": *"[A-Z]*"' $D/$name-report.json)"
}
run leaf-l1 1 frontend-leaf
run leaf-l4 4 frontend-leaf
run full-split2-l1 1 full 2
run full-split2-l4 4 full 2
run full-none-l1 1 full
run full-none-l4 4 full
