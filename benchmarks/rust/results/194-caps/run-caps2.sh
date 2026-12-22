#!/bin/bash
# tensor4all-meta#194: forward caps starting at 64, then the box-level parallel merges.
set -u
cd /root/projects/tensor4all-rust/p-fermi-routes-scratch/method-c/level0
W=/root/projects/tensor4all-rust/tensor4all-rs-method-c
export LEVEL0=certified RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JOIN_SHARE=0.5
fwd() { ai-run measure --mem 14G --report fwd$1-$3$4.report.json -- ./$5 method-c s1 $1 $2 1e-4 8 8 $3 cheap quad+f > fwd$1-$3$4.json 2> fwd$1-$3$4.err; echo "fwd$1-$3$4 exit=$?"; }
fwd 11 0.0125 64 "" bfs-cap; fwd 12 0.00625 64 "" bfs-cap; fwd 12 0.00625 91 "" bfs-cap; fwd 13 0.003125 128 "" bfs-cap
while pgrep -f "fermi-lanes --example" > /dev/null; do sleep 3; done
if ! git -C $W diff --quiet; then
  cp $W/target/release/examples/benchmark_fourier_scaling bfs-lanes
  X=+j+u+b0.5+s32@3e-4
  ai-run measure --mem 6G --report lanes11.report.json -- ./bfs-lanes roundtrip s1 11 0.0125 1e-4 8 8 32 "64$X,155$X" cheap quad+f > lanes11.json 2> lanes11.err; echo "lanes11 exit=$?"
fi
