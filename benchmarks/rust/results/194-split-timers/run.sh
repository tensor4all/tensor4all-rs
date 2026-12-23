#!/bin/bash
# tensor4all-meta#194: where the inverse merges spend their time. Same runs as input A of results/194-forward-tolerance, with timers.
set -u
cd /root/projects/tensor4all-rust/p-fermi-routes-scratch/method-c/splittime
export LEVEL0=certified RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JOIN_SHARE=0.5
run() { REPORT_BEFORE_CHECKS=pre$1.json ai-run measure --mem $3 --report R$1.report.json -- ./bfs-timers roundtrip s1 $1 $2 1e-4 8 8 32 155+j+u+b0.5+s32@3e-4 cheap quad+f > R$1.json 2> R$1.err; echo "R$1 exit=$?"; }
run 11 0.0125 8G; run 12 0.00625 12G; run 13 0.003125 14G
