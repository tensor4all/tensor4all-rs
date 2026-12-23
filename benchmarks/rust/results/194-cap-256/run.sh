#!/bin/bash
# tensor4all-meta#194: the runs of results/194-split-timers with cap 256 instead of 155 (same binary).
set -u
cd /root/projects/tensor4all-rust/p-fermi-routes-scratch/method-c/cap256
export LEVEL0=certified RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JOIN_SHARE=0.5
run() { REPORT_BEFORE_CHECKS=pre$1.json ai-run measure --mem $3 --report R$1.report.json -- ../splittime/bfs-timers roundtrip s1 $1 $2 1e-4 8 8 32 256+j+u+b0.5+s32@3e-4 cheap quad+f > R$1.json 2> R$1.err; echo "R$1 exit=$?"; }
run 11 0.0125 8G; run 12 0.00625 12G; run 13 0.003125 14G
