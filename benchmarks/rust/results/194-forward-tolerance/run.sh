#!/bin/bash
# tensor4all-meta#194: forward at 1e-5 against 1e-4, inverse unchanged (3e-4, 50% floor, 1/N, no split at height 0, cap 155).
# Every run transforms one x twice and inverts three r inputs: 1e-4; 1e-5 on the r patches of 1e-4; 1e-5 on its own r patches.
set -u
cd /root/projects/tensor4all-rust/p-fermi-routes-scratch/method-c/fwdtol
export LEVEL0=certified RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JOIN_SHARE=0.5
run() { ai-run measure --mem $3 --report R$1.report.json -- ./bfs-tight roundtrip s1 $1 $2 1e-4 8 8 32@1e-5 155+j+u+b0.5+s32@3e-4 cheap quad+f > R$1.json 2> R$1.err; echo "R$1 exit=$?"; }
run 11 0.0125 8G; run 12 0.00625 12G; run 13 0.003125 14G
