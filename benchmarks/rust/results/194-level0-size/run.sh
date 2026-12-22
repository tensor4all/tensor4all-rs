#!/bin/bash
# tensor4all-meta#194: Level 0 budgets F times the node budget in Method C's own inverse, cap 64.
set -u
cd /root/projects/tensor4all-rust/p-fermi-routes-scratch/method-c/l0size
export LEVEL0=certified RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JOIN_SHARE=0.5
X=+j+u+b0.5+s32
run() { ai-run measure --mem $3 --report scale$1.report.json -- ./bfs-l0 roundtrip s1 $1 $2 1e-4 8 8 32 "64$X@3e-4,64+l1$X@3e-4,64+l0.5$X@3e-4,64+l1$X@2e-4" cheap quad+f > scale$1.json 2> scale$1.err; echo "R$1 exit=$?"; }
run 11 0.0125 6G; run 12 0.00625 10G; run 13 0.003125 14G
