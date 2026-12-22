#!/bin/bash
# tensor4all-meta#194: matched-error partners of run.sh: F = 0.5 at a tighter, the 1/N budget at a looser tolerance.
set -u
cd /root/projects/tensor4all-rust/p-fermi-routes-scratch/method-c/l0size
export LEVEL0=certified RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JOIN_SHARE=0.5
X=+j+u+b0.5+s32
run() { ai-run measure --mem $3 --report match$1.report.json -- ./bfs-l0 roundtrip s1 $1 $2 1e-4 8 8 32 "64+l0.5$X@2e-4,64$X@4.5e-4" cheap quad+f > match$1.json 2> match$1.err; echo "R$1 exit=$?"; }
run 11 0.0125 6G; run 12 0.00625 10G; run 13 0.003125 14G
