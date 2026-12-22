#!/bin/bash
# tensor4all-meta#194: the unpatched SRC round trip on s1, for comparison with Method C.
set -u
cd /root/projects/tensor4all-rust/p-fermi-routes-scratch/method-c/unpatched
export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OPERATOR_TOL=1e-6 SRC_INCREMENT=30
run() { ai-run measure --mem $2 --report R$1.report.json -- ./bfs-unpatched unpatched s1 $1 $3 1e-4 '1e-5,1e-5+1e-5' 8,1 > R$1.json 2> R$1.err; echo "R$1 exit=$?"; }
run 11 6G 0.0125
run 12 10G 0.00625
run 13 14G 0.003125
