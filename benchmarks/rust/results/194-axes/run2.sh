#!/bin/bash
# tensor4all-meta#194: axes and split again, with 100 probes before the first stopping test (30 missed the tolerance for some seeds) and one thread per part of a split.
# The last two runs repeat the largest sizes with another seed, for the errors only.
set -u
cd /root/projects/tensor4all-rust/p-fermi-routes-scratch/method-c/axes
export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PART_THREADS=1 SRC_MIN_PROBES=100 OPERATOR_TOL=1e-6 SRC_INCREMENT=30
u() { SRC_SEED=${7:-0} ai-run measure --mem $5 --report $1.report.json -- timeout 3000 ./bfs-axes2 unpatched $2 $3 $4 1e-4 axes:3e-5+3e-5,split:3e-5+3e-5 $6 > $1.json 2> $1.err; echo "$1 exit=$?"; }
u p100-q3-R6 q3 6 0.4 4G 1,8; u p100-q3-R7 q3 7 0.2 6G 1,8; u p100-s1-R11 s1 11 0.0125 6G 1,8; u p100-s1-R12 s1 12 0.00625 10G 1,8
u p100-q3-R8 q3 8 0.1 10G 1,8; u p100-s1-R13 s1 13 0.003125 14G 1,8
u seed1-q3-R8 q3 8 0.1 10G 8 1; u seed1-s1-R13 s1 13 0.003125 14G 8 1
