#!/bin/bash
# tensor4all-meta#194: the unpatched transform one axis at a time, and with the output in 2^dims parts. 2D s1, then simple cubic (q3); last, clean R = 6 runs of Method C in 3D.
# joint = the previous baseline (relative tolerances); total = joint with the absolute budgets of axes and split.
set -u
cd /root/projects/tensor4all-rust/p-fermi-routes-scratch/method-c/axes
export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
u() { OPERATOR_TOL=1e-6 SRC_INCREMENT=30 ai-run measure --mem $6 --report $1.report.json -- timeout 3000 ./bfs-axes unpatched $2 $3 $4 1e-4 $5 1,8 > $1.json 2> $1.err; echo "$1 exit=$?"; }
c() { local G="$5+j+u+b0.5+s32@3e-4"; LEVEL0=certified JOIN_SHARE=0.5 MEASURE=0 ai-run measure --mem 6G --report $1.report.json -- ../matched/bfs-3d roundtrip $2 $3 $4 1e-4 32 8 $G $G cheap quad+f > $1.json 2> $1.err; echo "$1 exit=$?"; }
N=axes:3e-5+3e-5,split:3e-5+3e-5
A=1e-5+1e-5,total:3e-5+3e-5,$N
u s1-R11 s1 11 0.0125 $A 6G; u s1-R12 s1 12 0.00625 $A 10G; u s1-R13 s1 13 0.003125 $A 14G
u q3-R6 q3 6 0.4 1e-5+1e-5,$N 8G; u q3-R7 q3 7 0.2 $N 8G
c c3-R6-64 q3 6 0.4 64; c c3-R6-256 q3 6 0.4 256
u q3-R8 q3 8 0.1 $N 14G
