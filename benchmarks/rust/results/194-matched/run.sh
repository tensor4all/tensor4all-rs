#!/bin/bash
# tensor4all-meta#194: forward and inverse with the same settings. Part 1: 2D s1, cap 256. Part 2: simple cubic (q3), R = 7, and the unpatched reference.
# The forward starts from k patches with bond <= 32; the inverse from the forward result split to bond 32.
set -u
cd /root/projects/tensor4all-rust/p-fermi-routes-scratch/method-c/matched
export LEVEL0=certified RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JOIN_SHARE=0.5 MEASURE=0
c() { local n=$1 G="$5+j+u+b0.5+s32@3e-4"; REPORT_BEFORE_CHECKS=pre-$n.json ai-run measure --mem $6 --report $n.report.json -- ./bfs-3d roundtrip $2 $3 $4 1e-4 32 8 $G $G cheap quad+f > $n.json 2> $n.err; echo "$n exit=$?"; }
u() { OPERATOR_TOL=1e-6 SRC_INCREMENT=30 ai-run measure --mem 10G --report $1.report.json -- timeout $5 ./bfs-3d unpatched q3 $2 $3 1e-4 $4 1 > $1.json 2> $1.err; echo "$1 exit=$?"; }
c s1-R11 s1 11 0.0125 256 8G; c s1-R12 s1 12 0.00625 256 12G; c s1-R13 s1 13 0.003125 256 14G
u u-R6 6 0.4 1e-5+1e-5,3e-6+3e-6 900
u u-R7 7 0.2 1e-5+1e-5 3600
c q3-R7-64 q3 7 0.2 64 14G
