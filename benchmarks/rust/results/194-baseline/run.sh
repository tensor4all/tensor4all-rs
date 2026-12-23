#!/bin/bash
# tensor4all-meta#194: the plain 3D baseline. q3: mu = -3, q0: mu = 0; 2^R T = 25.6.
# Fixed-length SRC probes (tensor4all-rs#1870); gauss/ holds the runs with Gaussian probes.
# The runs named seed1 repeat R = 9 with another SRC seed, for the errors. The last run tries R = 10.
set -u
cd /root/projects/tensor4all-rust/p-fermi-routes-scratch/method-c/baseline
export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OPERATOR_TOL=1e-8 DEGREE=5 PROBE_KIND=1
b() { local n=${7:-}$1-R$2-t$4; ai-run measure --mem $6 --report $n.report.json -- timeout 12000 ./bfs-base4 baseline $1 $2 $3 1e-4 1e-5 $4 $5 > $n.json 2> $n.err; echo "$n exit=$?"; }
for m in q3 q0; do b $m 7 0.2 8 both 5G; b $m 8 0.1 8 both 10G; done
for m in q3 q0; do b $m 9 0.05 8 dense 14G; done
for m in q3 q0; do b $m 7 0.2 1 none 5G; b $m 8 0.1 1 none 10G; done
for m in q3 q0; do SRC_SEED=1 b $m 9 0.05 8 dense 14G seed1-; done
for m in q3 q0; do b $m 9 0.05 1 none 14G; done
b q3 10 0.025 8 roundtrip 14G
