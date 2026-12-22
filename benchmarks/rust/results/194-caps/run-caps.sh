#!/bin/bash
# tensor4all-meta#194: constant and sqrt(beta) caps in the inverse and the forward transform.
set -u
cd /root/projects/tensor4all-rust/p-fermi-routes-scratch/method-c/level0
export LEVEL0=certified RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JOIN_SHARE=0.5
until [ -s bfs-cap ] && ! pgrep -f "fermi-lanes --example" > /dev/null; do sleep 3; done
X=+j+u+b0.5+s32@3e-4
inv() { ai-run measure --mem 14G --report inv$1.report.json -- ./bfs-cap roundtrip s1 $1 $2 1e-4 8 8 32 "$3" cheap quad+f > inv$1.json 2> inv$1.err; echo "inv$1 exit=$?"; }
fwd() { ai-run measure --mem 14G --report fwd$1-$3.report.json -- ./bfs-cap method-c s1 $1 $2 1e-4 8 8 $3 cheap quad+f > fwd$1-$3.json 2> fwd$1-$3.err; echo "fwd$1-$3 exit=$?"; }
inv 11 0.0125 "64$X,155$X"
inv 12 0.00625 "64$X,91$X,155$X"
inv 13 0.003125 "64$X,128$X,155$X"
fwd 11 0.0125 32; fwd 12 0.00625 32; fwd 12 0.00625 45; fwd 13 0.003125 32; fwd 13 0.003125 64
