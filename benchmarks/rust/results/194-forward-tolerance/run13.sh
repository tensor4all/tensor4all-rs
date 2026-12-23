#!/bin/bash
# R = 13 of run.sh again: the first try ran out of memory in the dense checks. Same transforms; free heap memory is returned before the checks.
set -u
cd /root/projects/tensor4all-rust/p-fermi-routes-scratch/method-c/fwdtol
export LEVEL0=certified RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JOIN_SHARE=0.5 REPORT_BEFORE_CHECKS=pre13.json
ai-run measure --mem 14G --report R13.report.json -- ./bfs-tight roundtrip s1 13 0.003125 1e-4 8 8 32@1e-5 155+j+u+b0.5+s32@3e-4 cheap quad+f > R13.json 2> R13.err; echo "R13 exit=$?"
