#!/bin/bash
# tensor4all-meta#194: 1/sqrt(N) Level 0 budgets and one cap from the R = 13 Level 0 bond, at R = 12.
set -u
cd /root/projects/tensor4all-rust/p-fermi-routes-scratch/method-c/level0
export LEVEL0=certified RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JOIN_SHARE=0.5
while pgrep -f "bfs-level0 roundtrip s1 13" > /dev/null; do sleep 5; done
# The run without 1/sqrt(N) has bond 118 at R = 12 and 155 at R = 13; the cap must cover it too.
C=$(python3 -c "import json; b=json.load(open('probe13.json'))['inverse'][0]['level0_raw']['max_bond']; print(b if b >= 118 else 155)") || exit 1
echo "$C" > cap.txt; echo "cap $C"
ai-run measure --mem 14G --report R12.report.json -- ./bfs-level0 roundtrip s1 12 0.00625 1e-4 8 8 32 "32+j+b0.5+s32@3e-4,32+j+n+b0.5+s32@3e-4,$C+j+b0.5+s32@3e-4,$C+j+n+b0.5+s32@3e-4" cheap quad+f > R12.json 2> R12.err; echo "R12 exit=$?"
