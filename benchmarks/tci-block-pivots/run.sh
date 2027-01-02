#!/bin/sh
set -eu
cd "$(dirname "$0")"
sample() {
    cargo run --quiet --release --locked --bin sample -- "$@"
}
pivots() {
    cargo run --quiet --release --locked --bin green-pivot -- "$@"
}
scaling() {
    pivots "$1" 5 j32_16:12 j32_16:8 j32_16:4 j32_16:2 j32_16:1 rr:1
}
echo 'file,m,n,method,nt,rank,err,median_ms,min_ms,max_ms,blocks,tour_ms,core_ms,solve_swap_ms,gemm_ms,pack_ms,lu_ms,rhs_ms,guard_ms,swap_ms,scan_ms'
case "${1:-smoke}" in
    smoke)
        sample 9 100 0.7 6 512
        pivots data/r9_b100_m0.7_full.bin 3 rr:1 b16:4 r32_16:4 j32_16:4
        pivots data/r9_b100_m0.7_tall.bin 3 rr:1 lu:4 r32_16:4 j32_16:4
        ;;
    large)
        sample 14 4000 0.7 8 640
        sample 16 12000 0.7 8 1280
        sample 16 100 0.7 8 512
        medium=data/r14_b4000_m0.7_full.bin
        square=data/r16_b12000_m0.7_full.bin
        tall=data/r16_b100_m0.7_right_tall.bin
        for file in "$medium" "$square" "$tall"; do scaling "$file"; done
        pivots "$square" 7 b32:8 r32_16:8 j32_16:8 b64:8 r64_16:8 b128:8 r128_16:8
        pivots "$tall" 7 lu:8 qr:8 r32_16:8 j32_16:8
        export FIXK=640
        pivots "$medium" 5 fixedrr:1 fixed16:4 trim16:4 trim32:4 trim64:4 trim128:4 end32:4
        ;;
    *) echo 'usage: ./run.sh [smoke|large]' >&2; exit 2 ;;
esac
