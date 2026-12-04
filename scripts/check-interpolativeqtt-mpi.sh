#!/usr/bin/env bash
# Build and launch the collective regression suite on either MPI backend.
# Usage: scripts/check-interpolativeqtt-mpi.sh [hataori-mpi|hataori-mpi-rsmpi-rt] [worlds]
# Runtime backend: MPI_RT_LIB must name an installed MPIwrapper shared library.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
backend=${1:-hataori-mpi}
worlds=${2:-1 2}
case "$backend" in
    hataori-mpi) ;;
    hataori-mpi-rsmpi-rt)
        [[ ${MPI_RT_LIB:-} = /* && -f ${MPI_RT_LIB:-} ]] || {
            echo 'set MPI_RT_LIB to an absolute MPIwrapper library path' >&2
            exit 2
        } ;;
    *) echo "unsupported backend: $backend" >&2; exit 2 ;;
esac
launcher=${MPIEXEC:-mpiexec}
launcher_flags=()
if "$launcher" --version 2>&1 | grep -Eq 'Open MPI|OpenRTE'; then
    launcher_flags+=(--oversubscribe --bind-to none)
    if ((EUID == 0)); then launcher_flags+=(--allow-run-as-root); fi
fi
binary=$(cargo test --locked -p tensor4all-interpolativeqtt --features "$backend" \
    --lib --no-run --message-format=json |
    python3 -c 'import json,sys; print([r["executable"] for r in map(json.loads,sys.stdin) if r.get("executable")][-1])')
for count in $worlds; do
    for test in launched_mpi launched_execution_ownership launched_thread_support launched_entry_thread; do
        "$binary" --list --ignored | grep -Fxq "patched::mpi::tests::$test: test"
        echo "interpolativeqtt MPI: backend=$backend ranks=$count test=$test"
        "$launcher" ${launcher_flags[@]+"${launcher_flags[@]}"} -n "$count" "$binary" \
            --ignored --exact "patched::mpi::tests::$test" --nocapture
    done
done
