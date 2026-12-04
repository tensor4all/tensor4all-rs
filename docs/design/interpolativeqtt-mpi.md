# Interpolative QTT MPI patch execution

The optional MPI adapter in `tensor4all-interpolativeqtt` distributes independent
dyadic boxes through pinned hataori `pmap_lanes`. It depends on TreeTN, core,
tensorbackend and optional hataori/serde/MPI only. PartitionedTreeTN is a sibling
consumer, not a dependency. See issue #1342 for the approved scope.

`interpolate_patched_nd_mpi(world, lanes, root, evaluate, ...)` is collective.
The caller owns every lane's configured engine. P lanes of B numerical threads
per rank use P × B numerical threads plus MPI/coordinator overhead. Every rank
must supply the same positive lane count and numerical configuration, and enter
on the MPI initialization thread with FUNNELED or stronger support. Callbacks
receive off-grid column-major `[dimension, batch]` coordinates and the executing
engine's token, produce rank-independent values, and never call MPI.

## Numerical and protocol ownership

Serial, local-lane and MPI adapters share `patch_body`, `WaveState::new`, and
`WaveState::advance`; only MPI root owns the global queue and accepted leaves.
Each wave is a barrier: root submits canonical work, ranks execute with Outer
scheduling and batch size equal to lane count, root decodes and advances, and
root broadcasts the outcome before another wave or return. Prefetch is disabled.
Small waves leave lanes idle without rebalancing their engine budgets.

Validation gathers to fixed rank zero before using the caller's root. It checks
root validity/agreement, lane count, scalar kind, bitwise numerical parameters,
and each rank's Plan construction error. Hataori's placement and pmap checks
enforce initialization-thread entry; thread support is also validated explicitly.

## Host wire and errors

Work records contain prefix and depth; domains are rebuilt using exactly the
same recursive split sequence and rounding. Successful results carry compressed
column-major `[left bond, site, right bond]` cores and the sampled per-value
interpolation-plus-compression error estimate. Public `chain_cores` and
`from_chain_cores` preserve values and gauge with fresh physical indices. The
canonical-region metadata is deliberately lost. No full grid, runtime index
identity, engine or session is serialized.

Patch failures are ordered wire outcomes with rank, prefix, private category
and diagnostic. Root derives canonical wave position from the ordered result;
no redundant work index is transmitted. All are converted to public
`FanOut { message }` on every rank, root-local failures included. A serialized
callback source cannot preserve Rust downcast identity. The earliest failing
patch in canonical order wins, independent of completion order. The rank field
can vary with placement even when patch/category/diagnostic are unchanged.

Root driver `NotConverged` and `PatchLimit` errors stay typed there; peers get
the agreed diagnostic in `FanOut`, matching the sibling's contract. Root-only
decode and final-result failures converge before any rank returns. Local-lane
executor failure is `LaneExecution` with its typed source preserved. Scheduler,
wire and validation failures use the MPI `FanOut` boundary. Process death,
panics, OOM and arbitrary transport failures are not recovered.

## Validation and limits

`scripts/check-interpolativeqtt-mpi.sh hataori-mpi` launches the system-backend
suite at one and two ranks. For runtime MPI, set `MPI_RT_LIB` to an MPIwrapper
shared library and pass `hataori-mpi-rsmpi-rt` to that script. It includes numerical
real/complex 1D/2D checks, root and lane layouts, a bounded rendezvous proving
both lanes execute concurrently per rank, collective validation/failures, and
separate-process execution ownership, initialization-thread and thread-support checks. The checked example
is `crates/tensor4all-interpolativeqtt/examples/patched_mpi.rs`.

Homogeneous native/faer results are compared by prefix, bond rank, core values
and small dense oracles. Different CPU/SIMD dispatch can change near-threshold
adaptive choices; cross-host comparisons use numerical tolerances. Neither
feature availability nor concurrency proves scaling. Direct-buffer transport, dynamic cross-wave
graphs, automatic sizing and distributed output ownership are deferred.

Dependency isolation can be rechecked with
`python3 scripts/check-interpolativeqtt-features.py --offline`. It inspects
standalone normal/build graphs, excluding workspace application feature leaks.
