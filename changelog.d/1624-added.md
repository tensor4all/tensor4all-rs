- `tensor4all-interpolativeqtt`: new optional `hataori-mpi` (system MPI) and
  `hataori-mpi-rsmpi-rt` (runtime-loaded MPIwrapper) features add the collective
  `interpolate_patched_nd_mpi(world, lanes, root, ...)`, which distributes
  adaptive dyadic patches over MPI ranks and each rank's caller-owned lanes
  (#1342). Root receives `Some(patches)` in canonical prefix order; peers
  receive `None`. The two features are mutually exclusive.
