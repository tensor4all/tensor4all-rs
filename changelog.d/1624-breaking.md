- `tensor4all-interpolativeqtt`: the local-lane executor error
  `InterpolativeQttError::FanOut(MapInError)` is renamed to
  `InterpolativeQttError::LaneExecution(MapInError)` (#1342). `FanOut { message }`
  is now the collective MPI error of `interpolate_patched_nd_mpi`. Migration:
  match `LaneExecution` where you matched `FanOut` from
  `interpolate_patched_nd_on_lanes` or `interpolate_chebyshev_patches_on_lanes`.
