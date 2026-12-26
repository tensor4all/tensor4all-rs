- `tensor4all-interpolativeqtt`: the patched constructors (`interpolate_patched_nd`
  and its vector, lane and MPI variants) no longer compress boxes that must split
  because of their interpolation error, and check the compression of the others
  axis by axis (#1903). A 3D example with 2^8 points per axis takes 23.6 s instead
  of 36.8 s. The accepted patches are the same; `error_estimate` can change by
  roundoff.
