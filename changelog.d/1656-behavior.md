- `tensor4all-quanticstransform`: `patched_fourier_transform_uniform_on_lanes` now builds the
  Fourier operator on one of the caller's lanes instead of on a private serial engine, so the
  whole transform runs only on the engines the caller supplies.
