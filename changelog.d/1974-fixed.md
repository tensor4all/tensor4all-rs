- `tensor4all-core`: `IdxTensor::norm`, `norm_squared` and the session norms no
  longer lose the small entries of large tensors (#1973). The relative error of
  the squared norm was 4e-10 for one entry 1 and 4 million entries 1e-8. Tests of
  up to 65537 entries in different orders now bound the relative error by
  `8 * f64::EPSILON`; a subnormal result is also rounded to the spacing of
  subnormal numbers. `SrcErrorCheck` in
  `tensor4all-treetn` could reject correct results because of this. In
  the benchmark of this change, on one machine, norms of dense tensors from 1024
  to 1 million elements took 0.22 to 0.82 of the time.
  `isapprox` counts small differences in the same way.
