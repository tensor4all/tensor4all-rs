- `tensor4all-core`: `IdxTensor::norm`, `norm_squared` and the session norms no
  longer lose the small entries of large tensors (#1973). The relative error is a
  few units of roundoff for any number and order of the entries; it was 4e-10 for
  one entry 1 and 4 million entries 1e-8. `SrcErrorCheck` in
  `tensor4all-treetn` could reject correct results because of this. Norms of
  dense tensors from 1024 to 1 million elements take 0.22 to 0.82 of the time.
  `isapprox` counts small differences in the same way.
