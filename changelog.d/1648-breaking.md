- `tensor4all-simplett` & `tensor4all-tensorci`: `link_dim(i)` and `site_dim(i)` are
  now fallible instead of panicking (or wrapping at `usize::MAX`) on an out-of-range
  index (#1647). `AbstractTensorTrain::link_dim`/`site_dim` and `TTCache::link_dim`
  return `Result<usize>` with `SimpleTensorTrainError::IndexOutOfBounds`;
  `MPO::link_dim`/`site_dim` return `Result<usize, MPOError>`
  (`MPOError::IndexOutOfBounds`); `FoldedMatrixTT::link_dim`/`site_dim` return
  `Result<usize, TCIError>`. Migration: handle the `Result` (`?` or `.unwrap()` where
  the index is known valid) at every call site.
