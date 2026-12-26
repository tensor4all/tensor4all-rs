- `tensor4all-core`, `tensor4all-tensorbackend`: adaptive SRC updates its error estimate for
  each new batch of probes instead of inverting the whole factor again (#1928). On a 3D Fourier
  transform with bonds up to 1179 this saved about 10 % of the total time.
  `src_batch_error_estimate_on_session` replaces `src_error_estimate_on_session` and takes
  the `ProbeBatchGrowth` instead of its right factor.
