- Adaptive SRC on a caller's session no longer copies its basis at every growth
  step (#1900). The new `tensor4all_core::grow_src_batch_on_session` takes the
  previous `ProbeBatchGrowth` by value and extends its basis in place;
  `factorize_src_batch_on_session` remains for callers that need the complete left
  factor after every step. Results are bit-identical. A growth loop to rank 3598
  with 7910 rows takes 12.4 s instead of 16.6 s (complex, 8 threads); a whole 3D
  quantics Fourier transform with bonds near 550 gains about 2 %.
