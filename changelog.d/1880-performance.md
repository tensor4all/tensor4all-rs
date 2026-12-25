- `tensor4all-core`: adaptive SRC contraction on a CPU session or in an explicit
  CPU context appends new sketch columns to the existing factorization instead of
  factorizing the whole sketch again (#1878). The rank threshold is unchanged;
  results differ in rounding. A 3D quantics Fourier transform with 2^8 points per
  axis takes about 66 s instead of 86 s with one thread, measured together with
  #1879. CUDA contexts still factorize the whole sketch.
