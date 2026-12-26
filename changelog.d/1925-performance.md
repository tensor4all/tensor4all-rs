- `tensor4all-treetn`: SRC contraction needs less memory (#1925). It drops each stored
  environment as soon as the sweep has used it, and computes large projections in blocks.
  On a 3D Fourier transform with bonds up to 1179 the peak memory fell by 28 % at the same
  speed. Results change at most by rounding.
