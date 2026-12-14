- `tensor4all-treetn`, `tensor4all-partitionedtreetn`: add `TreeTN::conj`,
  `TreeTN::real_part`, `TreeTN::imag_part`, and
  `PartitionedTreeTN::{real_part, imag_part, real_part_on_lanes, imag_part_on_lanes}`
  for elementwise real and imaginary part extraction without materializing dense
  tensors. (#1717)
