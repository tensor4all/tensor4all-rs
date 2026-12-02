- `tensor4all-partitionedtreetn`: `PartitionedTreeTN::add` and `add_truncated` on
  operands with overlapping patch layouts now keep the intersection of the operands'
  coverages, as documented (#1543). Before, the automatic common refinement narrowed
  the result's coverage to the refinement atoms, dropping known-zero cells that lay in
  no patch, so for example `to_treetn()` could fail with `OutsideCoverage`.
