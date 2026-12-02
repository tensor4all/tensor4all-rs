- `tensor4all-partitionedtreetn`: `PartitionedTreeTN::axpby` and `axpby_truncated` on
  operands with overlapping patch layouts now keep the intersection of the operands'
  coverages, as their lanes counterpart already did (#1591, #1550). Before, the automatic
  common refinement narrowed the result's coverage to the refinement atoms, dropping
  known-zero cells that lay in no patch, so values inside the operands' shared coverage
  could fail with `OutsideCoverage`.
