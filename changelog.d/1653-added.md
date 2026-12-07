- `tensor4all-partitionedtreetn`, `tensor4all-treetn`: use targeted truncation
  (`LocalUpdateSweepPlan` / `apply_local_update_sweep` with `TruncateUpdater`
  and newly exported `SessionTruncateUpdater`) on touched edges only when
  contracting a full state with an implicit-identity operand (#1653), preserving
  untouched nodes outside the canonical-center-to-touched hull byte-identical to
  the input state and correcting the rustdocs on `SubDomainTreeTN::contract` and
  `PartitionedContractionOptions`. PR #1653 covers skipping untouched nodes in
  truncation plus the rustdoc corrigendum, while in-contraction compression
  (bounding the product bond during touched-region contraction) stays open for
  a follow-up issue.
  Refs tensor4all/tensor4all-rs#1649
