- `tensor4all-core` adds `ProbeBatchGrowth` and the
  `TensorFactorizationLike::{grow_probe_batch, finish_probe_batch}` methods
  (#1758): an owned form of `factorize_probe_batch_incremental` for adaptive
  probe loops, which moves the update state from step to step instead of
  cloning it and materializes the left factor once at the end. Both methods
  have default implementations on top of the borrowed method, so existing
  implementors keep compiling.
