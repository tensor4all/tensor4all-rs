- `tensor4all-partitionedtreetn`: `PartitionedTreeTN::evaluate_batched_on_lanes` (#1593).
  Evaluates batched points across caller-owned `TenferroLanes` using explicit
  `Session` instances via `TreeTNCachedEvaluator::evaluate_batched_typed_on_session`,
  producing bit-identical results across lane counts without entering the
  process-global backend.
