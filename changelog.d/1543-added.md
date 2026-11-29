- `tensor4all-partitionedtreetn`: `PartitionedTreeTN::add_on_lanes` and
  `add_truncated_on_lanes` run `add` / `add_truncated` across caller-owned
  `TenferroLanes`, optionally grouping patches by `item_sites` (#1543, #1495, #1498).
  `add_on_lanes` matches serial `add` in keys, coverage, and values for dense patch
  tensors across all scalar dtypes; `add_truncated_on_lanes` matches serial
  `add_truncated` for `f64` and `Complex64` (up to floating-point rounding) and
  additionally supports `f32` and `Complex32` through session-based truncation while
  preserving operand dtype. New error variants
  `PartitionedTreeTNError::InvalidItemSites` and `LaneFanOut` report bad groupings
  and lane-executor failures.
