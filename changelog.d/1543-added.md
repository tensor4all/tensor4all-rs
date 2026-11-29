- `tensor4all-partitionedtreetn`: `PartitionedTreeTN::add_on_lanes` and
  `add_truncated_on_lanes` run `add` / `add_truncated` across caller-owned
  `TenferroLanes`, optionally grouping patches by `item_sites` (#1543, #1495, #1498).
  Results match the serial methods in keys, coverage, and values; new error variants
  `PartitionedTreeTNError::InvalidItemSites` and `LaneFanOut` report bad groupings and
  lane-executor failures.
