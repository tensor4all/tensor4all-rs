- `tensor4all-partitionedtreetn`: `try_map_patch_groups_on_lanes` now reports
  the same error as `try_map_patch_groups` when several faults occur: the
  first fault in group order wins, including callback errors. Both paths share
  one `GroupOutputCollector`; the set of detected faults is unchanged (#1555, #1556).
