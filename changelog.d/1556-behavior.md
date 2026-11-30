- `tensor4all-partitionedtreetn`: `try_map_patch_groups_on_lanes` now reports
  the same error as `try_map_patch_groups` when several faults occur: the
  first fault in group order wins, including callback errors. Both paths share
  one `GroupOutputCollector`; the set of detected faults is unchanged. The lane path no longer stops scheduling after a callback
  error, so later groups' callbacks still run (#1555, #1556).
