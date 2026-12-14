- `tensor4all-tensorci`: `GlobalPivotFinder::find_global_pivots_batched` (#1723).
  A provided method that passes each evaluation step of the global pivot search
  to a batch callback. Its default calls `find_global_pivots`, so existing
  finders need no change.
