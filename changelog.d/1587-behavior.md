- `tensor4all-tensorci`: `TCI2OptimizationResult::errors` still has one entry per
  sweep, but its last entry is recorded before the final one-site cleanup sweep
  and can describe a different tensor than the one returned (#1587). The new
  `cleanup_error` field reports the error of the returned tensor, measured with
  one extra global pivot search that `TCI2Options::report_cleanup_error` (default
  `true`) enables; it is `None` when not measured. On the #1259 ridge case the
  history stopped at 1.5e-4 while the returned tensor is 4.9e-4. Set
  `report_cleanup_error: false` to keep a run's evaluation and random-draw counts
  unchanged.
