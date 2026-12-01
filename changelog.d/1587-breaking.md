- `TCI2Options` and `TCI2OptimizationResult` in `tensor4all-tensorci` each gain a
  field (#1587): `report_cleanup_error` and `cleanup_error`. Struct literals that
  name every option must add `..TCI2Options::default()`, and patterns that
  destructure the result exhaustively must add `..`.
