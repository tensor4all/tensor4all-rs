- `tensor4all-partitionedtreetn`: `truncate_adaptive_on_lanes` runs adaptive
  patch-wise truncation across caller-owned `TenferroLanes` for both
  `BudgetAllocation::Volume` and `BudgetAllocation::Norm` (#1552, #1495).
  It matches serial `truncate_adaptive` for `f64` and `Complex64` (up to
  floating-point rounding) and additionally supports `f32` and `Complex32`
  through session-based norm computation and truncation while preserving
  operand dtype, coverage, and per-patch budget metadata, with deterministic
  patch ordering independent of lane count and `DynIndex` allocation order.
