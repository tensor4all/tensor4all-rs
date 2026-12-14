- `tensor4all-partitionedtreetn`: `OperatorApplication::isometric_with_defect(options, share, defect)`
  charges a caller-supplied bound `defect >= ||A^H A - I||_2` on the operator's
  isometry defect (#1772). Each leaf is charged `sqrt(m^2 + defect ||x||^2)`.
  In a product, every later factor amplifies an earlier pass's error by
  `sqrt(1 + defect)`. A negative or non-finite `defect` is rejected, and a leaf
  whose defect term alone exceeds its budget fails before any fit.
  `isometric(options, share)` keeps `defect = 0` and its previous numbers.
