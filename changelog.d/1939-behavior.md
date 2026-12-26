- `tensor4all-interpolativeqtt`: the single-scale constructors
  (`interpolate_single_scale`, `_nd`, `_sparse`, `_sparse_nd` and their
  `_vector` forms) return `InterpolativeQttError::NonFinite` when the function
  gives NaN or infinity at a sample point (#1939). Before, such values ended in an
  SVD error or, without compression, in the returned train. `interpolate_adaptive*`
  does the same when no interval needs refinement. The patched constructors
  now accept finite complex samples whose modulus overflows; they reported those as
  `NonFinite`.
