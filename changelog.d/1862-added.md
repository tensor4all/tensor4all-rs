- `tensor4all-quanticstransform`: with the `partitioned` feature, `patched_cosine_transform_uniform`
  and `patched_cosine_transform_uniform_on_lanes` apply the periodic symmetric cosine transform to a
  real `f64` `PartitionedTreeTN` on the uniform butterfly schedule, keeping every patch `f64` (#1862).
  On a state that is periodic-even along the transformed axes they match
  `patched_fourier_transform_uniform`; a state with any non-`f64` tensor is refused with
  `QuanticsTransformError::InvalidConfiguration`.
