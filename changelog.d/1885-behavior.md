- `tensor4all-treetn`: when `SrcImageNorm::Computed` contracts in single
  precision, the SRC error check now treats relative errors below about 1.4e-3
  (`16 * f32::EPSILON` in the squared error) as roundoff, instead of about 6e-8
  (`16 * f64::EPSILON`) (#1885). Double precision and `SrcImageNorm::Given` are
  unchanged.
