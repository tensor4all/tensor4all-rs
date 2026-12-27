- `tensor4all-core`: GMRES orthogonalizes a new vector against the whole basis at once
  instead of one basis vector at a time (#1942). This covers `gmres*` and `gmres_affine*`
  with their `*_on_session` variants, for dense untracked vectors; the truncated GMRES
  is unchanged. Together with #1940 and #1941, two-site linear solves with bond
  dimension 16 to 64 take 0.19 to 0.68 times as long, with the same iteration counts.
