- `tensor4all-core`: `AnyScalar` builds its rank-0 tensor when a tensor or gradient
  operation first needs it (#1941). A new scalar takes 19 ns instead of 0.8 us, and an
  addition 0.15 us instead of 0.95 us. GMRES, which solves its small projected problem
  with these scalars, takes 0.49 to 0.89 times as long in two-site linear solves with
  bond dimension 16 to 64.
