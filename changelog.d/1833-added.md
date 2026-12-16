- `tensor4all-core`: `krylov::gmres_with_truncation_observed` and `krylov::GmresProgress` (#1833).
  After each restart of a truncated GMRES solve, a callback receives the iterate the next
  restart starts from, the total iterations so far and the truncated relative residual;
  returning `ControlFlow::Break` stops the solve and returns that iterate with
  `converged: false`. The callback is not called after the last restart allowed by
  `max_restarts` (so never with `max_restarts == 1`): that iterate is the returned
  solution. `gmres_with_truncation` is unchanged.
