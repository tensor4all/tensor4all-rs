- `tensor4all-partitionedtreetn`: `linsolve_route` reports the route
  `partitioned_linsolve` and `partitioned_linsolve_on_lanes` take for an operator
  and a right-hand side, without solving (#1727). On
  `LinsolveRoute::GlobalKrylov` the lanes solver runs on the calling thread and
  leaves its lanes idle; call `linsolve_route` first to avoid starting that solve.
  The solvers are unchanged.
