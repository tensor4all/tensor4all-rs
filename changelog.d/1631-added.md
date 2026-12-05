- `tensor4all-treetn` & `tensor4all-partitionedtreetn`: add
  `ResidualCheck::RandomProbe { rank, samples, seed, tol }`
  (`ResidualCheck::random_probe(...)`) as a cheap residual setting for
  `square_linsolve`, `square_linsolve_on_session`, and the patch-local route of
  `partitioned_linsolve` (#1631). It estimates the residual from random
  low-rank tensor trains without forming `A x`, keeping the peak bond at
  `rank * operator_bond`; the reported value and the `converged` flag come from
  the probe tolerance, and the value is an estimator, not a bound. With
  `convergence_tol` set, the per-sweep check still computes the full residual,
  but the post-sweep probe overrides the reported value and flag. A non-finite
  probe ratio is reported as `inf` (fail closed), and invalid probe parameters
  are rejected on every entry point as
  `PartitionedTreeTNError::InvalidResidualCheck { operation, source: ResidualCheckError }`
  (typed, so the offending `tol` reaches the caller), including the global Krylov route of
  `partitioned_linsolve`, which otherwise ignores the setting and keeps the
  full relative residual.
