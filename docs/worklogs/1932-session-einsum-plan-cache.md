# Session einsum plan reuse

## Decisions

- Use the existing per-thread, 4096-entry cache for `Session::einsum_reads` and
  `Session::contraction_into`. Its key includes the ordered input shapes and
  dtypes and the complete subscripts. Tenferro validates input and output layouts
  on execution through the caller's engine. The context and explicit routes
  share the same default-options plans.
- The cache belongs in the engine in the long term. That change needs an upstream
  tenferro seam for the concrete plan cache on the borrowed engine so that every
  caller can use the same ownership and cache controls. The maintainer approved
  extending the existing cache for [the two session methods][scope].

## Verification conclusions and constraints

- Tests count preparations across repeated calls and changes in labels, shape,
  or dtype. They compare real and complex output bitwise against freshly
  prepared plans, including a permuted view, and cover typed errors and
  writes into a caller-provided destination.
- The whole-fit comparison uses the [issue's six cases][fit-cases], a single
  CPU thread, and the same fit harness for both revisions. The isolated run
  passed its host-noise checks. For varied bonds capped at 18, the median paired
  ratio for warm fits was 0.382. Warm fits took less time in all six cases, and
  all paired output hashes matched. The [PR verification section][pr] records
  the procedure and full results.

[scope]: https://github.com/tensor4all/tensor4all-rs/issues/1932#issuecomment-8116189482
[fit-cases]: https://github.com/tensor4all/tensor4all-rs/issues/1932#issuecomment-8098435928
[pr]: https://github.com/tensor4all/tensor4all-rs/pull/1950
