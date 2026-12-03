# One structured contraction behind `contract_structured` (#1380, PR 2)

## Decisions

- **Which implementation survives.** The #1380 survey listed two:
  `storage::contract_storage` in `tensor4all-tensorbackend` and
  `defaults/structured_contraction.rs` in `tensor4all-core`. The first had no
  caller anywhere in the workspace and densified both operands through
  `storage_to_native_tensor`; #1525 (PR 1) already deleted it as a dead
  re-export. The second is the one every structured `IdxTensor` contraction
  runs (pairwise, n-ary through `contract`, prepared plans, and the AD route),
  keeps the result compact, and owns the summation order users get today. It
  survives unchanged and moves into the backend, so the workspace has one
  implementation and core reaches it through one seam instead of the native
  bridge.
- **The seam.** `contract_structured(payloads, plan, exec)` with
  `StructuredLayout`, `StructuredContractionPlan` (the union-find planner,
  moved verbatim) and a typed `StructuredContractionError`. The engine is the
  explicit last argument, `exec: &mut dyn ExecutionEngine`, as design section
  6.2 of `explicit-engine-migration.md` prescribes. The name has no `_in`
  suffix: revision 3.1 of that design keeps the base name for the engine form,
  and there is no implicit twin to tell apart. The planner is public metadata
  because core's eager (AD) route needs the same roots to run its payload
  einsum through an eager session; the payload-level items
  (`contract_structured`, `CompactPayload`) are on the bridge list of
  `check-crate-boundaries.py`, so only core may name them.
- **Engine selection is unchanged.** Core's host-payload route passes the
  engine `EngineRoute` selects: the caller's CPU context when one is given,
  otherwise the engine owning the process-global eager runtime, which is the
  global context the old `einsum_native_tensor_reads` used. A CUDA context
  with host-only operands keeps its former global-CPU behavior. `with_engine`
  now hands out the `ExecutionEngine` (its `Engine` supertrait is still what
  the other callers use).
- **Kernel.** Same-dtype payloads run the cached `ConcreteEinsumPlan` on that
  engine, as the context route did. Diagonal extraction for repeated roots
  became a concrete-plan gather on the borrowed payload instead of a compiled
  graph on a duplicated copy; a gather copies values, so the bits cannot
  change. Mixed dtypes (`f64` with `c64`) were a compiled graph with `Convert`
  nodes; they are now widened exactly on the engine and run the same concrete
  plan, because a compiled graph needs a runtime's compiler and the seam takes
  only the engine.
- **Rejected:** passing a `Runtime` (or a context) alongside `exec` to keep the
  graph route for mixed dtypes. It would put a second execution object in the
  signature for one case whose results the new route already reproduces bit
  for bit (below).

## Verification conclusions and constraints

- A tensorbackend unit test runs the replaced context route (the two
  `einsum_native_*_in` calls core used) next to `contract_structured` and
  asserts identical bits for f64, c64 and mixed operands, with and without
  diagonal extraction. Core's integer-valued regression cases pass on the
  baseline and the candidate.
- The paired before/after run of `benchmark_structured_contraction` reports
  identical result digests for all ten cases; protocol, timings and the
  validity check are in
  [`benchmarks/results/2026-12-03-structured-contraction-1380.md`](../../benchmarks/results/2026-12-03-structured-contraction-1380.md).
- Bit-identity is established on this host's CPU kernels at one thread. The
  context route and the new route share their same-dtype kernel, so other
  hosts cannot differ between them on that path; the mixed-dtype equality is
  measured, not structural.
- After this change `storage_payload_native_read_input`,
  `einsum_native_tensor_reads_in` and `einsum_native_tensors_in` have no
  caller outside `tensor4all-tensorbackend`. They stay exported here; dropping
  them belongs with the removal of the `_in` context forms (#1376) or PR 3.
