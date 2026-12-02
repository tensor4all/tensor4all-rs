# Tree adaptive patching roadmap

## Status

Planning record. This document orders the long-term goal into medium-sized
milestones by their data dependencies. It is not an implementation contract:
each milestone that changes public API or algorithm semantics needs its own
design record (or an update of an existing one) and a review before
implementation.

Verified facts about the current code that later milestones rely on are kept
in [tree-patching-findings.md](./tree-patching-findings.md).

## Goal

Provide the complete adaptive-patching method of Grosso et al. on arbitrary
tree tensor networks, with shared-memory and distributed parallel execution:

- adaptive patched interpolation (the pQTCI algorithm) that produces a
  `PartitionedTreeTN` directly;
- patched and adaptive patched contraction, and patched element-wise
  operations (of which the Hadamard product is one case);
- patch-order selection and overpatching control;
- a coherent error contract across interpolation, algebra, and reconstruction;
- patch-level parallelism through Hataori (Rayon first, MPI later).

The chain tensor train is one tree topology, not a separate code path. A
topology counts as a branched tree only if some node has degree three or
more; any claim about trees must be checked on such a topology.

## References

- G. Grosso, M. K. Ritter, S. Rohshap, S. Badr, A. Kauch, M. Wallerberger,
  J. von Delft, H. Shinaoka, *Adaptive Patching for Tensor Train
  Computations*, [arXiv:2602.22372](https://arxiv.org/abs/2602.22372).
- G. Grosso, *Efficient Tensor Compression through Adaptive Patched Quantics
  Tensor Cross Interpolation*, M.Sc. thesis, LMU/TUM (2025).
- Julia lineage: TCIAlgorithms.jl (adaptive interpolation) and
  PartitionedMPSs.jl (patch algebra).

Record any new port, derivation, or algorithm origin in
`docs/PROVENANCE_AND_CITATION_POLICY.md` in the PR that introduces it.

## Current state

| Capability | Chain (`tensor4all-partitionedtt`, deprecated) | Tree (`tensor4all-partitionedtreetn`) |
|---|---|---|
| Projector, subdomain, disjoint partition | yes | yes (eagerly masked, arbitrary named trees, multiple sites per node) |
| `add_with_patching`, `truncate_adaptive` | yes (`rtol`) | yes (local discarded-weight `cutoff`) |
| `contract_adaptive` (project-first recursion) | yes | yes |
| Split strategies | `Sequential`, `ExactParameterGain` | same |
| Adaptive patched interpolation | yes (`adaptiveinterpolate`) | sequential, generic over the M1 engine trait (`adaptive_interpolation::patched_interpolate`, M2) |
| Global L2 reconstruction and merge | no | yes ([orthogonal-target-reconstruction.md](./orthogonal-target-reconstruction.md)) |
| Parallel patch execution | Hataori Rayon/MPI for interpolation ([adaptive-tci-parallel-execution.md](./adaptive-tci-parallel-execution.md)) | none |

The deprecated chain crate is design lineage only, not a verification
baseline. Branch `feat/treetci-adaptive-patching` holds a sequential TreeTCI
patching prototype; it is reference material for M2, not a merge candidate.

## Decisions

1. **Placement.** No new crate and no dependency change.
   - The interpolation-engine trait lives in `tensor4all-treetn`, the layer
     that every engine and `tensor4all-partitionedtreetn` already depend on.
   - Each engine implements the trait in its own crate (TreeTCI in
     `tensor4all-treetci`; later engines likewise). Engines adapt to the
     contract; the driver never adapts to an engine.
   - The patch driver lives in `tensor4all-partitionedtreetn` and sees only
     the trait, so that crate still depends on no interpolation engine. The
     statement in [partitioned-treetn.md](./partitioned-treetn.md) that
     adaptive interpolation is outside that crate must be amended by the M1
     design record; its rationale (no TCI dependency) remains satisfied.
   - Rejected: a new orchestration crate that owns engine adapters (the driver
     side would change for every new engine and adds a public crate); engine
     dependencies inside `partitionedtreetn` (violates the migration record);
     engines depending on `partitionedtreetn` (inverts the layering).
2. **Engine scope.** Implement TreeTCI first. Adding TreeACI or RSI later
   means adding an implementation in that engine's crate only, without
   modifying the trait, the driver, or the TreeTCI implementation.
3. **Error norm.** The L2 error, measured by the driver, is the primary
   accuracy criterion of the public API. It is a guarantee only where it is
   certified (exact or exhaustive); a sampled measurement is an estimate.
   (Wording amended on 2026-10-03 by open question 1 of the
   [M3 record](./tree-patching-error-contract.md#open-questions-for-the-user):
   "verified" is not used for results.) Other norms (for example the
   sampled max-norm used by TCI) are user-selectable. A selectable norm
   without an implementation is a placeholder returning an explicit typed
   "not implemented" error; it never falls back silently to another norm.
4. **Chain crate retirement.** Out of scope. `tensor4all-partitionedtt` is
   left untouched until a future repository-wide restructuring.

## Ordering principle

Milestones follow the direction of data flow: a milestone that consumes
patches comes after the milestone that produces them, and every benchmark or
decision gate runs only on data from the real producer. Stand-in data (for
example patches cut from a dense decomposition) must not be used to decide
anything.

## Milestones

Sizes are relative: S (one focused PR), M (a few PRs), L (a design record plus
several PRs).

### M0. Architecture decisions (S, done)

The four decisions above are recorded. The next gate is the approved M1
design record.

### M1. Interpolation engine seam (M)

Outcome: one patch driver can run any tree interpolation engine.

Scope:

- a trait in `tensor4all-treetn` for "interpolate one patch": inputs are a
  batch evaluator restricted to the active sites, the tree topology,
  candidate pivots, a bond cap, and a tolerance; outputs are a `TreeTN`, a
  convergence verdict that distinguishes "converged" from "reached cap or
  iteration limit", an error estimate, the maximum sampled magnitude, and
  recyclable full-domain pivots;
- the TreeTCI implementation of the trait in `tensor4all-treetci`;
- the design record amends the scope statement of
  [partitioned-treetn.md](./partitioned-treetn.md);
- `partitionedtreetn` keeps no dependency on any interpolation crate.

Exit: the trait and the TreeTCI implementation are merged with tests on chain
and branched trees, and a test-only mock engine exercises the trait,
demonstrating that a second engine needs no change to existing code.

### M2. Sequential tree pQTCI (L)

Outcome: adaptive patched interpolation on arbitrary trees that returns a
`PartitionedTreeTN`. This is the producer of every patch that later
milestones measure or consume.

Scope:

- a driver in `tensor4all-partitionedtreetn`, generic over the M1 trait;
- FIFO patch queue keyed by `Projector` over full `DynIndex` identities;
- acceptance only for a converged patch within tolerance and strictly below
  the bond cap (M5 later added opt-in capped acceptance and a minimum patch
  size);
- fixed sites handled as described in the findings (dimension-one engine
  vertices, index mapping back to the caller's identities, fused-coordinate
  mapping for multi-index nodes); nodes are never removed;
- opt-in pivot recycling, per-patch deterministic seeds, sampled-zero policy,
  and a driver-level evaluation cache with one-pass transfer to children
  (TreeTCI itself has no evaluation cache).

Exit: accepted patches reproduce the source function within the requested
tolerance against dense references on small cases, on chain and branched
topologies; tests cover splits at leaf, internal, junction, and multi-site
nodes; the driver is deterministic for fixed seeds.

### M3. Error contract (M)

Outcome: one accuracy requirement with a reported, measured error for
interpolation and patched algebra; the measured L2 error is the default
(Decision 3). The measured error is certified (a bound) where it is exact or
exhaustive (and for patched algebra), and a statistical estimate, not a
guarantee, where it is sampled. The default residual-TT estimator searches
patch corners and edges for a localized residual; the uniform Monte Carlo
estimator can miss a feature that enters a patch only through a corner or an
edge ([estimator contract](./tree-patching-error-contract.md#patch-l2-estimators)).

Scope:

- a user-selectable error-norm option shared by interpolation and patched
  algebra, with typed placeholders for unimplemented norms;
- interpolation acceptance in the selected norm, with the reference scale
  pinned once for all patches instead of per-patch maximum samples;
- an optional global-budget mode for patched contraction and addition,
  measured with the difference-network norms already used by reconstruction;
- reports expose measured errors (certified bounds where exhaustive,
  estimates where sampled), not only requested tolerances.

Exit: the contract is documented in rustdoc and design records; tests check
reported errors (bounds and estimates) against dense references on small
problems.

Design: [tree-patching-error-contract.md](./tree-patching-error-contract.md)
(the interpolation side implemented; the patched-algebra mode, M3b, scoped for
a separate record and not implemented). Open questions 1, 2, 4, 5, 8, and 9
were decided by the user on 2026-10-03 and are recorded there; 3, 6, and 7
are still with the user.

### M4. Patch representation decision (M)

Status: **deferred; no decision recorded.** Earlier measurements used bond
caps of 2 to 64 (realized ranks at most 62). At those bond dimensions timing is
dominated by per-node overhead, so they were smoke tests that cannot support a
decision; their results were removed from the repository.

Scope (unchanged goal, corrected method):

- measure storage and runtime of both representations on patches produced by
  the M2/M3 driver at bond dimensions matched to real downstream use (realized
  ranks in the downstream gw-rs workloads are mostly 30-200 with a tail to
  about 500), with TreeTCI at tolerance around `1e-4`, on chains and on
  branched trees, under a protocol committed before any data is collected;
- the workload must be one that patching is meant for (localized features).
  The three-dimensional tight-binding spectral function used so far has a
  delocalized singular surface, so fixing high-order bits lowers the patch
  rank only slowly and it over-patches without M5;
- preconditions for adoption: the site-free-node failures of `inner` and SRC
  contraction (issue #797), since compact patches create site-free nodes; the
  M6a consumers (patched addition and contraction) measured as well as norm and
  truncation; and an amendment of the full-site-index invariant of
  [partitioned-treetn.md](./partitioned-treetn.md).

Ordering: re-measure after the patching performance defects found on
2026-10-03 (patch-cache key allocation and hashing, cache split, engine
adapter copy) are fixed, and with a workload chosen with M5's partition
experiment, so the producer is representative. On the patching branch the
cache lookup and the cache split are fixed, and the adapter copy is reduced:
the batch is passed through without a copy only when no vertex is site-free,
and is otherwise gathered without the per-site division, as on trees whose
fixed or internal nodes carry no active site (see the cache entries of the M2
implementation decisions and the batch translation entry of the M1 ones).

Exit: a recorded, scoped decision with raw measurements.

### M5. Split selection and overpatching control (M)

Outcome: the patch tree adapts its split sites and does not proliferate
redundant patches.

Status: **minimum patch size and capped-patch bound implemented
(2026-10-04, questions 2 and 4 without the engine's early exit,
[`tree-pqtci-patch-size-bounds.md`](./tree-pqtci-patch-size-bounds.md));
the engine's early exit is closed, sibling merging moved to M6 (now M6b), and the
opt-in corner-miss mitigation (`cache_candidates`) is implemented
(2026-10-04), which completes M5 by its completion rule below; the selector
is an optional later study, and the overpatching measurements move after the
checkpoint.** The design notes and the open
questions for the user are in
[`tree-pqtci-split-selection.md`](./tree-pqtci-split-selection.md). The only
data so far is an exploratory fixed-depth partition study
([`2026-10-03-m5-fixed-depth-exploration.md`](../../benchmarks/results/2026-10-03-m5-fixed-depth-exploration.md)):
at matched accuracy, partitioning a narrow ridge on a branched tree saved
about 4 times the TCI time, while the chain control and a delocalized
spectral function only got more expensive.

Scope:

- optional: a pivot-based split heuristic generalized from the chain
  algorithm to tree edge bipartitions. The default split order stays the
  sequential coarse-to-fine `patch_order`, as in the paper's main algorithm;
  the heuristic is a later study (user decision of 2026-10-04);
- `ExactParameterGain` remains the algebra-side reference strategy; its cost
  (about `L * d` truncations per split decision when `patch_order` is empty)
  motivates a cheaper default for large patch counts;
- a minimum patch size option (done). Merging sibling patches moved to M6 (now M6b)
  (user decision of 2026-10-04): in the reference implementation
  (`TCIAlgorithms.jl`, which the paper used) merging exists only after
  patched matrix multiplication (`_mergesmallpatches`), and its adaptive
  interpolation never merges; neither `PartitionedMPSs.jl` nor
  `tensor4all-partitionedtt` merges patches;
- capped outcomes (M3 open question 4, deferred here by user decision on
  2026-10-03): decide whether a `BondCapReached` patch may be accepted on its
  measured error, together with an early exit of the engine at the first
  saturated sweep. In the review of the M3 open questions, an emulation of
  capped acceptance saved only 1 to 3 patches, changed evaluations by −53% to
  +16%, and most capped outcomes offered for acceptance failed verification;
  the saturated sweeps (29% to 42% of the cost) run before the accept-or-split
  decision, so only an early exit saves them. The corner-localized misses
  were all `Converged` patches, so selection bias is not the reason for the
  deferral
  ([open question 4](./tree-patching-error-contract.md#open-questions-for-the-user)).
  The early exit is closed (user decision of 2026-10-04): TreeTCI already
  stops with `MaxBondDimension` once the rank has reached the cap in three
  consecutive sweeps (the TreeTCI.jl criterion), so the saturated sweeps
  above are that three-sweep window and its global pivot searches.
  Shortening the window for patches that will split anyway is an
  engine-level optimization that also degrades the recycled pivots and the
  capped networks that capped acceptance measures; it is reconsidered only
  if downstream-scale measurements show a gain.

Note: split-site selection and the candidate rules for child patches must
take the M3 corner-localized misses into account
([estimator contract](./tree-patching-error-contract.md#patch-l2-estimators)): a split that cuts through a feature can leave
children that the feature enters only through a corner or an edge, which
uniform sampling and the engine can miss. The fix itself is decided in the
M9 global review.

Completion (user decision of 2026-10-04): M5 is complete when each of its
implementation items is either implemented or explicitly deferred with a
recorded reason: the minimum patch size and the capped-patch bound (done),
sibling merging (question 3, moved to M6, now M6b), the engine's early exit (closed),
and the opt-in corner-miss mitigation (question 5, implemented as
`cache_candidates`); the selector is already deferred as an optional later
study. The overpatching measurements
below do not gate completion: they move after the checkpoint review and are
tracked under M9, so the review is not blocked on downstream-scale workloads.

Exit measurement (after the checkpoint, tracked under M9): overpatching cases
do not exceed the unpatched parameter count by more than a documented
margin, measured on M2 patches. If the optional heuristic is implemented,
measurements compare it with `Sequential` and `ExactParameterGain`.

### Checkpoint: interpolation line review (after M5)

Outcome: the interpolation line M1–M5 is reviewed as one unit before any
later milestone starts (user decision of 2026-10-04). It is the major
milestone of the branch and the gate for proposing it for merge into `main`.
M4 stays deferred and does not gate the review: its decision needs
downstream-scale measurements and the M6 consumers. The review covers M1–M3
and M5, and records M4 as open.

Scope, on the whole branch diff against `origin/main` rather than commit by
commit:

- consistency of the public API across M1–M5: names, options, error types,
  report structures, and their rustdoc;
- agreement of the error contract and its amendments with the
  implementation;
- test coverage of every control-flow path, and duplicated or obsolete
  tests;
- documentation drift: README, guides, `skills/use-tensor4all-rs/`,
  `llms.txt`, and design records claim no more than the code provides;
- a performance audit of the hot paths with `PERFORMANCE_TIPS.md` and
  `skills/audit-performance/`;
- one list of the recorded but unresolved issues, each with its owner
  milestone, distinguishing closed tracking history (#795, #791) from
  remaining work (#797, #670); upstream tenferro-rs#1963 was closed by
  tenferro-rs#2014.

Process: independent review, a fix round if needed, and a re-review; if the
re-review finds new problems, stop and report instead of starting another
fix round. Whether the branch is then proposed for merge into `main` is the
user's decision.

The [checkpoint record](../worklogs/2026-10-04-interpolation-checkpoint-review.md)
records the review and corrections. The consolidated
[unresolved-issue list](./tree-patching-findings.md#7-interpolation-checkpoint-follow-ups)
records milestone ownership and current issue states.

Exit: the review and its fixes are recorded in a work log, and the
unresolved-issue list is in this roadmap or the findings record.

### M6. Patched algebra on trees: contraction, merging, element-wise operations

Re-subdivided on 2026-11-09 (user decision). The original M6 carried patched
element-wise products as an item of adaptive contraction, built on the
existing `hadamard` (a diagonal-operator contraction, as in Grosso et al.
§4.2 and `elemmul` of `PartitionedMPSs.jl`). The decision redefines that item:
an element-wise operation is a pointwise map of `k` inputs, of which the
Hadamard product is the binary-product case, and it is computed by dedicated
element-wise algorithms rather than by operator–operator contraction, which
is valid but not expected to be as efficient. Element-wise operations
therefore differ from contraction in kernel, split signal, and error source,
and get their own sub-milestone. Sibling merging serves every producer and
is separated as well.

The line works on existing `PartitionedTreeTN` values, does not depend on M1
or M2, and starts after the checkpoint review. Each sub-milestone that
changes public API or algorithm semantics needs its own design record and a
review before implementation, as stated under [Status](#status).

#### M6a. Adaptive patched contraction (L)

Outcome: patched and adaptive patched operator–operator (MPO–MPO on a chain)
contraction is complete on trees. The per-pair kernel is `treetn::contract`
with `ContractionOptions`; an output patch is split when its contraction
rank reaches the patch cap.

Scope:

- the contraction outcome API with early abort
  ([treetn-contraction-outcome.md](./treetn-contraction-outcome.md)) and its
  adoption in `contract_adaptive`;
- refine only the input patches that contributed to unconverged outputs, and
  recompute only those outputs;
- the contraction-side overhead items listed in the findings: a prefix-tree
  projector index, pairwise disjointness validation and the `N_A * N_B` pair
  enumeration, and per-operation caching of `norm`/`norm_squared` (each call
  currently clones and canonicalizes); the `Sequential` group-sum shortcut
  was fixed under
  [#788](https://github.com/tensor4all/tensor4all-rs/issues/788) (closed).

Status: the outcome API (with its context-scoped counterpart), the
general-tree SVD zip-up abort hook, lazy `Sequential` adoption, and
selection-preserving bounded overlap refinement of adaptive contraction are
implemented. Library tests cover the three layouts of Grosso et al.
(arXiv:2602.22372v3, section 4.4 and appendix D) on a star with a
degree-three hub: they check the compatible-pair count (`N_p`, `N_p^2`,
`N_p^1.5`), the output grouping, dense values with and without a cap, and
that a capped output is below the cap or has no split candidate left. A
trie over the patch projectors (`projector/index.rs`, #1293) replaces the
pairwise disjointness validation and the `N_A * N_B` pair enumeration, which
were quadratic and dominated `contract` beyond a few thousand output patches.
The `norm`/`norm_squared` caching and the benchmark half of the exit are
open.

Exit: library tests cover the worst, best, and general patch layouts on
branched trees; a benchmark reproduces their qualitative ordering under the
M9 rules.

#### M6b. Sibling merging (M)

Outcome: a post-processing function on any `PartitionedTreeTN` (interpolation,
contraction, and element-wise outputs alike) that merges sibling patches
without breaking the error contract of the operation that produced them.

Scope:

- sibling merging (moved from M5 question 3 on 2026-10-04): bottom-up over the
  split tree as in `_mergesmallpatches` of `TCIAlgorithms.jl`; a merge is kept
  only when the summed, truncated patch stays strictly below the cap;
- a check that the exact truncation error of a merge stays within the merged
  region's allowance under the producer's error contract: M3 for
  interpolation outputs, M3b for algebra outputs;
- integration into the producers ("then merge converged neighbors" after
  M6a's recomputation, and likewise after M6c).

Ordering: merging of interpolation outputs can proceed after the checkpoint;
merging of algebra outputs waits for M3b, which defines their allowance.

Status: implemented for interpolation outputs as
`adaptive_interpolation::merge_siblings`, a post-processing function. On
2026-11-10 the maintainer decided to implement M6b without waiting for an M9
measurement, because overpatching has already been observed to be frequent,
and narrowed the outcome above to interpolation results until M3b gives
algebra outputs per-patch errors. The allowance rule is recorded in
[tree-patching-sibling-merge.md](./tree-patching-sibling-merge.md): a merge
spends only the slack that the members' measured errors leave inside the
merged region, so the producer's M3 tolerance is kept without a second
budget. Library tests on a star with a degree-3 hub cover both exit
conditions. Integration into the producers waits for a measurement that
shows a benefit of merging inside the driver.

Exit: tests on branched trees show that a merged interpolation output still
meets its M3 tolerance, and that a merge exceeding the allowance is rejected.

#### M6c. Patched element-wise operations (L)

Outcome: adaptive patched element-wise operations
`f(x_1, ..., x_k)` on `k` `PartitionedTreeTN` inputs; the Hadamard product is
the case `k = 2`, `f = product`.

Scope:

- kernels: TreeACI `tree_elementwise_batched` for a general `f`; TreeACI or
  tree RSI for products. Tree RSI is Hadamard-only by design (#907), so an
  engine that supports only products must be rejected at compile time for
  any other `f`;
- the projector rule: output projectors are the nonempty intersections of the
  `k` inputs' projectors, with paired indices of distinct identity mapped to
  one identity; whether unpaired axes are broadcast is decided in the design
  record;
- split signal (decided 2026-11-09): an output patch is split when the
  engine reports a rank reaching the patch cap (equality counts), the same
  saturation rule as M6a, not on the engine's convergence flag;
- engines receive an explicit execution context; no route through
  `global-defaults`;
- the exact, unpatched `treetn::hadamard` stays as a reference and test
  oracle.

Prerequisites: M6a's prefix-tree projector index (the intersection enumeration
grows as `N_1 * ... * N_k`), and a design record for M6c.

Open questions for that design record:

1. Acceptance: whether a patch result is accepted through a mandatory
   caller-supplied validation callback, an optional one, or a library
   sampled check.
2. Driver: whether M6c shares the project-first driver of M6a with only the
   kernel swapped, or has its own. This decides whether M7 parallelizes one
   driver or two.

Status: not implemented. The design record
[tree-patching-elementwise.md](./tree-patching-elementwise.md) answers
both questions above, approved on 2026-11-10: a library M3 measurement on
`f(x_1, ..., x_k)`, and M2's driver with a per-patch engine seam. A patch
that fails its measurement also splits, inputs share one site space (no
broadcasting), and the kernels get session-scoped entry points in their own
crates. It also revises the projector rule above:
intersections are the layout of products only; for a general `f` the output
must also cover regions where an input has no patch, since `f(0, ...)` need
not vanish. Implemented on 2026-11-10: the driver seam, structural splits,
input restriction, the `ElementwiseInterpolator` contract with a pointwise
adapter, and `patched_elementwise` with serial, lanes, and MPI entries,
tested on a degree-3 star against a pointwise oracle (the MPI entry is
compiled, and runs only in the MPI smoke test); and the TreeACI and tree
RSI adapters, tested through `patched_elementwise` against the dense oracle
for a product and a nonlinear `f` (TreeACI) and for a product (tree RSI).
Under L2 the driver now measures an `ErrorNotMeasured` run below the cap
like a converged one, so tree RSI patches are accepted on the measurement.
Open: the benchmark.

Exit: tests on branched trees against a dense oracle, for a nonlinear `f`
through TreeACI and for products through TreeACI and tree RSI; a benchmark
against the unpatched element-wise operation at matched measured accuracy,
on a workload chosen under the M9 rules.

### M7. Shared-memory parallel execution (L)

Patched Fourier's level-coupled scheduler has a separate
[parallel merge-refine proposal](./merge-refine-parallel-execution.md) (#1497).
It records the prerequisite, arithmetic-order and resource decisions for
maintainer review before an `_on_lanes` implementation.

Outcome: interpolation and contraction run patch-parallel on one node with
reproducible results.

Scope:

- Hataori Rayon domains supplied explicitly by the caller, following
  [adaptive-tci-parallel-execution.md](./adaptive-tci-parallel-execution.md);
  Hataori becomes an optional dependency of `tensor4all-partitionedtreetn`;
- dynamic scheduling of patches with very different costs;
- parallel contraction over independent output-projector groups (M6a; also
  M6c if it shares the M6a driver, an open M6c question);
- the pinned reference scale of M3, so acceptance does not depend on
  execution order;
- a documented outer/inner parallelism policy.

Accepted generic-path prerequisite (M3 open question 8):
(c) raw kernels of `TreeTNCachedEvaluator` for site-free nodes (`f64`/`Complex64`)
is **done** ([#1559](https://github.com/tensor4all/tensor4all-rs/issues/1559));
(a) pairwise positional generic contractions in `TreeTNCachedEvaluator`
(multi-site nodes and `f32`/`c32`) is **done**
([#1561](https://github.com/tensor4all/tensor4all-rs/issues/1561)). Together
these remove generic-message overhead for site-free nodes and make
`TreeTNCachedEvaluator`'s generic path independent of N-ary planner choices;
both were kept as local M7 work by the 2026-11-27 decision in
[#1497](https://github.com/tensor4all/tensor4all-rs/issues/1497#issuecomment-7229306374).
They are not evidence of a continuing default-planner defect.

Completed upstream step (b): [tenferro-rs#2014](https://github.com/tensor4all/tenferro-rs/pull/2014)
closed [tenferro-rs#1963](https://github.com/tensor4all/tenferro-rs/issues/1963).
The pinned `5df83672` plans default non-annealing N-ary calls with a
deterministic greedy. The restored generic-path fresh-thread regressions pass
on their `f64` fixtures; other layouts/dtypes and two-process execution remain
unverified. #795 closed the tracking/test gap through #816, not the planner fix.

The planner tie is no longer a live prerequisite for the patched Fourier
transform's level-zero stored-patch applications, which use zip-up's N-ary
`T::contract`, not `TreeTNCachedEvaluator`. General merge-refine product terms
use `partial_contract` instead. The Fourier argument remains labelled
code-reading until #1497's Fourier cross-lane and operand-sequence test runs;
#1528's interpolation tests do not discharge it.

Exit: parallel and sequential runs produce identical partitions for fixed
seeds and deterministic callbacks; scaling is measured on M9 workloads.
Determinism scope (M3 open question 9): bitwise identical on the same machine
and build across threads and thread counts, and across processes once a
two-process CI test passes; no cross-machine promise.

### M8. Distributed execution (L)

Outcome: opt-in MPI execution for large workloads: a versioned wire format for
`TreeTN`/`IdxTensor` patches, patch ownership by projector prefix, and
collective entry points matching the Hataori MPI conventions. The M3
determinism scope makes no cross-machine promise, so M8 states its own
determinism contract.

Exit: an MPI smoke test and a multi-rank benchmark.

### M9. Validation and benchmarks (continuous)

- Correctness against dense or independently converged references.
- Workloads matched to real downstream use; every runtime comparison is made
  at matched measured accuracy.
- Each benchmark starts only after the component producing its inputs exists
  on the branch.
- The M5 overpatching measurements (moved here from the M5 exit on
  2026-10-04), after the checkpoint review.
- Known risk to track: downstream TreeTCI runs on topologies with junction
  nodes have been observed to be much slower than on chains at low
  temperature; this affects tree pQTCI and must be profiled once M2 exists.
- Corner-localized misses: addressed by the patch L2 estimator. The default
  `L2Estimator::ResidualTt` approximates the residual `f - TT` with the patch
  engine, starting its global pivot search from the patch corners and edges
  and from the largest residuals of a uniform sample, and accepts on the
  residual TT's norm (with the uniform Monte Carlo estimate as well when the
  residual run saturates); `L2Estimator::UniformMonteCarlo` keeps the uniform
  estimate, which can miss such a feature
  ([estimator contract](./tree-patching-error-contract.md#patch-l2-estimators);
  regressions in `tests/heavy_adaptive_l2_corner_miss.rs`, scheduled heavy tests).

### M10. Bindings (deferred)

C API and Tensor4all.jl exposure after the Rust API stabilizes, tracked in
their own issues.

## Dependencies

```text
M0 ──► M1 ──► M2 ──► M3 ──► M4 ──► M5 ──► Checkpoint review
                      │                          │
                      └──────────► M7 ──► M8     ▼
M6a (independent of M1/M2; starts after the checkpoint) ──► M7
M6a ──► M6c (prefix-tree index; own design record)
Checkpoint ──► M6b for interpolation outputs; M3b ──► M6b for algebra outputs
M9: continuous, each item gated on its producer
M10: deferred
```

## Non-goals

- Changing the TreeTCI or TreeACI algorithms themselves.
- Topology changes between patches; all patches share one named tree
  topology.
- Weighted or non-L2 norms in reconstruction.
