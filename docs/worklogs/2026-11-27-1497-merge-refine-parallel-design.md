# Merge-refine parallel design and serial baseline (#1497)

## Decisions

- The [design](../design/merge-refine-parallel-execution.md) defines incoming
  region jobs as incoming `(spectator, per-axis prefix)` map entries, not final
  outputs, leaves or terms. The smallest single-root/no-spectator two-bit Exact
  fixture asserts work-item counts `[1,2,4]`, four final regions and known DFT
  values `[0.5;4]`; its diagnostic trace records incoming widths `[1,2]`.
  It validates the definition, not a performance need.
- The [original baseline](../experiments/1497-baseline/README.md) has whole-region
  width one in every completed case. Defer that executor until a relevant
  repeated workload supplies both cost and independent width. Leaf-only
  execution remains optional rather than the committed next implementation.
- The [finer diagnostic](../experiments/1497-merge-granularity/README.md) at
  integrated #1407/#1511 source `5fbd73e5` passes the parent-work need screen:
  eligible addition-parent shares are median 30.0% in R4 and 74.8% in R6,
  with maximum same-probe widths 35/38. R6 also has two axis candidates in
  one region decision. These serial costs establish no speedup or safe
  concurrent memory admission.
- The [integration plan](../design/merge-refine-parallel-integration-plan.md)
  now prioritizes designing input-parent jobs inside a single child probe.
  It spells out one-pass grouping, original sibling folds, ordered scalar and
  counter replay, canonical errors, child/admission barriers, engine ownership
  and aggregate memory. Review that contract before extracting a serial seam
  or implementing lanes. Fixed engine teams cannot borrow idle peer engines.
- #1407 merged as `9ddffd17`, including #1511's typed output-region API. All three
  merge policies are tested through both scheduler and Fourier frontend;
  selected coverage counters share one private seam, and rejected probes do
  not add selected cuts. Tolerance retains canonical `RetainedWork` admission.

## Verification conclusions and constraints

- All fourteen original-baseline processes are CLEAN; seven complete and seven fail or
  time out. The failures are retained with their actual stage and resource cap.
  The IR feasibility observation does not establish a repeated timing gate.
- The temporary profiler preserves the numerical source calls and order.
  Profiling off/on produces identical reported non-time observables on the
  full-grid M6a check. This is not a coefficient-level or lane-equivalence proof.
- The diagnostic M6a reader handles the existing public lazy result instead of
  assuming `into_partition()` must succeed. Original preflight failures and
  both diagnostic patches are retained for review and reproduction.
- The reproduction helper reconstructs all fifteen recorded Rust source/lock
  files exactly in a disposable checkout; the portable IR manifest resolves
  there. Main-matrix binary/source hashes were checked before removing the
  task's instrumentation. Production Rust, root manifests and root lockfile
  are unchanged. The active task target is retained for reproducibility.
- Baseline API inventory completeness, source consistency, Python syntax,
  formatting, links and deterministic repository-rules checks are the local
  validation scope. No new lanes API, AD claim or parallel speedup is asserted;
  maintainer agreement is still required before implementation.
- The finer campaign retains twelve processes: six formal matrix processes,
  three accepted controls and three initial controls. Eleven are CLEAN; the
  first counts-only tiny fixture passed numerically but was CONTAMINATED
  (4.1% foreign CPU against 3%). The entire preflight was rerun unchanged
  before the formal matrix. All six formal processes are CLEAN and complete.
- Finer off/on controls match all reported non-time fields. All parent
  item/addition counts, public addition totals and nested durations reconcile.
  `verify.py` checks controls, all frozen controller/protocol/helper/patch pins
  and source/binary hashes. Both independent patch application and generation
  reproduce all eight captured source hashes at `5fbd73e5`. Owned disposable
  checkouts are removed after verification; the active build cache is retained.
- The review branch includes later main updates through `9ddffd17`. Historical
  baseline evidence remains tied to `8ce72e4e`; it is not re-timed evidence for
  those interpolation/evaluator/cache changes.


## Cross-provider review follow-up

The measured `5fbd73e5` and merged #1407 have identical consumed crates,
benchmarks and lockfile. The plan now inherits that settled policy contract.
All completed cases retain one final region: no split was selected, and output
keys never re-join. Wider cases require selected splits or initial spectator
cells; their realistic repeated cost remains unmeasured. The synthetic test's
work-item/final-value assertions are distinguished from the direct width trace.
The IR source repository is private, limiting public reproduction.

## November 30 region decision

The [accepted downstream baseline](https://github.com/tensor4all/tensor4all-rs/issues/1497#issuecomment-7286177037)
adds a merge-dominated, four-spectator-cell workload. The
[maintainer decision](https://github.com/tensor4all/tensor4all-rs/issues/1497#issuecomment-7275542014)
selects region fan-out as the next adaptive change. The
[sequencing decision](https://github.com/tensor4all/tensor4all-rs/issues/1497#issuecomment-7284576670)
puts the separate fixed-layout butterfly (#1566) first in merge order.
The earlier width-one and parent-granularity results still apply to the
inputs they measured.

The [region proposal](../design/merge-refine-parallel-execution.md#parallel-incoming-regions)
validates speculative results with the largest local admission counts across
all attempted candidates. Validating just the selected counts misses limits
that would stop a losing probe early. A shared serial retry also preserves
the ordered dropped-error fold for nonzero norms. Exact-zero drops can keep
the worker result. A byte reservation caps overlap because a fixed batch
count does not account for high-rank transient buffers or buffered results.
Serial fallback preserves results when the speculative reservation is too
small. The retry rate on drop-heavy inputs, the coverage of owner-supplied
allocation bounds and the dispatch costs remain open. The proposal needs
serial-equivalence tests before numerical or performance claims about
lane execution.

## Serial region trial

The shape pass and pair count remain level-wide. A private region entry
groups the fallible budget and child-limit checks with candidate selection
in canonical order. Candidate evaluation receives the retained prefix
separately from its immutable inputs so allocation and candidate costs
stay independent of admission.

The same small serial fixtures pass before and after the extraction. They
pin split keys, stored values, kept error bits, and attempted-work counters.
Moving child-limit validation ahead of the ordered region trial loses the
earlier typed error. Resetting the retained item prefix admits a split
that should fail at its second child. The corresponding tests fail with
those temporary changes. Engine migration, byte reservations and
parallel equivalence remain separate implementation work.

A post-merge review found that the prefix fixture did not pin shares: its
only dropped norm sat far below every share, so a share that also divided
by the retained item count passed every tolerance test. The fixture's small
contribution now merges to 1.875, just under the joint share of 2, and that
mutation fails `tolerance_prefix_changes_admission_only` at `previous = 1`.
`tolerance_candidates_ignore_the_prefix` evaluates every candidate directly
with prefixes 0, 1 and 2 and requires identical children, incurred errors,
parameters and charges. Its two fixtures merge to 1.875 and 2.125, 1/16
below and above the joint share, so a share that shrinks or grows by more
than 6.25% with the prefix fails it; multiplying the share by
`sqrt(1 + retained.items)` does.
Starting later probes from the incumbent's ledger and not carrying the
prefix to the next region also fail these tests. The first-fault test now
uses the planned name `tolerance_keeps_first_region_fault`.

## Explicit numerical operations for a region

The region trial borrows a single numerical route for restriction, pair
addition, norm evaluation, truncation and residual measurement. Multi-node
session addition uses TreeTN's explicit binary sum. Session truncation
restores the original support, and the adaptive and uniform paths share
the explicit difference-norm implementation. The caller's session stays
borrowed throughout each trial, including rejected probes.

The branching fixture exercises both real and complex values while another
thread reserves the global backend. It verifies the dense result, actual
compression, and the zero contribution dropped in one child. A temporary
global norm fallback fails the routing test.

## Exact leaf application on a caller-owned engine

The explicit serial entry takes a host engine. The Fourier front end uses it
to pin the preimage scale and construct the operator. The adaptive scheduler
then uses it for operator fusion, the amplification norm, exact leaf zip-up,
spectator normalization, and the level trials. The uniform and adaptive
schedulers share the explicit exact leaf kernel and the balanced tree-block
guard from #1572. Canonical patch order feeds the same adaptive driver and
error ledger used by the existing entry.

The Exact-only entry points first used a `_with_engine` suffix, while the
base names still served Measured and Certified applications. The explicit
path rejects tracked inputs before numerical preparation. The suffix did not
survive review; see [Final public names](#final-public-names).

The Fourier routing fixture holds the global backend while running with
real and complex inputs. It includes a non-monotone axis, an overlapping
spectator grid, a nonunitary amplification norm, output selection, and
tolerance probes. It checks ordered projectors, work counts, and the retained
result against a small dense DFT. Bitwise serial/lane comparisons and the
aggregate memory admission contract belong to the region dispatch stage.

## Synchronization with current main

Main added structured implicit-identity summation while this branch added the
explicit-session addition path. The resolved implementation keeps the
implicit-identity summation route and sends ordinary multi-node sums through
TreeTN's explicit binary sum on the caller's session. This preserves the new
main behavior without routing ordinary session sums through the global backend.

## Measured and certified leaf applications

The explicit-engine scheduler measures a truncated image against the exact
image using the same engine for both applications and the difference norm.
Naive, Zip-up, Fit, and SRC use their explicit TreeTN kernels. SRC was first
rejected on the scheduler entries while its session route was tracked by #1592;
with session SRC on main (#1594, #1618) the rejection was lifted in #1608.

Measured application also supports partial operators with spectator sites.
Session contractions apply uniform structured identity factors by index
substitution, including SRC's multi-factor contractions, which absorb a
private identity into its neighbour before contracting; Zip-up and Fit skip QR edges incident to those identity nodes so
the sweep never tries to absorb a structured identity into a dense factor.

Certified application shares the chain sweep, rank decisions, error
allocation, and allocation estimates with the existing route. The explicit
sweep keeps three-operand contractions together and uses the caller's session
for canonicalization, Gram factors, projections, and norms. For a partially
covered chain, the compact identity factors pass through each local block by
index substitution. The unswept-side QR factors use the MPO's input gauge
when these identities are present. The weighted error identity uses the
same gauge and does not require the preliminary MPO canonicalization.

The scheduler pins the certified budget before applying leaves and uses the
existing error ledger for both modes. The per-leaf certified memory estimate
is a different contract from the aggregate budget needed for region dispatch.

## Final public names

The [maintainer decision](https://github.com/tensor4all/tensor4all-rs/pull/1607#issuecomment-7432197199)
follows section 6.2 of the explicit-engine design: a migrated function keeps
its base name, takes `exec` last, and loses its implicit twin in the same
change, so downstream callers migrate once. `schedule_merge_refine`,
`ReconstructionTarget::from_partition` and `patched_fourier_transform` now
take the engine, and their implicit-backend forms are removed. #1607 was
folded into #1608 so `main` never exposed a `_with_engine` name.

Tests that compared the engine route with the removed implicit route now
compare against independent references: the dense operator application or
DFT, the reported error bound, and, where a past bug changed only the stored
bonds, the bond profile and parameter count the implicit route produced.

Removing the implicit route exposed two differences that the route-to-route
comparisons had hidden. First, the host session refuses compact operator
tensors instead of densifying them, while the implicit route accepted a chain
of compact diagonals; a uniform identity filling a spectator node is still
applied in compact form. Second, Measured Zip-up with a spectator identity
keeps that node out of its QR sweep, so its rank-one truncation of a
three-site leaf differs from the implicit kernel's (per-leaf errors of 1.69e-2
against 1.30e-2 in `spectator_splits_charge_each_original_application_error_once`).
The scheduler still charges each leaf's measured error exactly once; that
test now measures its reference with the session kernels.

## Gap and multi-site spectator nodes

The cross-provider review of the folded head found three spectator
geometries that the session kernels refused while the implicit route
accepted them. Removing the implicit forms made each a regression of the
public entries:

- a two-node chain with one spectator under truncated Zip-up or Fit;
- a gap (Steiner) node between operator nodes under Naive, Fit and SRC;
- a multi-site spectator node under SRC.

The scheduler showed the gap case: patched Fourier on selected sites s0 and
s2 with Measured Naive failed. The identity filling a gap node is
`delta(in, out) * delta(left, right)`, and its two classes meet different
factors, or none. The session absorption now applies each class on its own.
It renames a leg of the dense factor holding the other leg. When neither leg
meets a factor, it bridges with a dense identity in the delta's scalar type,
but only if another class of the same delta was renamed; a delta met by no
renamed leg is still refused rather than densified. The factors the delta
joined are then joined pairwise. Zip-up's two-node final block goes through
the same multi-factor path when it holds an identity node.

The review's Fit-gauge finding did not reproduce. A Fit without truncation
on unconditioned chains and degree-3 trees with spectator leaves matched the
Naive result to 1e-15 with consistent norms.

While checking the review, SRC results were found to carry Unitary metadata
that their tensors do not satisfy, on `main` as well and without spectators.
`norm()` then disagrees with the dense norm. That is #1635, outside this
change.
