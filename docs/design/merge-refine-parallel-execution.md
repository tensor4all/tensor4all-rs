# Parallel merge-refine execution

## Parallel incoming regions

The [adaptive scope decision](https://github.com/tensor4all/tensor4all-rs/issues/1497#issuecomment-7275542014)
selects candidate (b), which runs the incoming regions of one merge level on
caller-owned CPU lanes. The [sequencing decision](https://github.com/tensor4all/tensor4all-rs/issues/1497#issuecomment-7284576670)
puts the [fixed-output-layout butterfly](https://github.com/tensor4all/tensor4all-rs/issues/1566)
first in merge order and keeps this design in review in parallel. The
butterfly has its own public entry point and static schedule. Reconsidering
the adaptive stopping rule is a separate decision after (b) lands.

A region is the `OutputKey` entry described in
[the baseline](#what-the-baseline-establishes). Each region keeps its serial
sibling, term, child and candidate order. Finish the current level before
planning the next. Level-zero operator applications run serially for this
slice. Parallel leaf applications and splitting the work inside a region
each have their own implementation scope.

The [accepted production baseline](https://github.com/tensor4all/tensor4all-rs/issues/1497#issuecomment-7286177037)
is the [uncapped downstream sweep](https://github.com/tensor4all/tensor4all-rs/issues/1497#issuecomment-7285309825)
with `2 × 30` spectator bits and `rtol = 1e-5`. It generally exposes four
incoming jobs per merge level. The sole reported splitting case (1D 128,
`L = 1`) starts with four jobs and returns six regions. Six is the width
those outputs could give a subsequent level if it ran. The 4–6-region
range is a workload-specific width bound, and the sweep measures serial
execution. The 2D `16 × 16`, `L = 2` run reports an output bond dimension
of 1,718, a transient dimension of 1,722 and 7,157 MiB process peak RSS.
That RSS motivates the memory cap below. Sizing a region reservation
requires allocation bounds from the operations in its call chain.
For uniform-layout workloads, #1566 addresses the high-rank unsplit
intermediate directly. The original single-region M6a runs still describe
width-one workloads.

The following proposal was checked against `99c9a6be`. The first lane slice
dispatches `MergePolicy::Tolerance`. Exact and RankGoal retain their serial
level runners through the shared schedule. Both use a different level
accounting path in [`schedule.rs`](../../crates/tensor4all-partitionedtreetn/src/reconstruction/schedule.rs).
Stage-zero coverage validation and `output_regions` resolution stay in the
shared front end. Grouping by `item_sites` is a separate
[#1498 decision](https://github.com/tensor4all/tensor4all-rs/issues/1498#issuecomment-7230285776).

### Region evaluation and admission

Use the same region trial for the explicit serial and lane paths. Preserve
the current shape pass and budget calculation in
[`tolerance::advance`](../../crates/tensor4all-partitionedtreetn/src/reconstruction/schedule/tolerance.rs).
Finish the whole-level `merge_shape` pass and checked `total_pairs`
reduction before dispatch. Within each job, evaluate its fallible budget
and `child_limit` setup before `choose`. Setup and choice return one
ordered outcome, so a later setup failure cannot preempt an earlier
choice failure.

**Prefix invariant.** A trial reads the incoming `RetainedWork` prefix
only in checked `prefix + local <= limit` comparisons at
`RetainedWork::include`. Local item and term totals are nonnegative and
increase within a candidate. The shape pass, region/child shares, child
key limits and axes eligible for probing depend only on the current
inputs and options. A policy that needs the prefix elsewhere takes the
serial path.

The region and child shares depend on the level allowance, shapes and
requested child keys. `RegionTrial::choose` tries the required unsplit
candidate, the eligible single-axis candidates and then the joint candidate
when the passing axes warrant it. Keep those calls in their existing
order. Each candidate starts with the same incoming `RetainedWork` and
checks the cumulative item and term counts after each child. The selected
candidate supplies the prefix for the next region. A limit can reject a
split, change the passing axes and prevent a later probe from being run.

1. Admit consecutive jobs in `OutputKey` order under the
   [in-flight byte cap](#aggregate-in-flight-memory), up to one job per
   lane in a batch. Each job borrows its immutable region input and runs
   the trial with an empty incoming `RetainedWork` and local counters. It
   retains the selected children, the selected candidate's local item and
   term totals, and the greatest local item and term totals seen at
   admission checks across **all reached candidates**, including probes that
   lose. Track these two maxima as scalars as the serial candidate runs.
2. Consume the batch in `OutputKey` order. Adopt a successful result when
   it had no resource rejection or nonzero drop, and checked additions of
   the real incoming prefix and both local maxima fit the corresponding
   limits. This proves that every reached admission check would have
   passed with the real prefix. The same checks then admit the same
   candidates, so the same axes pass and the same joint probe, if any, is
   reached. Advance the real prefix by the **chosen** candidate's local
   totals.
3. If the proof fails, a worker returns an error, or the byte cap defers
   a trial, discard that result and all later uncommitted results in the
   batch. Rerun the region on the coordinator using the actual counters
   and prefix while only the ordinary serial level state is live. A
   required candidate may fail and an optional probe may stop partway
   through its children. The serial trial preserves the exact failing
   check, typed error payload and counters for work before an optional
   probe stops. On success resume batching at the next region. A confirmed
   typed error ends the level before any more work is submitted.

For a reused result, add the local integer increments with checked
arithmetic and take the maximum of `max_transient_bond_dim`. Stage the counter
update before publishing the result. If the checked update fails, use the
same serial retry to preserve the first failure. Each child's `incurred`
value stays in the original local fold. Only selected child components
enter the level ledger, with the existing `hypot` fold in output-key order.
The diagnostics still count work from probes the serial trial attempted.
`dropped_error` is a schedule-wide floating-point fold. A worker records
whether any dropped norm was nonzero. Exact-zero drops increment the
integer counter and leave the nonnegative floating accumulator unchanged.
A nonzero drop takes the serial retry, which preserves the order of the
floating additions without a per-region event buffer. Measure how often
that retry occurs before considering a reusable buffer.

### Execution engines and cancellation

The lane entry takes caller-owned `TenferroLanes` and a separate
`exec: &mut dyn ExecutionEngine` parameter last, following
[the explicit-engine convention](./explicit-engine-migration.md#62-parameter-shape).
The coordinator borrows `exec` on the calling thread for preparation,
level zero, serial levels and retries outside the worker batch. A one-lane
call or a level with at most one region goes directly through this path
after ordinary validation. It starts no worker threads. A worker borrows
its own provided CPU engine. All used engines have the same serial CPU
profile. The explicit serial reference, coordinator retries and workers
use a single numerical implementation and the same factorization kernels.
The 1/2/4-lane bitwise contract applies on that route, on one machine and
build. Compare against the legacy eager route separately during the
migration and resolve any difference in truncation decisions before
enabling a profile.

Reuse concrete `Session` primitives privately where they implement the
consumed path. The following owner-level gaps must be closed before
enabling region dispatch:

- Pass the supplied engine through Fourier operator construction, level-zero
  application and normalization, including the exact, measured or certified
  application routes the entry exposes. The
  [Fourier front end](../../crates/tensor4all-quanticstransform/src/patched_fourier.rs)
  currently invokes the implicit scheduler.
- Reuse session projection and remasking. Route multi-node binary addition
  through the explicit exact-sum/direct-sum path with the same validation
  and operand order. The current
  [`add_on_session`](../../crates/tensor4all-partitionedtreetn/src/subdomain_tree_tn.rs)
  delegates multi-node inputs to the legacy add. The explicit exact-sum
  seam is available in the same file.
- Pass the engine through norm checks, truncation and the residual in
  [`truncate_toward_allowance`](../../crates/tensor4all-partitionedtreetn/src/reconstruction/engine.rs).
  The residual uses explicit scaling, direct sum and norm on its TreeTN.
  Remask the candidate through the explicit constructor. A shared
  truncation body is necessary because the session and legacy eager
  factorization paths can round differently.

Validate runtime and placement compatibility at the owning boundary.
The explicit serial and lane entries reject tracked operands up front
with a typed error because their consumed direct-sum primitives require
untracked values. Keep the existing implicit entry's behavior. Speculative
values stay local until the coordinator adopts them.

Use the result-as-data rule from
[`lanes_map.rs`](../../crates/tensor4all-partitionedtreetn/src/partitioned_tree_tn/lanes_map.rs)
and [#1556](https://github.com/tensor4all/tensor4all-rs/pull/1556). Drive a
batch through Hataori's `Lanes::run` so callbacks can see `LaneControl`.
Place one job and one result slot per active lane in contiguous buffers.
A lane with no slot returns without numerical work.
A region's setup or numerical error occupies its slot as an ordinary
outcome. Join before consuming those outcomes in `OutputKey` order. On
a confirmed typed error, drop later outcomes and submit no further work.
For executor cancellation or a peer panic, poll `LaneControl` before
starting each candidate and child. An in-progress kernel can finish.
Executor failures use `LaneFanOut`; the executor joins lanes before
returning a failure or resuming a panic.

### Aggregate in-flight memory

The caller supplies `max_in_flight_bytes` for batches of two or more
regions. This cap controls scheduler-managed tensor payload and
operation workspace while work overlaps. The coordinator compares the
cap with the checked sum of the resident incoming and next level and
the reservations of all active jobs, covering temporary allocations,
their live incumbent and probe, residual work, and outputs buffered
through the join. Conservatively counting shared payload more than once
is valid. Report process RSS separately to capture allocator retention,
thread stacks and other process memory.

1. Before starting a batch, derive per-job reservations from allocation
   bounds provided by the owning operations and take the largest
   consecutive prefix that fits. Reserve for known allocations and
   completed output. For later data-dependent stages, the job may use
   any free capacity in its reservation or defer under step 2. A single
   job, exhausted cap, unknown resident total, or unavailable bound for
   the initial reservation uses the direct serial path for the next
   region. Overflow and saturated estimates count as unavailable.
2. Within each job, check its remaining reservation before an allocating
   step, including backend scratch and any newly retained output.
   `TreeTN::estimate_exact_sum_bytes` sizes the sum payload. The owners
   of projection, direct sum, factorization and residual evaluation must
   also bound their extra live buffers and workspace. If an operation
   cannot bound its allocation before it starts, defer that job to the
   coordinator. Exhaustion is a private scheduling outcome and does
   not enter the optional probe's `ResourceLimit` handling. Checking RSS
   or the result size after the kernel returns is too late.
3. Keep each completed result charged until it is dropped or reclassified
   as resident in the next level. Charge any workspace kept live by
   the operation owner to the next batch's resident state as well.
   Before a serial retry, release the uncommitted
   results for that and later regions. Recalculate reservations before
   the next batch from the resulting resident state. The original
   serial resource checks apply on all serial paths, including one
   lane and retry. The in-flight cap only reduces concurrency, so a
   region too large to speculate can still succeed serially under
   the ordinary limits. It never introduces a public resource error.

### Review and verification

First extract the serial trial and accounting seam. Compare the old and
extracted paths before adding worker dispatch. The earlier leaf-application
branch can supply parts of the explicit application migration.

The implementation must add the following acceptance tests. The test names
listed here are planned.

- Add `merge_refine_multi_node_uses_only_supplied_engines`. Hold the global
  backend while a branching TreeTN fixture exercises multi-node addition,
  truncation, remasking, norm and residual on the explicit serial and lane
  paths. Include a tracked-input refusal test before numerical work.
- Compare the explicit serial reference with 1, 2 and 4 lanes. Check stored
  tensor bits under consistent internal bond renaming, selected children,
  counters, error-ledger fields and coverage metadata. Include one spectator
  cell, multiple spectator cells with observed concurrent jobs, a selected
  split, an `output_regions` filter, and both `Complete` and
  `ZeroForMissingLeaves` coverage. Exercise `f64`, `Complex64` and supported
  32-bit profiles under the same kernel path, including a forced serial
  retry near a truncation decision boundary.
- In `tolerance_prefix_changes_admission_only`, vary the incoming prefix with
  both limits slack and compare shapes, shares, child limits, candidate
  order and selected output. In `tolerance_retries_losing_probe_peak`, make
  a losing probe exceed the remaining cap with each limit binding in turn.
  Check the early stop, joint eligibility and accounting against serial.
  Compare an exact-zero drop's counter and unchanged
  `dropped_error` bits. Check two nonzero `2^-53` drops with a prior
  `dropped_error` of `1.0` to distinguish the ordered fold from a subtotal.
- In `tolerance_keeps_first_region_fault`, trigger a mandatory `ResourceLimit`
  in an earlier region and a setup or numerical fault in a later region.
  In parallel runs, make the later fault finish first. At 1, 2 and 4 lanes,
  assert the earlier variant and payload with the actual
  prefix, pre-fault counters in the trial fixture, a complete join, and no
  subsequent dispatch. In `tolerance_prunes_unreachable_worker_error`, make
  the actual prefix stop an optional single-axis probe partway through its
  children. Assert that the speculative error in the now-unreachable joint
  probe is discarded and that the final reply and attempted-work counters
  match serial.
  Test executor failure and peer-panic cancellation separately.
- In `tolerance_batch_cap_preserves_serial_result`, instrument reservations
  before allocation. Include skewed job sizes, resident and completed
  outputs that reduce the available bytes, a workspace check that defers a
  job, and an unavailable or overflowing bound. A region whose bound fits
  alone must succeed identically at 1, 2 and 4 lanes even when it cannot
  overlap another job, with no scheduler heap allocation per region slot.

After implementation, measure the one-lane overhead, four-lane elapsed time,
retry frequency and peak RSS on a representative four-cell workload. Keep
a single-region case as a non-regression control. Use a reviewed protocol
and the repository's measurement gate. The downstream observations are
serial baselines.

## Earlier proposal and decisions

The first proposal for [#1497](https://github.com/tensor4all/tensor4all-rs/issues/1497)
and the following sections record the original diagnostics and implementation
options. The current decision is recorded in the
[region design](#parallel-incoming-regions).
The serial baseline is `8ce72e4e`; its numerical sources match the initial
inspection at `379868e0`. Hataori is pinned to `092eecdd`, tenferro to
`5df83672`. No `_on_lanes` implementation is included. Maintainer agreement
precedes implementation, as the issue requires.

The [serial evidence](../experiments/1497-baseline/README.md) changes the
initial decomposition proposal: jobs for whole incoming regions have width
one in the measured completed schedules, even with many input leaves.
That scheduling unit cannot distribute their dominant merge work. Leaf
applications remain independent; the region result does not say otherwise.

The [finer serial investigation](../experiments/1497-merge-granularity/README.md)
is complete at integrated #1407/#1511 source `5fbd73e5`. Input-parent work in
child probes with multiple addition-bearing parents occupies median 30.0%
(R4) and 74.8% (R6) of Fourier time; observed same-probe widths reach 35 and 38.
Both passed the declared need screen. At that point the proposal prioritized
the input-parent seam, kept leaf-only execution optional, and deferred
whole-region lane execution pending a repeated workload with costly region
jobs and width above one. The tiny multi-region example established the
count's meaning. Parallel speedup remained unmeasured.

| Issue question | Proposed answer | Reason and trade-off |
| --- | --- | --- |
| Unit of parallelism | The original recommendation prioritized input-parent work within one child probe. Candidate-level and leaf-only work were alternatives. | Leaves are independent, but their R=6 share was small. The M6a runs had whole-region width one, while finer parent costs passed the need screen. |
| Accuracy allocation | Preserve the existing allocation and arithmetic order. | Application budgets and each level's share can be fixed before its numerical work. Workers need no peer's measurements. |
| Sum/report order | Keep source, sibling, term and scalar-fold orders. | Sorting completed outputs alone cannot preserve intermediate truncation decisions or the next level's budget. |
| M7 prerequisite | Design now; expose lanes only after the consumed numerical paths are deterministic and engine-explicit. | A cached-evaluator topology/dtype allowlist alone does not prove application, QR, SVD or residual determinism. |
| Memory | Bound submitted work with a window; retain each application's existing limit. | This controls concurrency and buffered outcomes. Per-application estimates do not bound process memory or retained outputs. |

The [integration plan](./merge-refine-parallel-integration-plan.md) lists
owners, blocking contracts and acceptance evidence. In particular,
[#1407](https://github.com/tensor4all/tensor4all-rs/pull/1407) merged as `9ddffd17` with merge policy, accounting and resource admission.
Its head `5fbd73e5` is the measured source; all consumed crates, benchmarks
and the lockfile are identical at that head and merge. Preserve those settled
semantics when designing the parallel merge seam.

### Code-level answers at `281f5122`

This section checks the five issue questions against `main` at `281f5122`
(tenferro pinned at `5df83672`). Paths are relative to
`crates/tensor4all-partitionedtreetn/src/reconstruction/` unless named.
One finding corrects the prerequisite stated in #1497: see question 4.

**1. Unit of parallelism.** Leaf applications are numerically independent:
the restructured operator, each term's center and exact-block check, and the
certified budget are all fixed before the first application
(`target.rs:591-629`). The loop body reads only its own term
(`target.rs:631-685`). Region bodies of one level share no tensors. Under
Tolerance they do share admission (question 2). Amdahl ceilings follow from the
CLEAN medians, assuming unlimited lanes and no dispatch cost. They are
upper bounds, not speedups:

| Case | (a) leaf share, ceiling | (b) region width | (b') input-parent share, ceiling | (a)+(b') ceiling |
| --- | --- | ---: | --- | ---: |
| m6a-r4-cap8 | 60.3% (98 leaves), 2.5x | 1 | 30.0% (≤ 35 per probe), 1.4x | 10x |
| m6a-r6-cap16 | 11.3% (118 leaves), 1.13x | 1 | 74.8% (≤ 38 per probe), 4.0x | 7.2x |
| ir-r8-cap64 (one run) | 37.6% (4 leaves), 1.6x | 1 | not measured | — |

Shares come from the [baseline](../experiments/1497-baseline/README.md) and
[granularity](../experiments/1497-merge-granularity/README.md) campaigns. Their
Fourier times agree within 1%, so the last column, which adds the two, is approximate.
Whole-region jobs, (b), have width one in every completed case in this table.
In the hottest R6 probe, the largest parent takes 16.9% of the parent time, which caps
that probe near 6x. Neither campaign is decision grade. Both are downscaled
(T = 0.1, caps 8/16). At the resolution of #1364 (R = 10, T = 0.01, 113 patches),
no serial merge-refine run completes: exact is killed at 12 GB, and certified
times out after 60 min. The serial algorithm is the first bottleneck there
(#1373, #1130). The original M6a investigation sought a completed serial
run of that workload with the leaf count and the phase split between leaf
application and eligible parent work. The downstream baseline above supplied
separate evidence for incoming region jobs.

**2. Budget allocation.** Every accuracy share is fixed before a level's
items run, so no item reads a peer's measurement:

- Rank goal: `charges` and `share` are computed from the whole incoming level
  before the region loop (`schedule.rs:1882-1900`). `spent` is accumulated during the
  loop (`schedule.rs:1946`, `1967`, `2002`, `2059`) but is read only after it
  (`schedule.rs:2095`), when it sets the next level's `remaining`. Exact
  uses share zero (`schedule.rs:1896-1897`).
- Tolerance: `total_pairs` and each region's budget come from whole-level
  shapes (`tolerance.rs:326-338`). A child's share is fixed from key and pair
  counts before its tensor work (`tolerance.rs:213-217`).

Two running quantities remain. `spent`, `incurred` and
`counters.dropped_error` (`schedule.rs:2543`) are binary64 sums in traversal
order. A parallel split must replay them in that order; worker subtotals do
not suffice. Tolerance admission `RetainedWork` carries from region to region
(`tolerance.rs:331`, `350`) and from child to child (`tolerance.rs:228`). A
`ResourceLimit` there drops an optional candidate (`tolerance.rs:250`). This is
a decision, not a float: a later region's chosen split depends on earlier
regions' retained work whenever `max_work_items` (default 4096) or
`max_terms` (default 2^20) binds. Fixing a per-region quota up front would
change serial results in exactly those cases. Keeping admission serial
changes nothing. No change to the allocation is needed.

**3. Order of sums and of the report.** The serial path is already free of
hash order:

- Leaves follow the canonical patch order: the metadata key with projector
  coordinates, ties broken by content digest. This is the order #1366 made public
  (`target.rs:126-133`, `subdomain_tree_tn.rs:156-212`).
  `application_error` is folded in that order (`schedule.rs:1804-1814`).
- Live work is `BTreeMap<OutputKey, BTreeMap<InputKey, Item>>`
  (`schedule.rs:1797`). The keys are derived-`Ord` prefix tuples
  (`schedule.rs:1074-1082`). Regions run in `OutputKey` order, then own, axis
  and joint candidates, then child keys in `child_keys` order.
- Sibling sums are a left fold in `InputKey` order
  (`schedule.rs:2401-2410`), paired by term index (`schedule.rs:2466`).
- Level components fold by `hypot` in `OutputKey` order
  (`schedule.rs:2088-2090`). Levels add in level order to `application_error`
  (`schedule.rs:2144-2149`).

That traversal is the canonical order. A parallel run must produce the same
tensors and replay the same scalar sequence. Sorting finished outputs is not
enough, because truncation decisions and the next level's share depend on
intermediate values.

**4. Dependency on the M7 prerequisite.** The roadmap's steps (c) and (a)
change `TreeTNCachedEvaluator` only. This call chain never uses it:
`CachedEvaluator` does not occur in `reconstruction/`, in
`tensor4all-quanticstransform/src`, or in `tensor4all-treetn/src/operator`.
Level zero contracts through the zip-up. At internal nodes it makes one N-ary
`T::contract` (`tensor4all-treetn/src/treetn/contraction.rs:1834-1843`,
`297-300`). Core labels its operands positionally
(`tensor4all-core/src/defaults/contract.rs:1230-1275`), and tenferro plans
them with `EinsumOptions::default()`
(`tensor4all-tensorbackend/src/tenferro_bridge.rs:269`). At the pinned
tenferro, default planning does not anneal and uses the deterministic greedy
planner (`tenferro-einsum/src/planning/tree.rs:49-57`, `207-215`;
tenferro-rs#2014, which closed tenferro-rs#1963). The planner tie that the M7
prerequisite targets therefore does not apply to this path.
[tree-patching-findings.md](./tree-patching-findings.md) records #1963 as
closed upstream by #2014. This is a code-reading argument; no cross-lane test has been run. Two
inputs remain unproven. The first is the operand order of each N-ary call: it
comes from a BFS over the graph (`contraction.rs:1706`,
`node_name_network.rs:492-502`), so it depends on node insertion order. The
second is the SVD/QR/GEMM kernels, which the error contract records as
thread-count dependent. Option (a) therefore need not wait for the
cached-evaluator steps, and a topology/dtype allowlist is the wrong gate. Its
gates are an explicit engine on the consumed path, which does not exist
today (`patched_fourier.rs:154-160`, `schedule.rs:1672-1680`; #1376), and a
cross-lane bitwise test at a fixed per-lane engine profile. That test covers
a chain, a degree-3 tree with a site-free node, and f32/c32. The certified
application stays chain-only (`application.rs:52-55`).

**5. Memory.** `memory_limit` bounds one certified application's estimated
working set (`tensor4all-treetn/src/operator/certified.rs:41-48`). The
scheduler passes it unchanged to every leaf (`target.rs:657`). The exact
path's #1279 guard refuses an oversized non-chain block before any
application (`target.rs:595-617`, limit `2^28` elements at `target.rs:804`). Both
are per application. With `q` applications in flight, the worst case is `q`
working sets plus the retained images, which serial already holds until the
loop ends (`target.rs:630`, `schedule.rs:1804`). At the 4 GiB default, `q = 3`
already admits 12 GiB of estimates. A single certified
application at R = 8 already peaks at 1.3 GB (#1373). In the measured M6a cases,
the merge phase sets the peak, not level zero (R6: 111.7 MiB after
applications, 888.8 MiB high-water mark). Parallel level zero therefore needs
the window `K` of the section on windows, memory and failures. Dividing
`memory_limit` by `q` would refuse inputs that fit serially.

**Implementation outline (idiom of #1495).** First, extract the serial stages
unchanged and compare them with the old function. Then add
`schedule_merge_refine_on_lanes` and `patched_fourier_transform_on_lanes`, in which:

1. Preparation (`target.rs:441-629`) runs once on one supplied engine.
2. Leaf applications run in windows of `K` canonical jobs over the lanes.
   Results are consumed in source order, so the fold at `schedule.rs:1814`
   is unchanged.
3. The level loop stays serial on one engine. Any later parent-level split
   replays the scalar events of question 2 in traversal order.
4. One lane uses the same code as several lanes; there is no
   `lanes.len() == 1` branch.

Tests that pin this, after `tests/adaptive_lanes.rs` and
`tests/routing_oracle.rs`:

- Lane counts 1, 2 and 4 with identical serial per-lane engines produce the
  same bits for every floating `MergeRefineReport` field, including per-level
  reports. They also produce equal counters and `work_items_per_level`, and
  bitwise-equal node tensors under a consistent renaming of bond IDs.
- The serial entry matches one lane only when the global engine has the same
  profile.
- The suite covers Exact, Measured and Certified application, Rank goal and
  Tolerance, and a Tolerance case where `max_work_items` binds and rejects an
  optional split.
- Leaf costs are very uneven: one leaf is empty or tiny, and `K` is below,
  equal to and above the lane count, with a partial last window.
- It runs on a chain and a degree-3 tree with a site-free node, with f64, c64,
  f32 and c32 data.
- A routing test makes the global defaults unavailable.
- Two failing leaves return the first failure in source order.

### What the baseline establishes

An **incoming region job** is one iteration over the incoming level's
`BTreeMap<OutputKey, BTreeMap<InputKey, Item>>`. Its `OutputKey` identifies a
spectator cell and one `(depth, prefix)` per coordinate axis. The job contains
all input items and retained terms for that key, its unsplit work, probes and
selection. It is not one leaf, term, child candidate, final output region or
a claim that its tensors cover the whole output grid.

For executed level `t`, define `W_t` as the number of keys in that incoming
map, before the transition. The diagnostic emits exactly one
`schedule/region` event per iteration, tagged with `level` and ordinal.
`largest_region_count` is `max_t W_t`, obtained by counting those events per
level. "Whole" describes the job's scope; "completed" describes the process
finishing the transform. `work_items_per_level` counts input items and is
generally different from `W_t`; `report.region_count` counts final outputs.

The smallest example in the single-axis, single-root, no-spectator family is
the two-bit Exact transform at depth two: one input leaf with dense values
`[1, 0, 0, 0]` has unitary DFT `[0.5, 0.5, 0.5, 0.5]`. The tiny diagnostic directly records incoming widths `[1, 2]`, while the
test asserts four final regions and `work_items_per_level = [1,2,4]`.
With one original input item per region in this fixture, those work-item
counts imply the same widths; this equivalence does not hold generally. One bit has only one transition
from its sole root, so it cannot have two incoming jobs in this family.
Multiple initial spectator cells can instead provide several first-level
jobs; these are separate keys in the same definition.
The numerical/work-item fixture is
[`minimal_two_bit_exact_fanout_has_two_second_level_region_jobs`](https://github.com/tensor4all/tensor4all-rs/blob/c3b08cb08fd2d44459d4476ca8e806a090d3bfd1/crates/tensor4all-quanticstransform/tests/qft_reconstruction/output_selection.rs).
It is in scope for correctness/definition, with one original leaf and no
genuine input-sibling additions; it is not a representative performance case.

Every completed measured process ends with `region_count = 1`; the finer
M6a records also report zero output pruning. Starting from one root, selected
splits add output keys and those keys are never re-joined, so here width one
means no refinement was selected. R4's own candidate meets the goal; R6 probes
two axes and retains own; the single IR observation also ends in one region.
A goal that causes a selected split, or several initial spectator cells,
can provide wider levels. No repeated realistic multi-region case is
established by these runs, and a tighter goal need not make a split pay.

The six-case diagnostic retained all fourteen processes, including failures;
every process received `verdict=CLEAN`. The report distinguishes repeated
measurements from the single IR feasibility observation.

- Small M6a has useful application work, but at R=6 application is only about
  11% of Fourier time and merging about 88%. Leaf parallelism alone has a
  limited opportunity there.
- The original IR R=8/cap-64 case has four applications and substantial costs
  in both phases. It is one observation, requiring repeated confirmation
  before an implementation priority is established for that workload.
- M6a R=10 reached application but exceeded the declared process time cap.
  The downscaled IR R=6 inputs were rejected by their producer. These are
  explicit limits of the evidence, not completed transform measurements.

No parallel speedup, production-resolution efficiency or hard memory ceiling
is established. The preregistered 20% phase-share screen is a need screen for
the measured Fourier front end, not an acceptance threshold for a candidate's
speedup. A job family also needs independent work to distribute.

### Numerical contract to preserve

The owners are
[`schedule.rs`](../../crates/tensor4all-partitionedtreetn/src/reconstruction/schedule.rs),
[`target.rs`](../../crates/tensor4all-partitionedtreetn/src/reconstruction/target.rs),
[`engine.rs`](../../crates/tensor4all-partitionedtreetn/src/reconstruction/engine.rs)
and the [Fourier front end](../../crates/tensor4all-quanticstransform/src/patched_fourier.rs).
These facts describe the baseline's exact/rank-goal schedule; the merged
Tolerance policy from #1407 has a different ledger.

Preparation validates full indices, dyadic coverage and spectator geometry,
restructures the operator, and pins the reference scale. It applies once per
original leaf, then restricts images to disjoint spectator cells. An original
application error is charged once, even if its image belongs to several cells.

The allowance is `A = max(atol, rtol * reference_scale)`. Certified application
gets `share * A / max(original_leaf_count, 1)` per leaf. Application errors
are added in canonical source order. The remaining allowance is
`A - application_error`.

Each level first computes its charge bound `C` from the whole incoming level.
With a rank goal, its share is evaluated as `(remaining / levels_left) / C`;
zero charges give zero. Without a rank goal the share is zero. Preserve that
operation order. Unused reservations do not become a peer's extra budget.

The serial region body then merges genuine input siblings, preserves unpaired
leaves, probes its unsplit representation and axes, and may reuse one axis's
probes or construct joint children. A stopped axis keeps merging inputs in
later levels. In this baseline, discarded probes spend allowance but appear
in no retained error component. Kept components combine by an ordered `hypot`
fold within a level and add in level order across levels.

Consequently, balanced sums, reordered truncation, skipped probes, worker
subtotals or scale remeasurement would change the algorithm. For example,
positive binary64 contributions `a=1`, `b=c=2^-53` satisfy
`(a+b)+c != a+(b+c)`. Preserve the inherited scalar folds directly. Operator
construction error and backend roundoff remain outside `report.error_bound`.

### Possible leaf-only executor: three stages on supplied engines

Use one common orchestration path with private stages at the existing owners.
The sequential entry borrows the caller's engine. The lanes entry executes
the same stages using the caller's `TenferroLanes`:

| Stage | Execution | Why |
| --- | --- | --- |
| Prepare | One supplied engine performs the existing numerical preparation after metadata validation | Construction, scale and restructuring run once, with no implicit coordinator engine or per-lane operator preparation. |
| Apply leaves | Ordered windows distribute complete leaf applications over lanes | Budgets are pinned. A job owns its application, center and temporaries. Exact/certified/measured bodies remain shared with serial. |
| Finish schedule | One supplied engine runs initialization, spectator normalization, all merge/refine levels and final assembly | Preserves the complete ledger and region-decision sequence, including future policy-specific resource admission. |

Singleton stages use the same lane adapter as wider stages. A lane callback
returns before the next stage is dispatched; it never nests another fan-out
while borrowing its engine. There is no lane-count-specific numerical branch.
The adapter need not pick the same physical lane for singleton stages, so all
accepted engines must have compatible numerical and allocation profiles.

Leaf jobs return ordered prepared images, provenance and typed results. Under
certified application they do not construct an exact reference. Measured
application keeps its exact reference, approximate image and residual in one
job. Preserve explicit seeds and RNG algorithms; none depends on lane number.

All applications succeed before the old level-zero error fold and spectator
normalization begin, matching the current preparation boundary. Hataori's
input-order output contract lets that fold stay unchanged. The serial tail
keeps existing sibling/term orders, `BTreeMap<OutputKey, ...>` region order,
axis and child generation order, finite checks and checked counters.

This first scope needs no new per-region accounting event recorder or generic
task graph. Do not implement those before finer merge parallelism is justified.
Extract serial stages first and compare with the old implementation; agreement
between two new executors alone cannot establish preservation.

The proposed names follow #1495: `schedule_merge_refine_on_lanes` and a thin
`patched_fourier_transform_on_lanes`. They are not callable APIs yet. Serial
base-name functions follow #1376, taking `exec: &mut dyn ExecutionEngine` last.
Do not add context wrappers, `_in`/`_on_session` twins or direct downstream
tenferro dependencies to bypass a missing high-level operation.

### Execution ownership and thread competition

Complete engine propagation through the consumed construction, application,
projection, addition, truncation, canonicalization and residual/norm paths.
Existing explicit low-level helpers do not establish that the whole call
chain uses the lane's engine. Require a routing oracle with global defaults
unavailable; a callback's thread identity is insufficient.

The numerical prerequisite includes the roadmap's deterministic cached
evaluator work, plus every application and decomposition path actually used.
(Correction: the cached-evaluator steps are not on this call chain. See
question 4 under "Code-level answers".)
Start reproducibility acceptance with homogeneous serial CPU engines. More
inner workers are a separate numerical profile requiring their own evidence.
Unsupported profiles return a typed refusal; no implicit engine substitution
or kernel fallback establishes the bitwise promise.

At the pins, Hataori starts one OS lane thread per engine per run. A serial
CPU engine computes there without a pool. A multiworker engine retains its
worker team for its lifetime, including idle stages. Budget for all lane
threads, reserved workers and the coordinator. Reducing admitted jobs does not
release the idle engines' teams.

The caller owns engine widths, lifetime, placement and affinity. The driver
creates or resizes no pools, changes no thread environment and borrows no
peer's engine. Provider nesting stays within that engine's existing placement
budget. The coordinator performs no simultaneous large numerical work.
This follows the [placement ownership rules](https://github.com/tensor4all/tensor4all-meta/blob/main/docs/design/core-boundary-and-execution-ownership.md#where-placement-is-decided).

Serial engines are the initial recommendation for outer fan-out. A narrow
merge tail does not automatically gain the other lanes' workers. Using wider
engines instead can improve inner work only under a validated profile, and
their idle teams may compete during other stages. Dynamic outer/inner budget
rebalancing belongs at the execution owner; it is not a patch-driver fix.

Share prepared immutable operands and metadata. Existing application-local
canonicalization copies remain at their owner. A new driver cache or one
deep operator copy per lane would multiply storage and traffic. Even shared
reads can saturate bandwidth or cross NUMA domains; more lanes need evidence.

### Windows, memory and failures

Propose an execution-only `max_batch_items: Option<NonZeroUsize>`:
`None` resolves to the supplied lane count; `Some(K)` bounds pending outcomes.
It is separate from accuracy and Fourier options. Supplying several engines
is the caller's opt-in to concurrent working sets.

For resolved `K`, submit at most `K` canonical leaf jobs, join the window,
consume results in source order and release its discarded temporaries.
There are at most `min(lanes, K, jobs_left)` active callbacks. `K > lanes`
lets a lane take another cheap job while a peer is busy; smaller windows
reduce concurrency and buffering but can create a slow tail at every join.
Keep Hataori's existing dynamic queue rather than a second scheduler.

Do not use a memory semaphore inside callbacks. No callback waits for a peer,
a coordinator action or a permit while holding its engine; the coordinator
holds no shared lock during joins. This avoids circular waits. Lane startup
and bounded wasted work on failure are costs to measure, not hide.

Keep the certified `memory_limit` as the same per-application estimate.
With `q` simultaneous applications, plan for their simultaneous factor/sweep
working sets, plus residents, outputs, stacks and engine/runtime resources.
The bound is not a complete allocator or RSS cap. Exact and measured modes
have no equivalent complete byte bound. Retained images accumulate across
windows; a window does not bound the final result by `K`.

A hard aggregate limit needs composable estimates or allocation-backed
admission from the numerical owners, including retained outputs and caches.
Dividing a process limit by lane count can reject serially valid inputs and
does not provide that contract. Preserve #1279's bounded-block exact zip-up
and certified path without an exact reference. Parallelism cannot make a
single refused application fit.

Return typed job results as successful Hataori payloads, avoiding loss of the
source through its message-only callback error. Finish/join the current
window and return the first failing source ordinal; start no later window.
Speculative later jobs have private mutations and publish no partial result.
Executor start/join failure has its own typed error. Reuse the adapter's
unwind/join behavior without high-level `catch_unwind`.

### Values, allocation domains and AD

Every stage output must be readable by every engine that can receive it.
CPU placement alone does not prove this: validate input runtime/domain
compatibility and engine output-allocation policy through core/backend
contracts, then check outcomes before the next stage. Reject incompatible
domains rather than silently copying or adopting values.

Preserve the serial path's AD metadata. Do not copy interpolation's plain-host
publication convention for tracked values or create one eager runtime per
lane. Scalar norms used for decisions remain explicit boundaries. Missing
tracked/cross-engine operations return errors, without silent detach.
Gradient correctness or bitwise gradient accumulation requires separate AD
oracle coverage; forward preservation is not a new AD claim. Shared runtime
locks also need contention evidence before any scaling claim.

### Further merge parallelism: a separate decision

The measured width-one regions still contain numerical work. Candidate axes,
child probes and input-parent groups are possible finer units, with different
constraints. The current diagnostic does not measure their individual cost
balance or dispatch overhead.

A viable exploration keeps a serial coordinator: finish the unsplit candidate
before deciding whether probes are needed; expose only the probes the serial
algorithm would execute; join before axis/joint selection and resource
admission. Within an input-parent job, preserve the original sibling fold.
Never nest lane fan-out inside a callback or turn it into a balanced sum.

Such a split must reconstruct `incurred`, global dropped norms and counters
in the original input/term/probe order, preserving early-error boundaries.
Worker subtotals are insufficient. Extra speculative probes must not change
the report's executed-work counters. In #1407 Tolerance, earlier regions'
retained work affects candidate admission even though their accuracy shares
are fixed. Independent region decisions against stale admission snapshots
would change results.

Profile these finer units under a new declared protocol before choosing that
architecture. Do not require a general event recorder, task graph, persistent
lane service or aggregate allocator if the leaf-only option is selected.

### Earlier rollout for the leaf-only option

This design/baseline step sets no numerical speedup or aggregate-memory
acceptance gate. CLEAN means an uncontaminated observation, not a performance
pass. Before a lane implementation is measured, maintainers must approve a
separate protocol with numeric speedup/non-regression and resource thresholds;
without that protocol no candidate can pass performance acceptance. Useful
independent width here means at least two numerical jobs available in one wave,
not a guarantee that their cost amortizes dispatch.

The integration plan separates these steps into reviewable changes:

1. Settle policy/admission integration and complete only the numerical engine
   paths consumed here, with the deterministic and placement prerequisites.
   Before performance implementation, confirm relevant repeated baseline
   evidence on the settled policy; the single IR feasibility run is insufficient.
2. Extract shared serial stages and prove old-versus-extracted results,
   report fields, partition and per-level trajectory.
3. Add one-lane execution, then several lanes/windows for leaf application;
   the serial tail uses the same body throughout.
4. Run a declared complete correctness/performance campaign on appropriate
   real-workload inputs, including failures, startup, tail and memory costs.

Tests cover exact/certified/measured application, zero allowances/depth,
cancellation, sparse/complete coverage, nonuniform input depths, stopped axes,
discarded probes, selected output regions, spectator normalization and
same-ID indices with different tags/prime levels. Cover real/complex 32/64-bit
data and supported trees, including degree-three and site-free/multi-site
nodes. Certified remains chain-only; Fourier keeps its path-selection
contract and rejects an empty input with no site topology.

Compare every floating report field by bits, structural counters and
`work_items_per_level` exactly, and coefficient bits under deterministic
node/leg correspondence. Allow only consistent renaming of fresh internal
bond IDs, never changed external full indices or a new gauge normalization.
Keep an independent numerical oracle: small whole-result comparisons
materialize each result once; large cases use scalable checks. Relax no tests.

Exercise lane counts 1/2/4 where available, windows below/equal/above the lane
count, a final partial window, uneven jobs, canonical ordering, typed multiple
failures, incompatible runtimes/domains/profiles, full joins and post-return
value usability. Existing defaults must be unavailable in routing tests.
Compare cold and reused engines with different prior cache histories under
the same fixed numerical profile.

For performance, pin source/dependencies, numerical profile and CPU allocation
before measurement. Include one leaf, several leaves and uneven costs, plus
both motivating workloads. Compare old serial, extracted serial and one lane
before several lanes. More inner workers are a separate comparison. Only
`ai-run measure` CLEAN results support claims; retain complete raw evidence.
Cross-process reproducibility has its own test gate; no cross-machine promise
is added. The current report establishes no lane speedup.
