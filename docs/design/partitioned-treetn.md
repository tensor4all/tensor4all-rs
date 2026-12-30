# Partitioned TreeTN migration

## Status

Approved after maintainer decisions on tracking issue
[#648](https://github.com/tensor4all/tensor4all-rs/issues/648). The rebased
cross-model pre-implementation review gate passed on commit `bda6a58f`; this
record is the implementation contract for the migration. The
[merge-refine tolerance mode](#merge-refine-tolerance-mode-1130) follows the
separate design review merged in #1394; its implementation acceptance is tracked
in #1130.

## Goal

Add `tensor4all-partitionedtreetn`, a TreeTN-native successor to
`tensor4all-partitionedtt`. Keep the TT crate available but deprecated during a
migration window. The new crate supports arbitrary named tree topologies,
including branched trees and multiple external site indices per node.

Adaptive interpolation was not part of this migration task. It is added to
this crate later as a patch driver that depends only on the engine trait in
`tensor4all-treetn` (see [Adaptive interpolation ownership](#adaptive-interpolation-ownership)).

## Compatibility window

`tensor4all-partitionedtt` remains buildable and behavior-frozen while users
migrate. Its README and crate docs point to `tensor4all-partitionedtreetn` and
mark it deprecated. Do not add a crate-level `#![deprecated]` attribute or
compiler warning. Only correctness and security fixes should land in the old
crate.

No fixed removal date is declared. Removing the old crate requires a separate
maintainer decision after the successor reaches parity and downstream users
have migrated.

## Scope and source layout

Create the new crate by copying the existing partition/projector implementation,
then replace TT-specific storage and algorithms in the copy. Temporary source
duplication is intentional: sharing code now would couple the deprecated API to
the new generic TreeTN API and make removal harder.

Use these public names:

- crate: `tensor4all-partitionedtreetn`
- `SubDomainTreeTN<V = usize>`
- `PartitionedTreeTN<V = usize>`
- `PartitionedTreeTNError`
- `Projector`
- `PatchingOptions`
- `PatchSplitStrategy`

Both partition types are generic only over the node-name type `V` and store
`TreeTN<IdxTensor, V>`. Making the tensor type generic is out of scope because
projection depends on `IdxTensor::mask_index` and the TT predecessor also uses
the dynamic `IdxTensor` boundary.

Do not add aliases for the old TT names in the new crate.

## Prerequisite

Resolve [#634](https://github.com/tensor4all/tensor4all-rs/issues/634) in the
deprecated crate before copying `Projector`. The corrected implementation must
use one canonical entry ordering consistent with `DynIndex::Eq` and
`DynIndex::Hash` (currently ID, tags, and prime level) for both projector
hashing and deterministic comparison. Equal projectors must hash identically
regardless of insertion order or `HashMap` seed, and the deterministic
comparator may return `Equal` only for fully equal projectors.

The #634 fix also supplies fallible coordinate validation and transactional
partition mutation. The new crate copies that validated implementation rather
than the buggy `origin/main` version.

## Subdomain model

`SubDomainTreeTN<V>` stores:

- `TreeTN<IdxTensor, V>` data,
- a `Projector`, and
- the internal absolute squared truncation budget used by adaptive patching.

It does not store a canonical or truncation center. A center is operation policy,
not part of the represented partition. Operations that require one accept an
explicit `&V`, following the underlying TreeTN API.

Construction is fallible and eagerly applies the projector. The stored TreeTN
retains every full site index, but values outside the projected coordinates are
masked to zero with `IdxTensor::mask_index`. Rebuild the TreeTN from its local
tensors after masking so stale canonical and orthogonality metadata cannot
survive tensor changes. This is local tensor work only and must not materialize
the full network.

This eager invariant is authoritative: `data()` always returns an already
projected TreeTN. Norms, inner products, truncation budgets, contraction, and
summation operate directly on that representation and must not apply a second
lazy projection. `project` applies only newly requested compatible restrictions
and returns another eagerly masked value.

The public API follows the TT predecessor where tree topology does not require
an extra choice:

- `from_treetn`, `data`, `into_data`,
- `node_count`, `is_empty`, `all_indices`, `site_index_network`,
- `max_bond_dim`, `project`, `norm`, `norm_squared`, `truncate`, `contract`, and
  `inner`.

`norm` and `norm_squared` keep `&self` receiver semantics for parity with the TT
crate. They clone the TreeTN wrapper and canonicalize the clone internally;
rustdoc must state this cost. `truncate` and `contract` take an explicit center
because arbitrary trees have no TT-like rightmost site.

## Partition invariant

A `PartitionedTreeTN<V>` is a map from mutually disjoint projectors to eagerly
masked subdomains. All subdomains in one value must have:

- exactly the same named tree topology,
- exactly the same full site-index set at each node, and
- one homogeneous `IdxTensor` dtype across every node and patch.

Same topology and dimensions with different site-index identities are not
enough; automatic reindexing is prohibited because `Projector` keys use full
indices. Mixed `f64`/`Complex64` partitions are rejected before no-op shortcuts
or TreeTN algebra.

Constructor, insertion, and append operations validate all invariants before
mutation. Failure leaves the original partition unchanged.

`to_treetn` deterministically sums the already projected patches with strict
TreeTN direct-sum addition. It is the replacement for `to_tensor_train`.
`to_treetn_with(engine)` builds the same sum with a chosen
[sum engine](#sum-engine) and reports which method ran.

## Addition and contraction

Patch-wise addition preserves the TT predecessor's restricted contract:

- identical projector keys may be added;
- a patch absent from one operand is treated as zero; and
- different overlapping projector layouts are refined onto their common
  refinement before the sum (see [Common refinement](#common-refinement)), which
  keeps the part of every patch that the other operand does not cover.

Matching patches use strict `TreeTN::add`. `add` returns that exact sum;
`add_truncated` also truncates every key present in both operands at the
caller's explicit center, copies a one-sided key unchanged, and does not bound
the resulting error by its cutoff. Addition requires exact named topology,
site-index assignment, and dtype compatibility.

`PartitionedTreeTN::sum` (and `sum_on_lanes`) adds any number of partitions in
one call, with the rules above for keys, layouts, and coverage. The patches that
several terms hold under one key are summed together, not pair by pair:
`PartitionedSumOptions::group_sum` chooses the sum of each key by its number of
terms, and `PartitionedSumOptions::truncation` truncates it. A key held by one
term is copied unchanged.

Contraction likewise requires the two partitions to use the same named topology
in v1; it does not call `restructure_to` or a mismatched-topology dense fallback.
For each compatible projector pair, the ordinary partition operations
`PartitionedTreeTN::contract` and `contract_selected`:

1. contracts the already masked TreeTNs locally and exactly when every link
   of either operand has dimension one (including trees without links), using
   `tensor4all_treetn::contraction::contract_local_exact`; otherwise uses
   `tensor4all_treetn::contraction::contract` at the
   explicit center. The one exception within the dimension-one case is the
   scalar-prefactor fast path described below, which replaces that pair
   contraction instead of contracting it;
2. keeps projector entries only for surviving external full indices; and
3. combines duplicate output projectors with strict TreeTN addition and the
   requested truncation policy.

The dimension-one rule depends only on links; local tensors may be arbitrary,
including singular maps, phases and multi-leg copy tensors. The exact pair
inherits the other operand's dimensions on every retained link without
factorization during pair contraction. Its topology follows the selected method:
Zipup uses `ContractionTopology::PruneScalarSubtrees`; Fit and SRC use
`PreserveInputTopology`. The exact and compressed Zipup paths share a metadata
plan for rooted-tree pruning and chain final-block emission. Exact cleanup
absorbs omitted leaf tensors with local contractions only, without changing
surviving bonds. This keeps mixed exact/compressed pairs compatible both within
one group sum and across distinct output groups. Scalar bridge nodes remain;
the rooted schedule retains the requested center for fully scalar results.
Chain-vs-rooted routing preserves Zipup's existing full site-space comparison,
including directed bra/ket spaces whose sets differ but fully contract.

Options are still validated before this shortcut through the owning
`ContractionOptions::validate` seam. Exact local contraction establishes no
orthogonal gauge, so it returns empty canonical metadata when already within
`max_bond_dim`. An output with one contribution is returned unchanged unless its
bond dimension exceeds `contraction.max_bond_dim`, in which case it is truncated
once under the call's policy (targeted truncation on touched/explicit edges for
implicit-identity pairs); multiple contributions are summed exactly and
truncated once under the call's policy. The adaptive probe/outcome adapter
continues to use its requested contraction algorithm and stopping policy.
Standalone `SubDomainTreeTN::contract` likewise retains its requested compressed
pair policy. Invalid common partition options use `InvalidOptions`; owner
initialization/RSVD/SRC validation errors retain their typed
`TreeTNOperationError::InvalidConfiguration` source under `TreeTN`.

### Scalar-prefactor fast path

When one operand of a dimension-one pair is a scalar multiple of the identity on
the other — every node tensor is either a scalar on empty site legs or
`c_v * delta(s_in, s_out)` on a contracted/output site pair, as produced by an
operator prefactor patch — the pair is not contracted. The per-node scalars are
multiplied into one scalar and applied to a single tensor of the other operand
through `TreeTN::scale_mut` after a metadata-only `s_in` to `s_out` rename, so the
other operand's link dimensions are preserved without forming the full network.
This covers `contract`, `contract_selected`, `contract_on_lanes`, and
`contract_selected_on_lanes` alike; the lane variants run the scaling and the
site-index replacement on the caller's explicit session instead
(`TreeTN::scale_mut_on_session`). Pairs where both operands have
`max_bond_dim() > 1` never take this path and stay bit-identical to the plain
contraction path, while fast-path results match the dense reference to rounding.
Because a scalar-prefactor patch is an ordinary `SubDomainTreeTN` with no
separate patch kind, `add`, `add_truncated`, `truncate`, and `refine_to` handle
it through standard `TreeTN` operations.

### Sum engine

Where a routine forms an exact sum of more than two patches, the method that
builds it is a `tensor4all_treetn::SumEngine` (tensor4all/tensor4all-rs#1107):
`Binary` adds the terms one by one, `Balanced` makes the same adds on a
balanced tree over the terms (`ceil(log2 N)` levels), `Nary` builds the sum in
one direct-sum pass, and `NaryWithin { limit_bytes }` uses the N-ary pass only
while the estimated size of the built sum fits the limit. Every engine gives
the same sum; they differ in time and peak memory. The default is `Binary`
everywhere, and `Balanced` and `Nary` are opt-in; changing a default needs
measurements on real data first.

| routine | sum | engine from |
|---|---|---|
| `contract`, `contract_selected`, and `_on_lanes` | contributions to one output projector | `PartitionedContractionOptions::group_sum` (`GroupSum`) |
| `contract_adaptive`, `contract_adaptive_selected` | contributions to one output projector, before the probe truncation | `PatchingOptions::sum_engine` |
| `sum`, `sum_on_lanes` | patches of all terms with an equal projector key | `PartitionedSumOptions::group_sum` (`GroupSum`) |
| `add_with_patching` | input patches with an equal projector key | `PatchingOptions::sum_engine` |
| `to_treetn_with` | every patch | its argument; `to_treetn` uses `Binary` |

`PartitionedContractionOptions` wraps treetn's `ContractionOptions`, which
gains no field: a single treetn contraction never sums. Its `group_sum` field
takes a `GroupSum` (default: `GroupSum::Exact(SumEngine::Binary)`; the older
`sum_engine: SumEngine` field is deprecated for one release and still honored
when `group_sum` is left at its default):

- `GroupSum::Exact(SumEngine)`: builds the exact sum with the chosen
  `SumEngine`, then truncates once.
- `GroupSum::Pairwise { order }`: reduces pairwise in `order`
  (`PairwiseSumOrder`), truncating after each add with `contraction`'s cutoff
  and `max_bond_dim`.
- `GroupSum::FitWithPairwiseSeed { order, sweeps }`: builds a truncated
  pairwise seed in `order` and runs `sweeps` variational fit sweeps (default
  `1` via `GroupSum::fit_with_pairwise_seed`) against all original
  contributions.
- `GroupSum::ExactUpTo { max_terms, engine, beyond }`: sums a group of at most
  `max_terms` contributions as `GroupSum::Exact(engine)` does and a larger
  group with `beyond`, an `ApproximateGroupSum` (`Pairwise` or
  `FitWithPairwiseSeed`), so one call keeps its small groups exact while its
  large groups stay bounded.

A plain `ContractionOptions` converts into `PartitionedContractionOptions` with
`GroupSum::Exact(SumEngine::Binary)` and `DEFAULT_GROUP_SUM_LIMIT_BYTES`
(4 GiB) as `group_sum_limit_bytes`, the default that `PartitionedSumOptions` and
`PatchingOptions` share. This
limit applies to the estimated size of the exact sum (under `GroupSum::Exact`)
or the pairwise seed upper bound (under `GroupSum::Pairwise` and
`GroupSum::FitWithPairwiseSeed`, and under `GroupSum::ExactUpTo` for a group
the approximate method sums) for a group with multiple contributions; a
group exceeding the limit is refused with `PartitionedTreeTNError::GroupSumLimit`
before any group sum is built. A group of one contribution is returned
unchanged regardless of `group_sum`.

The routines that return a partition do not report a `NaryWithin` fallback;
`to_treetn_with` and `TreeTN::exact_sum` do, through `ExactSum::used_nary`
and `ExactSum::estimated_nary_bytes`. The `_with_report` variants described
under [truncation convention](#truncation-convention-cross-patch-discarded-weight-cutoff)
report the bond cap only, not the engine; a statistics type for the engine was
not added ahead of that need.

`PartitionedTreeTN::add`, `PartitionedTreeTN::add_truncated`, `reconstruct`
and `schedule_merge_refine` take no `SumEngine`: every sum they form has two terms
(two operands per key, or a pairwise merge that decides on its own whether to
keep the pair combined), and for two terms the binary add and the N-ary pass do
the same work.

### Pairwise sums with a per-add cutoff

`TreeTN::fit_sum_with_pairwise_seed` (#1129) composes that reduction with the
existing variational `fit_sum` implementation, fitting every original summand
from the truncated seed. Seed and fit truncation are independent. The reported
fitting entry point, `fit_sum_with_report`, also accepts a caller-built seed;
`TreeTN::density_matrix_sum` supplies a density-matrix seed without forming
summed input bonds (see [its error and cost contract](density-matrix-sum.md)).
Exact engines and the partitioned operations' exact-sum contracts remain
unchanged.

Fit reports identify each two-node region in sweep order and measure the
absolute Frobenius norm between its untruncated local optimum and retained
split. They do not bound displacement from the seed or certify distance to
the exact sum. In exact arithmetic, canonical least-squares updates give a
final residual no larger than the seed residual plus the sum of local losses;
the unknown seed residual remains necessary. Reporting uses only local tensor
reconstruction. All target environments remain live during fitting, so lower
peak memory than the exact engines is not guaranteed.

`TreeTN::pairwise_sum` (tensor4all/tensor4all-rs#1125) is the same pairwise
reduction as one entry point with the truncation of the caller's choice after
every add: `PairwiseSumOrder::{Sequential, Balanced}` for the order and an
optional `PerAddCutoff { center, cutoff, max_bond_dim }` for the truncation.
The exact and truncating variants share the reduction tree and differ only in
the combine step, a plain `add` or an `add` plus one truncation, so
`Sequential` without a cutoff is `SumEngine::Binary` and `Balanced` without one
is `SumEngine::Balanced`.

The cutoff is **per add**, and the type and the rustdoc name it so: it bounds
one truncation, not the sum. With a relative squared discarded-tail cutoff
`tau` one truncation discards at most `2 (R - 1) sqrt(tau)` relative error over
its `2 (R - 1)` two-site steps, so the reduction is bounded by
`(1 + 2 (R - 1) sqrt(tau))^L - 1`, first order `2 (R - 1) L kappa sqrt(tau)`.
`L` is `N - 1` for the chain and `ceil(log2 N)` for the balanced tree, and
`kappa >= 1` is the largest partial-sum norm over the result norm, which the
caller has to bound. Reaching an end-to-end relative error `eps` with the chain
therefore takes `tau = eps / ((N - 1)^2 kappa^2)` in squared terms (first
order; the section-7 derivation of #1107).

**Where the truncated pairwise sum wins at equal error.** The cost condition is
that the rank kept along the way stays well below the bond `N * D` the exact
engines build on the way to the same result: one truncation costs about
`(N * D)^3` per site, while truncating after each add costs `N * w(D' + D, D')`
with the kept rank `D'`. Equal error additionally needs the per-add cutoff to
reproduce the one-shot result, which holds when the summands are themselves
compressible: then each add's cutoff drops real weight, and weight the one-shot
truncation would also drop. Measured on #1107's grid — chains of `R = 12` sites
of dimension 2, bond `D = 10`, `N = 64` and `N = 256` terms, release build, one
core, single runs (not medians), error as the relative Frobenius error against
the dense exact sum:

| case | equal error | `exact_sum` + `Binary`, then truncate | `pairwise_sum`, truncating per add |
|---|---|---|---|
| smooth, `N = 64` | 1.28e-4 | 0.163-0.177 s | 0.068-0.072 s (2.4x) |
| mixed, `N = 64`, cutoff 1e-10 | 1.03e-5 | 0.189 s | 0.067-0.069 s (2.7x) |
| smooth, `N = 256` | 1.28e-4 | 14.99 s, 8.63 GB peak RSS | 0.266-0.293 s, 34-38 MB (51x time, 225x memory) |

The incompressible family (independent random cores) is the boundary case that
shows the qualification: its kept rank is 64 against `N * D = 640`, so the
pairwise route is 1.2-1.5x cheaper in time, but it cannot reach the one-shot
error at any useful per-add cutoff — 1.7e-5 at `tau = 1e-8` and 9.9e-7 at
`tau = 1e-10`, against 7.5e-15 — because each add discards weight the one-shot
truncation keeps. Matching that error would take a per-add bound so tight that
the kept rank erases the cost advantage. That is why the per-add truncation
stays opt-in. The balanced tree also beats the sequential chain when the exact
sum is wanted: same result, 0.086-0.095 s against 0.148-0.190 s at `N = 64`.

These numbers are measured on chains at `R = 12` only, in single runs, and are
not extrapolated to trees, to other `R`, or to summands whose bond differs from
`D = 10`.

`contract_adaptive` adds the stronger project-first rule inherited from
`PartitionedMPSs.jl`. A contraction or duplicate-projector sum that reaches the
patch cap is only a probe and is discarded. The next child projector is chosen,
each original operand or addend is projected to that child, and contraction or
addition is retried recursively. It is incorrect to cap-truncate a parent sum
and split that already lossy value afterward. Equality with the cap counts as
saturation because a capped probe cannot distinguish an exact rank from a
truncated one. Each newly projected operand is first compressed without a bond
cap at a dtype-scaled numerical-rank threshold (`64 * epsilon`). This removes
projection-created null bond space without spending the caller's truncation
budget; user-requested approximation remains confined to contraction and
post-addition truncation.

`add_with_patching` follows the same rule (#1131). Its split decision uses a
probe: the patch with its cutoff budget applied and no bond cap. That probe is
discarded; the children of a split are projections of the exact addend patch,
compressed at the same `64 * epsilon` numerical-rank threshold. The cutoff
budget and `max_bond_dim` are therefore spent once, on the final leaves, by the
closing `truncate_adaptive` pass, instead of once per split level with each
level's loss inherited by every leaf below it. The budget keeps its meaning:
`cutoff` is a fraction of the operation's input `||F||^2` under `Volume` and a
per-factorization relative cutoff under `Norm`. Every exact leaf, including one
that is already below its budget, reaches the closing pass, so that pass
re-derives each local threshold from the whole input weight; it is also what
drops a below-budget leaf. Dropping such a leaf earlier would enlarge the
survivors' shares.

`SubDomainTreeTN::inner` uses the eagerly masked stored data directly. No
projector-compatible region may be inferred or lazily remasked during inner
product evaluation.

No production path may call `to_dense`, `contract_to_tensor`, or a dense
reference contraction unless the caller explicitly selected and bounded a
TreeTN dense-reference method.

## Common refinement

Two operations accept operands whose patch layouts differ, instead of the v1
`OverlappingProjectors` rejection (#1088):

- `PartitionedTreeTN::common_refinement(&[&PartitionedTreeTN<V>]) ->
  Result<Vec<Projector>>` returns a pairwise-disjoint atom list such that every
  patch projector of every operand is exactly a union of atoms, including the
  part of one operand's region that the others do not cover. Every patch
  projector, in canonical order, first subtracts the cells accumulated so far and
  contributes its uncovered remainder, so a region is never added twice; the
  cells are then split until each lies inside or outside every patch. A split
  keeps the cells disjoint and fixes at least one more index, so this terminates,
  and the result is a function of the projector sets, not of operand or map order.
- `PartitionedTreeTN::refine_to(&[Projector]) -> Result<PartitionedTreeTN<V>>`
  replaces every patch by its exact projections onto the compatible layout
  projectors. Projection masks sites and truncates nothing, so it can increase
  the patch count without changing values; a patch region that no layout
  projector covers is dropped, and an empty layout returns an empty partition.

`add` refines both operands onto their common refinement and then runs the
unchanged patch-wise sum, which keeps each operand's part that the other does not
cover. `contract` first predicts each pair's output projector; only when two of
them overlap without being equal does it refine each operand onto the common
refinement of its own filtered output projectors ordered by logical
`(node, side, axis)` position, so the layout is independent of `DynIndex`
allocation IDs and `item_sites` (in `contract_on_lanes`, output groups that
leave an item site unprojected are bundled under the unprojected scheduling
key). Every output projector then lies in a pairwise-disjoint layout, so any two
are equal or disjoint. When the layouts are already equal or disjoint, neither
operation refines and the result is unchanged. Refinement is not recompressed
here. The automatic refinement in `add`, `add_truncated`, `sum`, and `contract`
is limited to `AUTOMATIC_REFINEMENT_LIMIT` (4096) atoms (#1095): the common
refinement's atom count (or a lower bound already above `limit` when splitting
stops early to avoid unbounded allocation) is checked before any patch is
refined, and a larger refinement returns `RefinementTooLarge { atoms, limit }`.
A refined operand then holds at most its patch count times `limit` patches.
`common_refinement` and `refine_to` are the explicit opt-in and are not
limited.
`contract_selected`, `contract_adaptive`, `contract_adaptive_selected`, and
`add_with_patching` keep their exact-key behavior and do not refine.

## Adaptive patching

The TreeTN-general patch algebra remains in this crate:

- `add_with_patching`,
- `truncate_adaptive`,
- `contract_adaptive`,
- `PatchingOptions`, and
- `PatchSplitStrategy`.

Each operation requiring truncation or contraction accepts an explicit center.
The public signatures are:

```text
add_with_patching<V>(Vec<SubDomainTreeTN<V>>, &V, &PatchingOptions)
    -> Result<PartitionedTreeTN<V>>
truncate_adaptive<V>(
    &PartitionedTreeTN<V>,
    &V,
    f64,
    BudgetAllocation,
    Option<usize>,
) -> Result<PartitionedTreeTN<V>>
contract_adaptive<V>(
    &PartitionedTreeTN<V>,
    &PartitionedTreeTN<V>,
    &V,
    &ContractionOptions,
    &PatchingOptions,
) -> Result<PartitionedTreeTN<V>>
```

`PatchingOptions` contains `cutoff`, `allocation`, `max_bond_dim`, a partial
full-index `patch_order`, and `split_strategy`. `PatchSplitStrategy::Sequential` follows
that order; `ExactParameterGain` evaluates all available candidates. Split
candidates are full external indices and remain independent of tree traversal
order. Multiple external indices on one node are supported.

### Truncation convention: cross-patch discarded-weight `cutoff`

The scalar truncation surface follows the ITensorMPS convention: `cutoff`
bounds the discarded singular-value **weight** (sum of squared singular
values). It is best effort for the final whole-network norm error;
`max_bond_dim` is a hard cap and takes precedence over `cutoff`. No option
promises a global relative error in advance.

`truncate_adaptive_with_report_on_lanes` and
`truncate_adaptive_with_report_on_session` measure the error afterwards. They
return the partition of the function without the report, and a
`PartitionTruncationReport` with one `PatchTruncation` per input patch. The
numbers come from the singular values of the truncation sweep and from the patch
norms that the budgets need, so they cost no factorization:

- One sweep step discards singular values of the whole patch across one bond.
  Their norm is the distance that the step adds, and the part that the cutoff
  would have kept is the share of `max_bond_dim`.
- Within a patch the bound is the sum over the steps. The root of the sum of
  squares is not a bound, because the steps of different branches and the return
  visits act on overlapping parts of the tree.
- Over the patches the squares of the bounds add up, because the patches have
  disjoint supports. A patch that the budget drops counts with its whole norm.

A patch that a `max_bond_dim` cap truncated looks like a patch whose exact rank
equals the cap: both arrive with bonds of that dimension.
`add_with_patching_with_report` and
`contract_adaptive_with_report` therefore return the partition together with a
`PatchingReport`, one `PatchCapRecord` per returned patch with the patch's bond
dimensions and a `cap_truncated` flag. The flag is set when a returned bond sits
exactly at the cap and the same cutoff applied without the cap retains a larger
bond dimension: that is the case in which the split loop ran out of
`patch_order` indices, and it separates the cap from a cutoff that would have
retained the cap anyway. A patch whose exact rank equals the cap, and one that
the cutoff alone brought below it, is not flagged. The comparison is
patch-level, from the largest bond dimension on each side, not per bond.

Answering `cap_truncated` costs one further truncation of each patch that keeps a
bond exactly at the cap, with the same threshold and no cap; a patch below the
cap cannot have been capped and pays nothing, and the functions without
`_with_report` never pay it. Each `PatchCapRecord` also carries `input_norm`,
`discarded_norm: DiscardedNorm` (from the sweeps' own singular values, with no
extra factorization), and `relative_error_bound()`, and `PatchingReport` carries
`dropped_patches`, `input_norm()`, `error_bound()`, and
`relative_error_bound()`. In `add_with_patching_with_report`, split-projection
round-off compressions (`project_if_present`) are folded recursively over the
split tree (triangle inequality along ancestor edges, quadrature across disjoint
children), so `error_bound()` bounds the Frobenius distance from the exact
combined input patches to the returned partition up to rounding. In
`contract_adaptive_with_report`, each record adds its post-sum group truncation
bound and its closing truncation bound; the report does not include pairwise
contraction error (e.g. fit approximation, randomized sketch error, or zip-up
truncation) or operand projection error when a group splits. The functions
without `_with_report` keep their signature and return no report, so existing
callers are unaffected.

`cutoff` is a direct discarded-weight threshold, not a re-labelled relative
tolerance. The default is `cutoff = 1e-24`, the exact square of the superseded
global `rtol = 1e-12`, so existing callers see behavior-parity compression.

`cutoff` is a **cross-patch budget**, not an SVD truncation-policy knob, and
`BudgetAllocation` (default `Volume`) states how it is spread over the patches.
`Volume` keeps the published absolute allocation: patch `p` gets
`cutoff * ||F||² * volume_p / V` and is dropped when its squared norm is at most
that value. `Norm` instead applies the relative squared tail-sum cutoff
`cutoff` at each local SVD — the ITensor-style relative `SvdTruncationPolicy`
of `TreeTN::truncate` — so each patch is truncated relative to its own weight,
no patch is dropped, and projected children inherit no absolute budget. Both
rules distribute the same total weight because patch supports are disjoint.
Use `SvdTruncationPolicy` directly for public per-factorization SVD truncation;
`cutoff` never selects scale, measure, or rank rule by itself.
Core relative singular-value policies remain available as
`SvdTruncationPolicy`; for the explicit absolute-squared policy used by
adaptive patching below, callers translating the old root-relative
interpretation use `cutoff = old_rtol^2` (equivalently `rtol = sqrt(cutoff)`).

The deprecated `tensor4all-partitionedtt` crate keeps its frozen `rtol`
surface; only the equal-identity/different-dimension correctness fix applies
in its behavior-frozen migration window.

Volume-proportional allocation is an operation-specific best-effort policy.
For each operation the reference squared norm `||F||^2` and total patch volume
are measured once from that operation's input, and each patch receives

```text
local_cutoff_p = cutoff * ||F||^2 * volume_p / total_volume
```

That absolute squared-weight threshold is then passed whole to every local SVD
of the patch (`SvdTruncationPolicy::new(local_cutoff_p)` with absolute,
squared-values, and discarded-tail-sum semantics). The cutoff is derived once
per operation and is not divided per bond; reuse across several bonds or
repeated truncation stages does not provide a global error bound and is
documented only as best effort. Child patches inherit volume-proportional
cutoffs when a patch is split. `cutoff = 0` disables threshold-based
truncation so only the hard `max_bond_dim` cap applies.

`ExactParameterGain` preserves the TT predecessor's meaning: after forming and
budget-truncating each candidate's children, count the checked sum of each local
tensor's logical element count (the product of its dimensions). Do not use
backend payload length, storage bytes, structured-storage compression, or AD
state as the metric.

Volume-proportional truncation keeps the absolute squared-tail budget semantics
established by closed issue
[#554](https://github.com/tensor4all/tensor4all-rs/issues/554). TreeTN
`TruncationOptions` and `SvdTruncationPolicy` replace itensorlike options.

## Adaptive interpolation ownership

The separate [orthogonal-target reconstruction design](orthogonal-target-reconstruction.md)
adds global L2 error accounting and superposition output without changing the
local `PatchingOptions::cutoff` semantics above.

`adaptiveinterpolate`, `AdaptiveInterpolateOptions`, TreeTCI termination changes,
pivot recycling, sampled-zero inference, and TreeTCI checked-arithmetic work were
out of scope of this migration. The reason was to keep the new crate free of
TCI dependencies: it does not depend on `tensor4all-treetci`.

Amended by the [tree interpolation engine seam](tree-interpolation-engine-seam.md)
(milestone M1 of the [tree adaptive patching roadmap](tree-adaptive-patching-roadmap.md)):

- Adaptive interpolation belongs to this crate as a patch driver (milestone
  M2) that is generic over the `TreeInterpolator` trait in
  `tensor4all_treetn::interpolation`. The crate still depends on no
  interpolation engine, so the reason above remains satisfied. Pivot recycling
  and the sampled-zero policy belong to that driver. The TreeTCI termination
  report and the TreeTCI engine (`TreeTciInterpolator`) live in
  `tensor4all-treetci`.
- The unmerged branch `feat/treetci-adaptive-patching@85df576` is reference
  material for M2, not a merge candidate; the seam contract replaces its
  public result type and zero-detection policy.
- The M2 driver derives its patch queue from TCIAlgorithms.jl through
  `tensor4all-partitionedtt`. The M2 PR records that derivation in
  `docs/PROVENANCE_AND_CITATION_POLICY.md` and follows the license and
  derivation-notice obligations stated below for code derived from that crate
  (`LICENSE-TCIALGORITHMS-MIT`).
- Implemented in M2 as `tensor4all_partitionedtreetn::adaptive_interpolation`
  ([tree-pqtci-driver.md](tree-pqtci-driver.md)).

## Errors

Use a crate-local `thiserror` enum. Preserve typed sources from
`TreeTNOperationError`, tensor storage, and tensor construction. Validation
errors for topology, dtype, center, projector indices, coordinates, and options
remain structured where callers need their payloads. Volume and logical
parameter-count overflow return typed crate errors rather than wrapping.
Every public `Result` API documents concrete failure conditions.

## Dependencies and provenance

The new crate depends on `tensor4all-core` and `tensor4all-treetn`. It does
not depend on `tensor4all-itensorlike`,
`tensor4all-simplett`, `tensor4all-tensorci`, or `tensor4all-treetci`. Provider
features propagate through all direct tensor4all dependencies.

Preserve and document the partition representation's relationship to
[PartitionedMPSs.jl](https://github.com/tensor4all/PartitionedMPSs.jl) and the
scientific credit for “Adaptive Patching for Tensor Train Computations.” Because
`adaptive_interpolation.rs` is not copied, the new crate does not claim a code
derivation from TCIAlgorithms.jl and does not copy
`LICENSE-TCIALGORITHMS-MIT`. The deprecated TT crate retains its existing
TCIAlgorithms derivation notice and license. This holds for the migration
only: the M2 adaptive interpolation driver (see
[Adaptive interpolation ownership](#adaptive-interpolation-ownership)) derives
its patch queue from TCIAlgorithms.jl through `tensor4all-partitionedtt`, and
the M2 PR adds the derivation notice, the provenance record, and
`LICENSE-TCIALGORITHMS-MIT` to this crate.

## Documentation surface

Update the workspace crate list, architecture guide, design index, `llms.txt`,
usage skill references, provenance policy, and live partitioned-tensor guides.
Add the new crate to coverage enforcement; do not lower coverage thresholds
without separate approval.

Add a crate README included by crate docs and runnable asserted rustdoc examples
for public types, traits, and functions. Document public fields and enum variants
without requiring repetitive standalone examples for each field or variant. The
old README and crate docs state the migration target but no fixed removal date.

## Verification

Minimum focused matrix:

- `f64` and `Complex64` homogeneous partitions;
- mixed-dtype rejection before construction, append, addition, contraction, and
  summation, with no mutation on failure;
- one node, chain, and branched tree;
- multiple external indices on one TreeTN node;
- fixed indices at leaves and internal vertices;
- eager masking tests where unprojected values are much larger than projected
  values, covering norm, inner, truncation budgets, contraction, and summation;
- same-ID indices differing by prime level or tags;
- equal projectors hashing identically across insertion orders and map seeds;
- projector comparator equality if and only if full projector equality;
- same-ID/different-metadata projectors used successfully as `HashMap` keys;
- invalid center, topology, projector index, coordinate, and options;
- transactional construction, insertion, and append failures;
- identical-layout addition plus refinement of different overlapping layouts;
- refinement, common refinement, and contraction across different layouts,
  including a contracted index that only one operand carries;
- strict same-topology contraction and deterministic `to_treetn`;
- explicit-center truncate, contract, and patching paths, including invalid
  centers;
- logical parameter-count tests using structured masked tensors;
- checked volume and logical parameter-count overflow;
- a safe long cheap TreeTN regression that fails quickly under accidental full
  dense materialization without intentionally exhausting CI memory;
- small dense references materialized once and compared as whole tensors;
- default CPU build and
  `--no-default-features --features tenferro-provider-inject` build;
- workspace clippy, release doctests, and mdBook tests.

Run the repository's focused crate checks during development, then the complete
pre-PR format, clippy, release workspace tests, rustdoc, mdBook, API dump, and
repository-rules review gates. Coverage is CI-owned; record an explicit coverage
impact attestation in the worklog/PR body.

<a id="merge-refine-tolerance-mode-proposal-1130"></a>

## Merge-refine tolerance mode (#1130)

This section records the merge-policy implementation contract from
[design review #1394](https://github.com/tensor4all/tensor4all-rs/pull/1394).
The implementation and its numerical/performance acceptance are separate from
the design-only change, as requested in the
[scope decision](https://github.com/tensor4all/tensor4all-rs/issues/1130#issuecomment-6977139247).

### Motivation and reported cap-32 results

The motivating exact-mode baseline preserves uncompressed direct sums; the
[#1130 reproducer](https://github.com/tensor4all/tensor4all-rs/issues/1130)
exhausts its 5 GiB address-space limit at six Fourier qubits. Rank-goal mode can
compress, but requires a rank chosen before the run. Its preserved allocator
reserves allowance across all remaining levels and possible probes, including
candidates that will not be retained (`schedule.rs`: `level_share` and
`level_charge_bound`).

The second workload is the patched 2D momentum Green's function in
[#1373](https://github.com/tensor4all/tensor4all-rs/issues/1373): an `ell`
spectator followed by interleaved `kx`/`ky` bits, input patch cap 32, output
rank goal 64, `rtol = 1e-6`, and certified leaf application with share 0.5.
The following numbers are existing results reported by the issue author at
`e184b0d7`, one thread, with CLEAN `ai-run` runs; they were not rerun for this
design note. The `R = 10` row and storage counts come from the
[follow-up data](https://github.com/tensor4all/tensor4all-rs/issues/1130#issuecomment-6975971949).
No build profile is asserted for either row: the follow-up does not state it,
and no artifacts were inspected here to verify it.

| Bits per axis `R` | Input patches | Transform | Peak memory | Retained bond (transient) |
|---|---|---|---|---|
| 8 | 36 | 286.4 s | 3.4 GB | 875 (1,455) |
| 10 | 44 | 4,032.1 s | 9.2 GB | 1,623 (2,656) |

| `R` | Stored parameters | After SVD: bond / parameters | Absolute change | Per-run remaining allowance |
|---|---|---|---|---|
| 8 | 2,675,746 | 378 / 993,942 | 2.0e-5 | 1.15e-4 |
| 10 | 17,314,348 | 401 / 1,745,576 | 1.5e-4 | 4.32e-4 |

Both change and remaining allowance are absolute, per-run values using that
row's own `reference_scale`. A shared `rtol` does not imply a shared `A`;
compare each change only with the remaining allowance in the same row. The
sources do not supply `A` or `reference_scale` for every row, so the quoted
remaining allowances cannot all be recomputed from this table alone.

The sweep used relative cutoff `1e-8`. These observations motivate spending
allowance during merges; they do not establish a bound for the proposed mode.
The reported changes use subtraction of squared norms and an overlap, with a
relative cancellation floor around `8e-8`; implementation validation must
measure the norm of an explicit tensor-network difference instead.

### Mode and output policy

Use `MergeRefineOptions::merge_policy: MergePolicy` with variants `Exact`
(default), `RankGoal(NonZeroUsize)`, and `Tolerance`, replacing
`target_bond_dim`. One enum makes the policies mutually exclusive; the
alternative boolean would leave invalid combinations to runtime validation.
This is an intentional early-development API break; callers and usage
documentation use the enum instead of the removed field. Exact and rank-goal behavior,
including goal-mode allocation and stopping decisions, stay unchanged. With
default exact leaf application, `Exact` keeps `error_bound == 0`; explicitly
requested measured/certified application retains its existing contract.

Tolerance mode combines each input sibling pair into one term and truncates
within its absolute allocation, without a rank cap. Accept a candidate only
when its measured residual fits and it reduces logical stored parameters;
a smaller maximum bond is sufficient only if storage also decreases. Otherwise
keep the exact pair sum. A negligible merged contribution may instead be
dropped, charging its measured norm; the drop and truncation are alternative
outcomes of one merge.

Tolerance mode uses the following split trigger at **every executed level**
`t`, independently for each current output region. First merge its input
siblings at its existing output prefix to obtain the unsplit candidate. An
axis is eligible exactly when its output-prefix depth is `t - 1` and it has at
least `t` output bits, matching `ScheduleGeometry::refining_axes`. If no axis
is eligible, retain the unsplit candidate and perform no split probes.

Otherwise **always probe every eligible axis**, restricting to that axis's
metadata-pruned children before merging/truncating their inputs. Probe even
when the unsplit candidate compressed successfully, its rank is small, or the
approximation allowance is zero. The trigger is not a rank test or a failed
truncation test; zero allowance makes probes exact, not optional. Candidate
keys and resource limits are checked before tensor operations.

Accept an axis's split only when its children store no more logical parameters
in total than the unsplit candidate (`split_pays`). If none passes, retain the
unsplit candidate. If several pass, also probe their joint split as one
alternative partition, subject to the same acceptance test. Choose minimum
storage over the unsplit candidate, all passing single-axis candidates, and
the joint candidate if it passes. On equal storage, prefer the joint split,
then a single-axis split in coordinate-group order, then the unsplit candidate.
Thus a joint split cannot displace a cheaper single-axis split. Do not probe
every subset of eligible axes. An eligible axis absent from the retained split
stops permanently, including passing axes not selected by this minimum-storage
rule; exhausted axes need no probes. Input siblings continue merging on later
levels regardless of which output axes stopped. These rules apply only to
`Tolerance`; `Exact` and `RankGoal` retain their existing split triggers.

Process candidates serially. Initially the unsplit candidate is the incumbent;
cache its scalar storage count, then probe one single-axis partition at a time.
Retain only the incumbent and the current probe for the region being processed:
promote a better probe and release the old incumbent, or release the losing
probe before constructing another. Keep the retained-error ledger with its
candidate and discard a losing ledger with its tensors. Keep only axis
identifiers and scalar scores for other passing singles, so the joint probe is rebuilt from the original
region inputs without retaining all single-axis tensors. Once superseded, the
unsplit tensors are released; its scalar count suffices for `split_pays`.
The same incumbent-versus-probe comparison selects the joint candidate. Assemble
one probe's children sequentially. Bound its planned output-key metadata by
`max_work_items` before tensor work, then remove empty input items and check
actual retained items and terms after each child's restriction and merge,
including the previously selected regions of that level. Planned parent counts
are upper bounds, so they must not reserve terms for children that become empty.
The metadata cap can still reject an oversized key expansion before discovering
empty children; its resource error reports the planned key count, while retained
budget errors report the actual accumulated count. Empty input-parent shapes are
invalid candidates. For `a` eligible axes, execute at most one
unsplit candidate, `a` single-axis probes, and one joint probe, not all subsets.

This is a limit of two transient candidate partitions for the current region,
not a whole-process memory bound: incoming terms, completed output regions, and
one probe's addition/SVD/residual workspaces remain live as needed. No collection
of all probe tensors or an extra unsplit tensor copy may be retained. Validate
actual peak RSS and probe overhead with the acceptance comparisons below.

`output_depth` remains the maximum executed level. Nonempty output regions are
disjoint and retain their spectator constraints. At full input-merge depth each
region has one term and converts with `into_partition()`; an explicit early
stop may retain several input-prefix terms in a region, as today. Empty regions
may be omitted. Exact leaf application can still be large: this mode bounds
accepted approximation error, not peak memory for arbitrary inputs.

### Global allowance and per-level allocation

Keep the fixed allowance `A = max(atol, rtol * reference_scale)` and the current
input/operator-derived scale; do not measure a new relative scale from partial
sums. Charge the original measured or certified leaf-application bound `E_app`
once, before spectator/output restriction. Start with remaining allowance
`A - E_app`, rejecting an application bound above `A`.

For tolerance mode only, fix `D` to the validated effective `output_depth`
(the longest coordinate group when unspecified). Predict potential merges
without tensors: for each normalized spectator cell `g`, start with its set of
input-prefix keys `K_g(0)`. At each level `s = 1..D`, apply the scheduler's
`merged_input` map, group equal keys, and retain one key per group as `K_g(s)`.
The map merges the deepest input regions first: with `D_a` the largest number of
bits any leaf fixes on axis `a`, it shortens every prefix on that axis to at most
`max(D_a - s, 0)` bits and leaves shorter prefixes unchanged. Removing one bit
from every prefix instead would move shallow leaves to the root while their
neighbours are still split, and sum input regions that do not touch. The
transform of such a union has a much larger rank than that of a full region.
Both maps agree on a uniform input partition.
The potential pair count is `M_s = sum_g (|K_g(s-1)| - |K_g(s)|)`. Thus
`S_D = {s in 1..D : M_s > 0}` is fixed before tensor work and
`L_t = |{s in S_D : s >= t}|`. Output split/probe decisions do not change
these metadata-derived `M_s` or `S_D`; pruning may reduce realized work.
Never include a level beyond `D`, even if more
input merges would occur in a full-depth run. For `D = 0`, `S_D` is empty and
there are no level allocations. For example, potential counts `(0, 2, 0, 1)`
with `D = 3` give `S_D = {2}` and `L_2 = 1`; level 4 reserves nothing.

Write `remaining_before` for the allowance at the start of level `t`. Reserve
`e_t = remaining_before / L_t` when `t` is in `S_D`; otherwise `e_t = 0`.
Keep this metadata-derived schedule fixed: runtime pruning, empty terms, or
rejected candidates may leave a reservation unused but cannot create an
additional allocation in that level. Count only the retained level bound `E_t`
as spend, and set `remaining_after = remaining_before - E_t` at the level
boundary. If every approximation is rejected and no contribution is dropped,
`E_t = 0` and the entire reservation stays in `remaining_after`. Early stopping
at `D` returns the resulting representation without spending leftover allowance.

For each disjoint current output region `R`, let `n_R` bound the number of
chargeable pair merges in any one output cell of this level. Tolerance mode
keeps at most one term per input-prefix item, so the input-parent groups give
this bound: sum `group_size - 1` over the groups. Projecting or dropping terms
can only reduce it. For `N_t = sum_R n_R > 0`, give region `R` the allocation
`b_R = e_t * sqrt(n_R / N_t)`. A region with `n_R = 0` has no approximation
budget; when `N_t = 0`, allocate no region budget, record `E_t = 0`, and
carry the entire level reservation forward.

Every candidate partition of `R` is an alternative use of the same `b_R`.
For its `k` children remaining after metadata/output-selection pruning, give
each child `b_R / sqrt(k)` and each
possible merge there `d = b_R / (sqrt(k) * n_R)`. The unsplit candidate has
`k = 1`; an empty candidate has no charges. Compute joint children as their own
candidate partition, never by combining overlapping single-axis probes.
The tighter `b_R / sqrt(k)` per-child allowance intentionally biases the storage
comparison against splitting: each alternative must fit the same regional L2
budget, so do not equalize per-child and unsplit tolerances to remove that bias.
Fix `n_R`, `k`, and the resulting allocations before executing that candidate.
If a child executes `m < n_R` chargeable merges, its bound is at most `m * d`;
the unexecuted charges and residual slack remain unused. Do not recompute `k`
when a child vanishes during tensor work, increase another merge's `d`, or
transfer slack to a sibling, later merge, or another region in the same level.
Alternative probes derive their allocations from the same fixed `b_R`, not from
slack observed in earlier probes. Unused allocation carries only at the level
boundary through the measured `E_t`, preserving the original conservative bound.

This allocation bounds each child's sum of measured drops/residuals by
`b_R / sqrt(k)`, so the retained children combine to at most `b_R` in L2.
Disjoint parent regions then combine to at most `e_t`, because
`sum_R b_R^2 = e_t^2`. Only the chosen partition enters the error ledger;
discarded probes cost work but consume no approximation allowance. Across
levels the components may overlap, so add their bounds by triangle inequality.
Earlier components are recorded once and are not charged again when restricted
into descendants. With `remaining_after = remaining_before - E_t`, unused
allocation is already in the next level's allowance; do not add it again.
Thus `E_app + sum_t E_t <= A`.

Use the existing conservative per-edge cutoff in
`truncate_toward_allowance`, and check the actual candidate residual against
`d` afterwards. Zero allowance keeps exact sums. All error amounts are absolute
shares of `A`, so cancellation between branches does not change their meaning.
The resulting bound remains a posteriori and excludes backend roundoff and
operator-construction error, as the existing report does.

### Report and acceptance

Full input-merge depth leaves one term per nonempty output region in tolerance
mode, even when an output axis stops splitting earlier. `output_depth` limits
executed levels; it does not prescribe a uniform output partition. A subsequent
`into_partition()?.refine_to(&layout)` preserves retained values without another
truncation when the layout covers the output. It produces that exact layout only
when its projectors refine all existing restrictions, including spectators, and
the relevant regions have not been dropped. It cannot coarsen finer boundaries
or restore dropped regions. A common refinement can align retained partitions
when a shared layout may be determined after the transforms. A fixed prescribed
layout for arbitrary inputs remains a separate scheduling requirement.

Record the selected `merge_policy` in `MergeRefineReport`. Add per-level
records for every executed level with `merging_levels_left = L_t`, allocated
allowance `e_t`, retained measured bound `E_t`, `remaining_before`,
`remaining_after`, and `unused_allocation = e_t - E_t`, plus executed pair
additions, truncation attempts, accepted truncations, and drops. This makes
carry visible: a fully rejected level has `E_t = 0`, `unused_allocation = e_t`,
and equal before/after allowance; the following level starts from that same
amount. Inactive levels report zero allocation and spend. `unused_allocation`
is an accounting view of the reservation, not a second credit to remaining.
Work counters include discarded probes; `E_t` includes only kept components,
combined over disjoint regions. Preserve the meaning of `error_bound`:
`E_app + sum_t E_t`. Report leaf-application error separately from level spend.
These carry identities describe tolerance mode. Rank-goal allocation keeps its
historical charges for discarded probes: `budget_spent` reports that reservation
cost, which may exceed retained `error_bound`, and `remaining_after` subtracts
that cost. Its `unused_allocation` is therefore not a promise that all retained
error slack is reusable. `merging_levels_left` is absent for the other policies,
which do not compute the tolerance-only forecast.

`refined_regions` counts selected split decisions, including selections whose
children are all empty after cancellation or output pruning. It is not a count
of nonempty retained output regions. `stopped_regions` counts decisions per
region and axis; the returned representation is described by `region_count`.

The implementation PR must demonstrate the original six-qubit reproducer under
5 GiB, within its reported error bound, with peak RSS comparable to goal mode
under the same conditions; cancellation between branches with pointwise error
within the stated bound; unchanged exact/goal behavior; and an injected,
reverted mutation that fails each new test. Cover inactive levels, zero budget,
early stops, discarded probes, sparse/unequal prefixes, selected outputs,
spectators, and multiple axes. New comparisons use CLEAN `ai-run measure`
reports retained beside the results.

Wall time is a separate acceptance gate, alongside memory and numerical error.
Compare scheduler wall time (including leaf application, excluding shared input
and operator construction and the dense oracle) with goal mode on the original
six-qubit case using `RankGoal(8)`, and on a two-axis variant of the same input:
transform the first six bits as two interleaved three-bit axes, leaving the same
three spectators. Hold tolerance, leaf-application policy, maximum output depth,
input seed, provider, and thread count fixed between policies. Run each case in
a separate process using finished release binaries through `ai-run measure`.

Before any timed candidate run, register the complete case list, revisions,
repetition/warmup plan, median paired wall-time ratio `T_tolerance / T_goal`, and
per-case maximum acceptable slowdown in the implementation PR, and obtain the
maintainer's agreement on those limits. All registered cases must meet their
limits; a memory improvement alone cannot pass a failed wall-time gate. No
numerical slowdown limit or performance result is claimed by this design note.
The cap-32 workload remains an additional diagnostic (report time and RSS
alongside storage), not a promised rank target or a replacement for these gates.

Changing the SVD per-edge allowance to `d / sqrt(edges)` needs its own proof and
validation and is outside this change. A final fitting/recompression pass is
also outside this mode and does not replace compress-at-merge; see
[#1129](https://github.com/tensor4all/tensor4all-rs/issues/1129) for the separate
sum-fitting work. Output-norm estimation is a fallback requiring a
separate design decision if this allocation proves insufficient.

## Deferred work

- Adaptive interpolation (the M2 patch driver of the
  [tree adaptive patching roadmap](tree-adaptive-patching-roadmap.md); see
  [Adaptive interpolation ownership](#adaptive-interpolation-ownership)).
  Implemented in M2 ([tree-pqtci-driver.md](tree-pqtci-driver.md)).
- Common-refinement addition for different overlapping projector layouts.
  Delivered for `add` and `contract` by #1088 (`refine_to` and
  `common_refinement`); `contract_selected`, `contract_adaptive*`, and
  `add_with_patching` keep their exact-key behavior.
- Contraction between different named topologies.
- Generic tensor storage beyond `IdxTensor`.
- Removing `tensor4all-partitionedtt` after a separate maintainer decision.
- Extracting shared projector code; deletion of the old crate is the preferred
  deduplication step.

## Review record

Maintainer decisions recorded in this revision:

- adaptive interpolation is excluded; TreeTN-general adaptive patching remains;
- subdomain construction eagerly masks stored data;
- center is not stored and is passed explicitly to operations that require it;
- addition refines different overlapping projector layouts onto their common
  refinement (superseding the v1 rejection of #648/#661);
- `ExactParameterGain` counts logical tensor elements;
- deprecation is documentation-only with no fixed removal date;
- node names are generic, tensor storage is `IdxTensor`, dtype is homogeneous,
  and multiple site indices per node are supported;
- patch topology/site identities are exact, and contraction requires matching
  named topology; and
- provenance includes PartitionedMPSs.jl and the adaptive patching paper, but not
  TCIAlgorithms-derived code or license.

The 2026-08-17 issue reviews informed these decisions. The final cross-model
design review used `reviewer-flash-opencode-go` and recorded the verdict
`Correct-to-merge`. The same reviewer inspected the final combined staged diff;
after its requested scalar-node path tests were added, the fresh verdict was
also `Correct-to-merge`.

The adversarial follow-up review (issue
[#655](https://github.com/tensor4all/tensor4all-rs/issues/655)) closed with the
maintainer decisions below. The follow-up PR for #651 (#661) implemented
several remedies that the final maintainer decisions supersede; this revision
records the authoritative contract and that supersession. See also the
correction banner on `docs/worklogs/2026-08-20-partitioned-treetn-followups.md`.

Superseded by this revision (previously recorded for #661):

- the per-bond budget split and the claim that summed local SVD discards
  cannot exceed an advertised global `rtol`. The selected contract has **no**
  whole-network error bound; adaptive truncation uses volume-proportional
  local discarded-weight `cutoff` values (see the Adaptive patching section),
  documented only as best effort.

Recorded final decisions:

- the scalar partition truncation surface is `cutoff`, a local
  discarded-weight threshold applied independently at every local SVD
  factorization; `max_bond_dim` is a hard cap; the final whole-network norm
  error is best effort and never advertised as bounded;
- adaptive patching allocates absolute local thresholds volume-proportionally
  from one operation-pinned reference norm: `local_cutoff_p =
  cutoff * ||F||^2 * volume_p / total_volume`;
- patch site identities must agree in both full identity and dimension;
  constructors, projector validation, `patch_order`, and partition algebra
  reject equal-identity/different-dimension inputs with `SiteIndexMismatch`,
  and masking and splitting resolve the canonical site index before use;
- zero-node TreeTNs are rejected as subdomains with a typed `Empty`; an empty
  `PartitionedTreeTN` is a valid zero-norm object whose algebra requires
  operands;
- `add_with_patching` sums equal-key inputs instead of replacing them;
- non-finite or negative SVD cutoff/policy thresholds and `max_bond_dim == 0`
  are rejected before every shortcut by one shared core validator
  (`validate_svd_truncation_options`) reused by TreeTN, partition, and
  adaptive entry points;
- contraction output regions are refined on the uncontracted indices the input
  patches fix, so overlapping output regions are no longer a rejected
  limitation (see [Common refinement](#common-refinement));
- internal result construction collects, groups, and sorts duplicate projector
  contributions, exact-adds each group, truncates it once, and validates the
  full partition once;
- the deprecated `tensor4all-partitionedtt` crate keeps its frozen `rtol`
  surface; only the same-identity/different-dimension correctness fix applies
  to it.

Cross-model design verification for this revision passed before source edits:
read-only reviewer `deepseek-v4-flash-284b:max` (fork context) returned
`APPROVE` on the corrected design record with no blocking findings; the
`PatchingOptions::default().cutoff = 1e-24` value was separately confirmed by
the maintainer (accepted translation of the superseded `rtol = 1e-12`). A
fresh read-only review of the complete final diff by the same cross-model
reviewer also returned `APPROVE` with no blockers. Both verdicts are recorded
in `docs/worklogs/2026-08-21-partitioned-treetn-cutoff-contract.md`.
