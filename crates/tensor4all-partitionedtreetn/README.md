# tensor4all-partitionedtreetn

TreeTN-native partitioned tensor networks with eagerly masked subdomain
patches. The crate supports arbitrary named tree topologies, multiple site
indices per node, homogeneous `f64`/`Complex64` partitions, strict algebra, and
volume-proportional adaptive patching.

Adaptive patching is bond-cap-driven and independent of adaptive interpolation.

## Adaptive patched interpolation

`adaptive_interpolation::patched_interpolate` builds a partition directly from
a batch evaluator on an arbitrary named tree. It runs an interpolation engine
implementing `tensor4all_treetn::interpolation::TreeInterpolator` (for example
`tensor4all_treetci::TreeTciInterpolator`) on the whole domain, and otherwise
fixes the next site of `patch_order` and retries on every child. The crate
depends on the engine trait only, not on `tensor4all-treetci`.

The run takes the caller's `EvalContext` (a session the caller has already
entered, together with the caller's parallelism budget), and the evaluator
receives that same context. Every numerical stage - the engine call, the
re-embedding of fixed sites, the measurement of a stored patch, and the norm
readout - runs on that session, so a run completes inside a caller-held
engine, such as a scheduler lane's engine, and needs no process-global
warm-up. The returned partition and report are published as compact host
storage and stay usable after the session closes.

### Entries

Three entries run the same driver: one wave loop over the BFS generations of
the patch queue. A wave is dispatched, merged in canonical path order, and its
splits form the next one.

| Entry | Where a patch runs | Evaluator |
|---|---|---|
| `patched_interpolate` | the caller's `EvalContext`, one patch after another | `FnMut` |
| `patched_interpolate_on_lanes` | the engine of the `hataori_tenferro::TenferroLanes` lane that pulled it; each lane runs one patch at a time and may claim several per wave; the caller sizes each lane's engine | `Fn + Sync` |
| `patched_interpolate_mpi` (features `hataori-mpi` / `hataori-mpi-rsmpi-rt`) | the lane of the rank that `hataori::pmap_lanes` assigns the patch to; the root orchestrates waves and owns the result | `Fn + Sync` |

The schedule never changes the result contract: random sub-seeds come from the
seed and the patch path, counters are per patch and summed, references are
pinned while the single root patch runs, and `max_patches` is checked before a
wave is dispatched. A lanes run reproduces the serial report at one and two
lanes on the fixtures of `tests/adaptive_lanes.rs`; the rounding caveat of the
generic cached-evaluator path is unchanged.

The accuracy requirement is `PatchedInterpolationOptions::error_norm` with
`tolerance: ErrorTolerance { rtol, atol }`:

- `ErrorNorm::L2` (the default) is the unweighted discrete L2 error over the
  whole domain against `delta = max(atol, rtol * S)`, with `S` an L2 norm of
  the function. `L2Reference::Given(S)` is the usual choice;
  `L2Reference::Required` (the default) fails before any evaluation unless
  `rtol = 0` or the root has at most one site, and `L2Reference::MonteCarlo`
  is an explicit opt-in estimate that can loosen the allowance for localized
  functions. The allowance is split by patch volume (`rms_P(f - f~) <= tau`
  with `tau = delta / sqrt(|X|)`), and the driver measures every accepted and
  zero patch itself: exhaustively up to
  `VerificationOptions::max_exhaustive_points`, otherwise with the selected
  estimator `VerificationOptions::estimator` and an independent audit. The
  default `L2Estimator::ResidualTt` interpolates the residual from the patch
  corners and edges and takes its exact norm;
  `L2Estimator::UniformMonteCarlo` reproduces the M3 uniform sample. A failed
  measurement of a converged run reruns the engine with the worst points as
  pivots, then splits.
- `ErrorNorm::SampledMax` is the M2 criterion: the engine's sampled error
  estimate against `max(atol, rtol * max_reference)`. It is **neither** a
  certified bound nor a measured error, and makes no L2 claim.
- `ErrorNorm::MaxAbs` and `ErrorNorm::WeightedL2` are placeholders that fail
  with `UnsupportedNorm` before any evaluation.

Two optional bounds count patch size in generalized bits, one per active
(unfixed) site whatever its dimension. `min_patch_bits` stops splitting below
a minimum: a failing patch is then retained and reported as
`PatchStatus::ToleranceNotMet`, never certified, and the run reports
`GlobalL2Error::ToleranceNotMet`, whose error can exceed `delta`.
`capped_patches: CappedPatches::AcceptUpTo { bits }` accepts a patch that
reaches the bond cap when it has at most `bits` active sites and passes its
error check; larger capped patches split, and converged patches never split
for their size. Both default to the M3 behavior.

The opt-in `cache_candidates` starts every child patch from the largest
values of its inherited evaluation cache as well (no new evaluations). It
mitigates uniform-sampling misses of the `UniformMonteCarlo` estimator
without excluding them.

The report's `GlobalL2Error` states what an L2 run can claim. `Certified`
(every contribution exact or exhaustive, every patch within its allowance)
bounds the absolute error
`E <= delta (1 + GLOBAL_ROUNDING_MARGIN) + MEASUREMENT_ROUNDING_FACTOR * eps *
||f~||`, up to a calibrated (not proven) rounding model, and carries a conservative bound
on `E / ||f||` when `||f~||` exceeds `E`. `Audited` gives an estimate with a
standard error, never a bound; `AcceptanceOnly` (audits off) gives neither an
estimate nor a relative statement. `ToleranceNotMet` takes precedence when a
patch was retained without meeting its allowance; its `basis` says which of
the three applies to its measured value. Sampled measurements cannot bound
the L2 error of a black-box function.

Neither sampled estimator is a guarantee. Under
`L2Estimator::UniformMonteCarlo` both the acceptance sample and the audit are
uniform, so both can miss a localized feature that enters a patch only
through a corner or an edge, and the audit's standard error does not reveal
such a miss (it is computed from the same points); an `Audited` result can
then underestimate the error by orders of magnitude. Raising
`VerificationOptions::samples` makes this less likely but does not exclude
it. `L2Estimator::ResidualTt` starts its residual run from the patch corners
and edges instead, but its capped residual TT is still an estimate. Only
`Certified` results (every contribution exact or exhaustive) are guarantees.
See "Patch L2 estimators" in
[`docs/design/tree-patching-error-contract.md`](../../docs/design/tree-patching-error-contract.md).

- Patches are processed sequentially in FIFO order; each has an evaluation
  cache, so no point is evaluated twice, and measured values reach the
  children of a split. Patches with at most one active site are evaluated
  exactly without the engine.
- A patch whose candidate samples are all exactly zero is a zero patch under
  `SampledMax`; under L2 the zero approximation is measured first. Zero
  patches are reported in `PatchedInterpolationReport::zero_patches` and
  omitted from the partition.
- Randomness comes from per-patch seeds derived from
  `PatchedInterpolationOptions::seed`. At a fixed thread count, fresh-thread
  regressions cover raw-kernel and generic-path `f64` fixtures, including
  site-free and multi-site nodes. The original default-planner defect
  [tenferro-rs#1963](https://github.com/tensor4all/tenferro-rs/issues/1963) was
  closed by [#2014](https://github.com/tensor4all/tenferro-rs/pull/2014);
  the restored generic-path regressions pass at the pinned deterministic
  greedy planner. This is fixture evidence, not a guarantee for every layout,
  dtype or call history. The local generic-path M7 work remains accepted.
  Cross-process identity awaits a two-process test; identity across thread
  counts and machines is not promised. Norm-derived report fields have the
  exclusions documented under "Randomness and determinism" in
  `adaptive_interpolation`. #795 closed the tracking/test gap through #816;
  #793 fixed TreeTN site/edge ordering. `site_space` still has unspecified
  set iteration order.
- `PartitionedTreeTN::contract` and `to_treetn` order patches and contributions
  by the patch index signature and the patch's projectors in logical labels.
  Patches that tie on that metadata are ordered by a content digest of their
  payloads (leg roles, canonical bond labels, payload bit patterns), computed
  only inside a tie, so an input without metadata ties pays no extra pass over
  the data. A pair that ties on content as well is numerically identical, so any
  order gives the same bits, or it tied through a 64-bit digest collision or a
  payload that cannot be fingerprinted without materializing it (a
  backend-resident value); only reproducibility across processes is left to the
  structural components then. Two-process bitwise equality of `contract` is
  tested in `tests/patch_order_determinism.rs`.

The patch queue and pivot recycling derive from TCIAlgorithms.jl (MIT) through
the chain driver of the retired `tensor4all-partitionedtt` crate (removed in
#915 D3, settling #825); this crate carries `LICENSE-TCIALGORITHMS-MIT`.

## Truncation convention

The scalar adaptive truncation parameter is `PatchingOptions::cutoff`, a
non-negative dimensionless discarded-weight budget following the ITensorMPS
convention. It is a **cross-patch budget**, not an SVD truncation-policy knob,
and `PatchingOptions::allocation` selects how it is spread over the patches:

- `BudgetAllocation::Volume` (default, arXiv:2602.22372): one absolute local
  threshold `cutoff * ||F||^2 * volume_p / total_volume` is derived per
  operation and applied whole at every local SVD, and a patch whose squared
  norm is at most its threshold is dropped. This gives approximately uniform
  absolute accuracy over the domain.
- `BudgetAllocation::Norm`: every local SVD applies the relative squared
  tail-sum cutoff `cutoff` — the same rule as an ITensor-style relative cutoff
  in `TreeTN::truncate` — so each patch is accurate relative to itself, no patch
  is dropped, and no absolute budget is inherited by projected children.

Both are **best effort** for the final whole-network error; `max_bond_dim` is a
hard cap and takes precedence. No API in the existing adaptive-patching API
claims a global relative-error bound.

## Reconstruction with a global L2 tolerance

The separate `reconstruction` module accepts an immutable
`ReconstructionTarget`, a `ReconstructionTolerance { rtol, atol }`, and
`ReconstructionOptions`. It pins the target's L2 norm and accepts local
approximations only after checking their difference-network norms against
the fixed allowance `max(atol, rtol * reference_scale)`.

`ReconstructionTarget::from_partition` snapshots disjoint eager patches.
`from_tensor_products` retains independent factor pairs on the same named tree
topology, validates disjoint product supports, and computes each product norm
by multiplying factor norms before any product is formed.

`target_bond_dim` is a soft goal. Profitable sums are merged; over-goal terms
split only when rank improves. Otherwise the output keeps high-rank terms or
superposition lists. `ReconstructedTreeTN::regions()` exposes the disjoint
regions and their terms; `into_partition()` succeeds only when every region
has one term, and never silently sums a list. Its report contains an accumulated
measured-residual error bound; floating-point roundoff is not rigorously bounded.

Reconstruction reuses `patch_order` and `PatchSplitStrategy`: `Sequential`
tries only the next unprojected nontrivial index and stops on no gain or a
region-capacity limit; the default `ExactParameterGain` compares all permitted
candidates. Use an explicit MSB-first order with `Sequential` for contiguous
QTT intervals, independently of the indices' placement on the tree.

`ReconstructionTarget::from_subset_operator` prepares the images of an existing
linear operator (for example a quantics Fourier transform built elsewhere) on an
ordered subset of full site indices. Spectators keep their identity, dimension,
and node assignment. Selected indices that share one tree node are supported by
fusing the operator MPO nodes that carry them into one multi-site node, which
requires those operator nodes to form one connected group. The
transformed output norm is never measured and the images are never summed into
one network. `SubsetOperatorOptions::unitary` instead pins the amplification
factor: `false` (default) uses the selected-space operator's Frobenius norm as an
upper bound, `true` is a caller guarantee that the operator preserves the L2
norm (factor one). The preimage reference scale is multiplied by that factor and
successive applications propagate it. The operator's own construction error
stays separate from the reported reconstruction bound.

Run the asserted examples with
`cargo run --release -p tensor4all-partitionedtreetn --example reconstruct` and
`cargo run --release -p tensor4all-partitionedtreetn --example merge_refine`.
The [guide](https://tensor4all.org/tensor4all-rs/guides/partitioned-treetn.html#reconstruction-with-a-fixed-global-l2-tolerance)
includes the same executable sources.

`reconstruction::schedule_merge_refine` runs the complementary
input-merge/output-refine QFT trajectory instead of the greedy engine: level `t`
merges one input bit and fixes one output prefix bit, restricting each
contribution to its output region before adding it, so no sum over the whole
output domain is assembled. The preimage must be the dyadic input leaves of
the selected binary indices. Each leaf fixes a contiguous prefix, so leaf depths may
differ as long as the leaves form a prefix code; by default they must also cover all
`2^d` coordinate assignments, or a sparse subset under
`CoverageContract::ZeroForMissingLeaves`, where an omitted leaf contributes exactly
zero. `MergeRefineOptions` selects the output depth, the
work limit, a `merge_policy`, and the retained term budget;
`MergeRefineReport` records the structural counters plus the pinned allowance and
the measured bound; `pruned_regions` separately counts children cut by output
selection. `MergePolicy::Exact` keeps uniform, exact merging
(`error_bound` zero with default leaf application). `MergePolicy::RankGoal`
is adaptive: a region is merged without
splitting first and stops as soon as that candidate fits the goal, and a candidate
above the goal is refined only when its children store no more parameters in total
than the candidate they replace, because one split keeps one region per output child
(two in one axis, eight with three axes) and a projected child still keeps every
output site axis, so a rank drop by one is not a gain. A merged pair is combined only when
combining pays off, and merged items are truncated only within an equal share of
the allowance, so the measured bound never exceeds it. A merged or unpaired
contribution is dropped only when its measured norm fits its share of the allowance,
with `dropped_terms` and `dropped_error` reporting it and a fully dropped region
omitted while its measured norm still counts. Every measured component is recorded
once, at the level and region where it was measured, so `error_bound` does not grow
with the number of refined regions. Exceeding `max_terms` returns a
resource-limit error. `MergePolicy::Tolerance` compresses without a rank target:
every eligible axis is probed and minimum logical storage wins among unsplit,
single-axis and joint candidates. Only an incumbent and one trial are retained.
Absolute shares are allocated over potentially merging levels and disjoint
regions; unused allowance carries only between levels. `report().levels` records
allocation, retained error and before/after allowance; `application_error_bound`
is charged once. Rank-goal reports also expose its legacy discarded-probe
reservation cost through `budget_spent`.

`MergeRefineOptions::application` chooses how each input
leaf is transformed: exactly (the default); `OperatorApplication::Measured`, a
truncating application whose measured deviation from the exact one is charged to
the same bound; or `OperatorApplication::Certified`, a truncating application on
chain states that never forms the exact image and charges proved bounds within
a required share of the allowance; or `OperatorApplication::Isometric`, a fit
whose error is measured from its overlap under the caller's assertion that the
operator is an isometry (`SubsetOperatorOptions::unitary`), unresolved below
about `sqrt(eps)` of a leaf's norm. It excludes the operator's own isometry
defect unless the caller supplies a bound `defect >= ||A^H A - I||_2` through
`OperatorApplication::isometric_with_defect`, which charges
`sqrt(m^2 + defect ||x||^2)` per leaf and `sqrt(1 + defect)` amplification
per factor in a product. The schedule does not check `defect`. For the Fourier
transform, the default `OperatorApplication::isometric` (`defect = 0`) does not
include the proved Fourier defect in `error_bound`. To include it, take
`tensor4all-quanticstransform`'s `fourier_operator_error_bound` and pass its
`defect` to `isometric_with_defect`: with a positive caller defect,
`patched_fourier_transform` builds each axis from cores with a certified bound
`eps_i >= ||A_i - F_i||_2` and charges `max(defect, max_i (2 eps_i + eps_i^2))`.
That charge costs accuracy, so splits that pass by default can be rejected.
`OperatorApplication::isometric_measured` instead measures `||A x||^2` per leaf
and pass and charges `||A x - y||` itself, so `defect` only sets the
amplification between product factors; a measurement over its memory limit
falls back to the defect charge.
An application error above the allowance is rejected.
`schedule_merge_refine_product` applies several square factors pass by pass
under either certified or isometric application. Several coordinate axes may be transformed in one synchronized level through
`MergeRefineOptions::coordinate_groups`, each stating its own input and output order;
the transform is never padded and its length never changes. Per-input-branch refinement
depths remain follow-up work.

## Quick start

```rust
use tensor4all_core::{DynIndex, IdxTensor};
use tensor4all_partitionedtreetn::{
    add_with_patching, PatchSplitStrategy, PatchingOptions, SubDomainTreeTN,
};
use tensor4all_treetn::TreeTN;

let site0 = DynIndex::new_dyn(2);
let bond = DynIndex::new_dyn(2);
let site1 = DynIndex::new_dyn(2);
let left = IdxTensor::from_dense(
    vec![site0.clone(), bond.clone()],
    vec![1.0_f64, 0.0, 0.0, 1.0],
)?;
let right = IdxTensor::from_dense(
    vec![bond, site1],
    vec![1.0_f64, 0.0, 0.0, 1.0],
)?;
let tree = TreeTN::from_tensors(vec![left, right], vec![0usize, 1])?;
let patch = SubDomainTreeTN::from_treetn(tree)?;
let result = add_with_patching(
    vec![patch],
    &0,
    &PatchingOptions {
        cutoff: 0.0,
        max_bond_dim: Some(1),
        patch_order: vec![site0],
        split_strategy: PatchSplitStrategy::Sequential,
        ..PatchingOptions::default()
    },
)?;

assert_eq!(result.len(), 2);
assert!(result.values().all(|patch| patch.max_bond_dim() <= 1));
# Ok::<(), Box<dyn std::error::Error>>(())
```

All flat tensor buffers use column-major order: the first listed index varies
fastest. Coordinates are zero-based. An operation that truncates or contracts
requires an explicit existing TreeTN node name as its center.

## Documentation

- [Tensor4all-rs user guide](https://tensor4all.org/tensor4all-rs/)
- [Partitioned TreeTN guide](https://tensor4all.org/tensor4all-rs/guides/partitioned-treetn.html)
- [API reference](https://tensor4all.org/tensor4all-rs/rustdoc/tensor4all_partitionedtreetn/)
- [Migration design](../../docs/design/partitioned-treetn.md)
- [Provenance and citation policy](../../docs/PROVENANCE_AND_CITATION_POLICY.md)

The `tensor4all-partitionedtt` crate this one replaced was removed in #915 D3
(settling #825); the [Partitioned TreeTN guide](https://tensor4all.org/tensor4all-rs/guides/partitioned-treetn.html)
maps its entry points onto this crate's.
