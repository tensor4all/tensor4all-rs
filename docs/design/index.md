# Design Documents

## Architecture & Backend

| Document | Description |
|----------|-------------|
| [t4a_unified_tensor_backend.md](./t4a_unified_tensor_backend.md) | Unified tensor backend design (tenferro-rs integration) |
| [tenferro-main-session-migration.md](./tenferro-main-session-migration.md) | First issue #623 slice: pin current tenferro main and migrate internal CPU calls to its canonical session API |
| [explicit-cpu-execution-context.md](./explicit-cpu-execution-context.md) | Issue #663 explicit plain, graph, eager-AD, and logical reconstruction context |
| [explicit-engine-migration.md](./explicit-engine-migration.md) | Issue #1376 inventory of every operation that still runs without an explicit engine, the tenferro comparison, the proposed parameter/token shape, and the staged removal of `global-defaults` |
| [tensorbackend-session-entry.md](./tensorbackend-session-entry.md) | Issue #623 slice: centralize concrete CPU sessions on explicit contexts before CUDA dispatch |
| [859-f1-core-operation-seam.md](./859-f1-core-operation-seam.md) | Issue #859 package F1, slice 1: pairwise contraction on a caller-held explicit session, its supported representations, typed refusals and evidence plan |
| [859-f3-g0-stage-budget.md](./859-f3-g0-stage-budget.md) | Issue #670 / #859 F3: the measured worker-count diagnosis of the G0-shaped TreeTCI path (about 40% slower with four or more workers than with one) and what remains open |
| [859-dual-frontend-coexistence.md](./859-dual-frontend-coexistence.md) | Issue #859 milestone B0: recorded coexistence baseline, legacy entry-site inventory, and the specified opt-in explicit/concrete frontend |
| [869-core-cuda-feature-mismatch.md](./869-core-cuda-feature-mismatch.md) | Issue #869 typed rejection of execution contexts a core build cannot support, including the backend-CUDA-without-core-CUDA build |
| [cuda-tree-contraction.md](./cuda-tree-contraction.md) | Issues #623/#553 single-CUDA explicit transfer and TreeTN contraction vertical slice |
| [context-scoped-src-contraction.md](./context-scoped-src-contraction.md) | Issue #720 caller-owned context construction, factorization, adaptive decisions, and CUDA-resident SRC |
| [torch_backend.md](./torch_backend.md) | PyTorch backend design exploration |
| [tenferro_ad_scalar_operator_extension_note.md](./tenferro_ad_scalar_operator_extension_note.md) | Tenferro AD scalar operator extension notes |
| [build-profiles.md](./build-profiles.md) | Debug-free ordinary Cargo profiles, the opt-in full-debug release profile, and the backend-provider feature convention and supported configurations |
| [core-krylov-cg.md](./core-krylov-cg.md) | Matrix-free conjugate gradients, true-residual convergence, breakdown errors, and KrylovKit provenance |
| [core-krylov-bicgstab.md](./core-krylov-bicgstab.md) | Matrix-free BiCGSTAB, scaled short recurrence, true-residual restarts, and breakdown semantics |
| [repository-growth-review.md](./repository-growth-review.md) | Issue #917 advisory file-size review, shared reviewer/backtest logic and rollout evidence |

## Tensor Networks

| Document | Description |
|----------|-------------|
| [packed-treetn-hdf5.md](./packed-treetn-hdf5.md) | Issue #1795 packed HDF5 layout for many TreeTNs: schema decisions, checks on untrusted files, and limits |
| [treetn-vector-space.md](./treetn-vector-space.md) | Exact TreeTN vector algebra, full-index identity, gauge-preserving scaling, read-only norms, and explicit Krylov compression |
| [tree-tci-cleanup.md](./tree-tci-cleanup.md) | Unassigned numerical selection, bounded evaluation/cache, and general-tree correctness contracts; assigned-feature exclusions and dependencies |
| [treetn-fourier-construction.md](./treetn-fourier-construction.md) | Shared chain LU compression and Fourier operator construction for TreeTN |
| [fourier-mpo-error-bound.md](./fourier-mpo-error-bound.md) | Issue #1777: certified `||A - F||_2` bound for the Chen–Lindsey Fourier MPO. Route A covers the uncompressed interpolant (interpolation, core rounding with exactly checked `sin`/`cos`, propagation, `sqrt(N)` conversion); route B covers the LU compression sweeps. Opt-in defect for patched isometric application; informative up to about `R <= 30` |
| [interpolativeqtt-mpi.md](./interpolativeqtt-mpi.md) | Collective MPI execution, hybrid lane scheduling, host wire and converged errors for interpolative patches |
| [patched-interpolative-qtt.md](./patched-interpolative-qtt.md) | Dyadic Chebyshev patches, error/rank acceptance and caller-owned CPU lanes |
| [adaptive-tci-interpolation.md](./adaptive-tci-interpolation.md) | Adaptive TCI patching, convergence, pivot recycling, and structured embedding |
| [treetci-termination.md](./treetci-termination.md) | TreeTCI stopping reasons, sampled convergence, global-search scheduling, and limit precedence |
| [adaptive-tci-parallel-execution.md](./adaptive-tci-parallel-execution.md) | Optional Hataori/Rayon/MPI patch scheduling and one-pass cache projection |
| [partitionedtt-projector-invariants.md](./partitionedtt-projector-invariants.md) | Issue #634 design for coherent projector identity, validation, and transactional PartitionedTT mutation |
| [partitioned-treetn.md](./partitioned-treetn.md) | Issue #648 migration design for TreeTN-native eager partitioning and adaptive patching |
| [tree-adaptive-patching-roadmap.md](./tree-adaptive-patching-roadmap.md) | Milestone roadmap for adaptive patched interpolation, contraction, and parallel execution on arbitrary trees |
| [treetn-contraction-outcome.md](./treetn-contraction-outcome.md) | Proposal: TreeTN contraction outcome report and rank-threshold early abort (tree patching M6) |
| [tree-interpolation-engine-seam.md](./tree-interpolation-engine-seam.md) | Engine-agnostic tree interpolation contract in treetn and its TreeTCI implementation (tree patching M1, implemented) |
| [tree-interpolation-edge-pivots.md](./tree-interpolation-edge-pivots.md) | Proposal: optional selected edge pivots through the interpolation engine seam for a future recursive split-selection study; not implemented |
| [tree-pqtci-driver.md](./tree-pqtci-driver.md) | Sequential adaptive patched interpolation driver in partitionedtreetn (tree patching M2, implemented) |
| [tree-pqtci-split-selection.md](./tree-pqtci-split-selection.md) | M5 literature review and open decisions for split-site selection, patch-size bounds, and sibling merging |
| [tree-pqtci-patch-size-bounds.md](./tree-pqtci-patch-size-bounds.md) | Minimum patch size and capped-patch size bound of tree pQTCI (tree patching M5 open questions 2 and 4; implemented, open issue 1 provisional) |
| [tree-patching-error-contract.md](./tree-patching-error-contract.md) | Measured L2 error contract (certified where exact or exhaustive and within the allowance, estimated where sampled), user-selectable error norm, and per-patch budget for tree adaptive patching (tree patching M3; interpolation side implemented, open questions 1, 2, 4, 5, 8, and 9 decided; amended by the M5 patch-size bounds) |
| [tree-patching-findings.md](./tree-patching-findings.md) | Verified facts about current code used by the tree patching milestones: contraction reporting, element-wise product, fixed sites, patch representation, avoidable overhead, sparse storage decision |
| [orthogonal-target-reconstruction.md](./orthogonal-target-reconstruction.md) | Fixed global L2 target, gain-driven reconstruction, superpositions, subset-QFT integration, and the level-coupled merge-refine schedule |
| [merge-refine-parallel-execution.md](./merge-refine-parallel-execution.md) | Parallel merge-refine (patched Fourier, issue #1497): candidates of one region as parallel waves with regions in order, canonical sum/report order, live memory; earlier proposals and serial baseline evidence |
| [merge-refine-parallel-integration-plan.md](./merge-refine-parallel-integration-plan.md) | Issue #1497 owners, blocking contracts and acceptance evidence for the parallel merge-refine rollout, including the input-parent seam |
| [gse-chain-mps-algorithm.md](./gse-chain-mps-algorithm.md) | Chain MPS global subspace expansion analysis for TreeTN GSE-TDVP planning |
| [itensormps-compatible-zipup.md](./itensormps-compatible-zipup.md) | ITensorMPS-compatible chain zip-up contraction schedule and policy-aware decomposition follow-up |
| [fit-sum.md](./fit-sum.md) | Variational fitting of compatible TreeTN sums without exact direct-sum materialization |
| [density-matrix-sum.md](./density-matrix-sum.md) | Density-matrix summation, cross-term environments, and discarded-weight error estimates |
| [linsolve-one-site-als.md](./linsolve-one-site-als.md) | One-site ALS linear solves: fixed ranks, exact QR transport, and validation scope |
| [linsolve-local-solver-selection.md](./linsolve-local-solver-selection.md) | GMRES, CG and BiCGSTAB selection for ALS/MALS local equations |

## Automatic Differentiation

| Document | Description |
|----------|-------------|
| [three_mode_ad_design.md](./three_mode_ad_design.md) | Three-mode automatic differentiation design |

## Julia Compatibility

| Document | Description |
|----------|-------------|
| [quanticstransform_julia_comparison.md](./quanticstransform_julia_comparison.md) | Quantics transform Julia compatibility analysis |
