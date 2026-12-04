---
name: use-tensor4all-rs
description: Use the tensor4all-rs Rust tensor-network library (TCI, quantics tensor trains, tree tensor networks, partitioned TreeTNs, DMRG/TDVP/GSE time evolution, and adaptive patching). Use when working with `tensor4all-*` crates (core/simplett/tensorci/quanticstci/treetn/partitionedtreetn/...), their `IdxTensor`/`SimpleTensorTrain`/`TreeTN`/`QuanticsTensorCI2`/`PartitionedTreeTN` APIs, or the `dmrg`/`tdvp`/`gse_tdvp`/`add_with_patching`/`patched_interpolate` entry points. Also when porting ITensors.jl, QuanticsTCI.jl, or TCI patterns to Rust, or debugging column-major, `rtol`, or 0-vs-1 indexing mismatches in tensor4all-rs code.
license: MIT
---

# Use tensor4all-rs

tensor4all-rs is a Rust workspace of tensor-network crates — TCI, quantics tensor trains (QTT), and tree tensor networks (TreeTN) — inspired by ITensors.jl / ITensorNetworks.jl. Two rules run through everything: **column-major** dense layout, and **conventions** that differ per crate (indexing base, tolerance name). Both bite silently — check them every time.

The library is a **stack**: a layered set of crates where each layer builds on the one below. Land on the right layer before writing code, then honor the conventions that span every layer.

## 1. Set up the project

The library is **not on crates.io**; declare a git or path dependency, and build in release.

```toml
[dependencies]
# Current main; Cargo.lock records the resolved commit:
tensor4all-simplett = { git = "https://github.com/tensor4all/tensor4all-rs", package = "tensor4all-simplett" }
# The context-free API (no execution-context argument) needs this opt-in:
tensor4all-core = { git = "https://github.com/tensor4all/tensor4all-rs", package = "tensor4all-core", features = ["global-defaults"] }
# Exact source revision or release:
# tensor4all-simplett = { git = "https://github.com/tensor4all/tensor4all-rs", rev = "<sha>", package = "tensor4all-simplett" }
# tensor4all-simplett = { git = "https://github.com/tensor4all/tensor4all-rs", tag = "<release-tag>", package = "tensor4all-simplett" }
# Local checkout — path relative to your Cargo.toml:
# tensor4all-simplett = { path = "../tensor4all-rs/crates/tensor4all-simplett" }
```

This skill tracks `main`; a release tag may not contain every API described below. Add each crate that your code imports directly. Do not add transitive crates that you never name.

- **Import the crate's `prelude`** — the established user-facing crates (`tensor4all-core`, `tensor4all-simplett`, `tensor4all-treetn`, `tensor4all-itensorlike`, `tensor4all-tensorci`, `tensor4all-quanticstci`, `tensor4all-aci`, `tensor4all-interpolativeqtt`) ship a `prelude` re-exporting their public traits plus the types needed to call them. `tensor4all-partitionedtreetn` intentionally exposes its small concrete API at the crate root; import `Projector`, `SubDomainTreeTN`, `PartitionedTreeTN`, `ErrorNorm`, `ErrorTolerance`, `L2Reference`, and the adaptive patching functions directly, and `patched_interpolate` with its options and report types from its `adaptive_interpolation` module. Start with the owning crate's documented imports instead of guessing trait imports; a missing trait import is the top first-try failure (`error[E0599]`).

- **One CPU backend on every platform.** tenferro runs the pure-Rust faer-backed stack (`tlinalg`, `cpueinsum`, `tcontract`) on Linux, Windows and macOS alike; there is no CPU backend feature to choose and no BLAS/LAPACK to link, so a plain dependency compiles and links standalone (no `RUSTFLAGS`). The former `tenferro-cpu-platform`, `tenferro-cpu-faer`, `tenferro-system-blas` and `tenferro-provider-inject` features no longer exist.
- **The context-free API is opt-in: enable `global-defaults` on `tensor4all-core`.** Operations without an execution-context argument (`contract`, `svd`, `norm`, `TreeTN::contract`, TCI from a function, ...) run on one process-global CPU context only when `tensor4all-core/global-defaults` is on; library defaults leave it off. Without it they return `ExecutionContextEntryError::NoContext` ("no execution context ...") instead of choosing an engine. Either enable the feature, or build a `CpuExecutionContext` and use the `*_in` / `*_on_session` entry points.
- **The dense kernels underneath are `colmat`.** The SVD/QR/LU/eigendecomposition kernels that `tensor4all-tensorbackend` reaches run through tenferro's CPU linear algebra and `tlinalg` onto `colmat` (the `faer` fork formerly published as `t4a-faer`; `Cargo.lock` is authoritative for the version). It carries truncated LU (`max_rank` / `abs_tol` / `rel_tol`, [tensor4all/faer#294](https://github.com/tensor4all/faer/issues/294)), which `tensor4all-tensorbackend`'s capped full-pivot LU uses. LUCI's dense square path still factorizes fully and drops rank afterwards (`crates/tensor4all-core/src/matrixluci/dense.rs:146-165`), while the RSI row ID and the rectangular path use the internal rrLU with early stopping (`max_bond_dim` caps the elimination loop, and the tolerances stop it before further elimination); moving all three onto faer's truncated LU is tracked in [#1157](https://github.com/tensor4all/tensor4all-rs/issues/1157). For a matrix routine the wrappers do not expose, read faer's [usage skill](https://github.com/tensor4all/faer/blob/main/skills/faer-usage/SKILL.md) before hand-writing the kernel.
- **Build with `--release`.** Tensor linalg in debug is orders of magnitude slower; TCI and DMRG are unusable without optimization. For benchmarks set `opt-level = 3` (and `lto`, `codegen-units = 1`).
- **IdxTensor scalars** are `f32`, `f64`, `Complex32`, and `Complex64` (`num-complex` 0.4). Compact `Storage` snapshots keep the tensor's own scalar kind for all four dtypes - a narrow tensor is not promoted to `f64`/`Complex64`. Recipes that build random tensors assume you add `rand` + `rand_chacha` (matching the library's `0.9`) as dev-dependencies.
- **CUDA is experimental and explicit.** Enable `tenferro-cuda` on `tensor4all-core` and `tensor4all-treetn`, then follow [`docs/book/src/tutorials/gpu/cuda-tree-contraction.md`](../../docs/book/src/tutorials/gpu/cuda-tree-contraction.md). The current surface is ordinal-0 upload, dense untracked same-dtype TreeTN full contraction, and download—never assume automatic transfer, CPU fallback, SVD/QR/truncation, TCI/ACI, or multi-GPU support.
- **`tensor4all-tensorbackend` is low-level infrastructure** — prefer the higher-level crates for scalars, storage, and linalg; depend on it directly only for its building blocks (`Matrix`, and `CpuExecutionContext` built from this crate's own `CpuBackend` when an API asks for one), and never create an unconfigured fallback backend in operation code. `tensor4all-core` hosts the TCI substrate (`CachedFunction`, `MultiIndex`, rrLU/LUCI) since the former `tensor4all-tcicore` was dissolved into it: depend on core for `CachedFunction` and `MultiIndex`.

Done when `cargo build --release` succeeds and a constant TT evaluates:

```rust
use tensor4all_simplett::prelude::*;
let tt = SimpleTensorTrain::<f64>::constant(&[2, 2], 1.0);
assert!((tt.evaluate(&[0, 0])? - 1.0).abs() < 1e-12);
# Ok::<(), Box<dyn std::error::Error>>(())
```

## 2. Land on the right crate

Match the goal to the crate. This is the leading decision — the rest follows.

| Goal | Crate |
|------|-------|
| TCI on a black-box function, high level | `tensor4all-quanticstci` |
| TCI with fine-grained, low-level control | `tensor4all-tensorci` |
| Experimental sketched Hadamard products of existing trees | `tensor4all-treersi`; independently validate actual product error |
| Tree-structured cross interpolation | `tensor4all-treetci` |
| Elementwise ops on tensor trains (ACI) | `tensor4all-aci` |
| Simple TT: create / evaluate / compress | `tensor4all-simplett` |
| TT with ITensors.jl-style named indices, orthogonality center | `tensor4all-itensorlike` |
| Tree tensor networks, arbitrary topology; DMRG/TDVP/GSE sweeps | `tensor4all-treetn` |
| Quantics transform operators (shift, flip, Fourier, affine) | `tensor4all-quanticstransform` |
| Interpolative QTT construction (serial, caller-owned lanes, optional MPI patches) | `tensor4all-interpolativeqtt` |
| Partitioned TreeTN subdomains and adaptive patching | `tensor4all-partitionedtreetn` |
| Adaptive patched interpolation of a function on a named tree | `tensor4all-partitionedtreetn::adaptive_interpolation` + an engine (`tensor4all-treetci::TreeTciInterpolator`) |
| Core Index / Tensor / contraction / SVD-QR-LU | `tensor4all-core` |
| HDF5 I/O compatible with ITensors.jl | `tensor4all-hdf5` |
| C FFI for language bindings | `tensor4all-capi` |

For each crate's key types and entry points, read [`references/crates.md`](references/crates.md).

## 3. Read the authoritative API, not the source

tensor4all-rs keeps source and rustdoc as the API source of truth, and generates a plain-text API dump you should read first:

- **`target/api-dump/*.md` in a repository checkout** — generated and completeness-checked by `cargo run -p xtask --release -- api-dump`. Read the relevant generated file when present; never hand-edit or commit it.
- **rustdoc** — `cargo doc -p <crate> --open`, or online at `https://tensor4all.org/tensor4all-rs/rustdoc/<crate>/`.
- **mdBook user guide** — `docs/book/src/` (run `mdbook serve docs/book`). Online: `https://tensor4all.org/tensor4all-rs/`. The guide snippets are runnable and CI-checked.

Only read source when the API doc is insufficient. For concrete task patterns (build a TT, run TCI, apply a quantics transform, contract a TreeTN), pull the recipe from [`references/recipes.md`](references/recipes.md) rather than reconstructing from memory.

## 4. Honor the cross-cutting conventions

These apply across crates and fail silently when ignored. Check them against every data-handling path.

**Dense layout is column-major (Fortran order).** `IdxTensor::from_dense(indices, data)` and all flat buffers, `reshape`, the C API, and HDF5 use column-major: the **first listed index varies fastest**. Matches Julia / ITensors.jl. When feeding NumPy data, use `order="F"`.

**Indexing is 0-indexed everywhere.** Rust sites and grid indices are **0-indexed**, unlike ITensors.jl / QuanticsTCI.jl (1-indexed); QuanticsTCI.jl scripts must subtract 1 from grid indices at the call boundary. This includes `tensor4all-quanticstci` (its callback receives 0-indexed grid indices as `&[usize]`), the low-level `tensor4all-tensorci::crossinterpolate2` (`0..local_dim`), and `tensor4all-partitionedtreetn::adaptive_interpolation::patched_interpolate` (full-domain 0-indexed pivots and patch coordinates).

**SVD truncation uses `rtol`, not `cutoff`.** ITensors.jl uses `cutoff`; convert with `rtol = sqrt(cutoff)` (so `cutoff=1e-10` → `rtol=1e-5`). Algorithm-specific option structs such as `CompressionOptions` and `TCI2Options` instead name their threshold `tolerance`; check the exact type. **Exception: `tensor4all-partitionedtreetn`'s adaptive surface uses `cutoff` directly** (ITensorMPS convention): `PatchingOptions::cutoff` and `truncate_adaptive(..., cutoff, allocation, ...)` are a discarded-weight budget, 1:1 with ITensors `cutoff` (old root-relative value translates as `cutoff = old_rtol²`), best effort for the final whole-network error — never a bound. It is a cross-patch budget, not an SVD knob: `PatchingOptions::allocation` spreads it as an absolute volume-proportional per-patch threshold (`BudgetAllocation::Volume`, default) or as a per-SVD relative cutoff (`BudgetAllocation::Norm`). Convert a caller's `rtol` with `cutoff = rtol²` at the boundary. Singular values are indexed `s[[0, i]]`, not `s[[i, i]]`.

**Sweep counts differ by API.** TreeTN `ApplyOptions` uses `nfullsweeps` (each edge visited twice, forward+back); TreeTN DMRG/TDVP options call the same unit `nsweeps`. `tensor4all-itensorlike` uses `nhalfsweeps`, with `nfullsweeps = nhalfsweeps / 2`; its `ContractOptions`/`LinsolveOptions` provide `with_nsweeps(n)` = `with_nhalfsweeps(2 * n)`.

**Quantics bits are big-endian.** Site 0 = most-significant bit, site R-1 = least-significant. `quantics_fourier_operator` output is **bit-reversed** frequency order. `quanticscrossinterpolate_discrete` requires all grid dimensions equal and powers of 2.

**Prefer generic APIs over scalar-specific names.** `f32`, `f64`, `Complex32`, and `Complex64` flow through the same generic entry points. `*_f64` / `*_c64` names exist only at the C-API / FFI boundary.

**No hidden dense materialization in production paths.** `to_dense()`, `contract_to_tensor()`, and full-network `evaluate`-every-element loops are for tests and small examples only — they scale as the product of index dimensions. For long TT / TreeTN comparisons use a direct-sum difference plus a tensor-network norm, or sampled `evaluate()` checks. `ApplyOptions::naive()` is local exact apply (bond dims may grow as products), not full dense.

**Index identity is full-index equality, not `id()`.** Two indices with the same id but different prime level, tags, or direction are distinct. Key maps and sets by the full `Index` value. Select concrete legs/sites by passing the full `Index`, never an id. `AdaptiveInterpolateOptions::patch_order` is an exact full-`Index` permutation; `tensor4all-partitionedtreetn::PatchingOptions::patch_order` accepts a partial order but every entry must be an exact full site-index identity — matching by id alone is rejected.

## 4.5 Common pitfalls

- **`TensorTrain` / `MPS` / `MPO` share one representation.** In `tensor4all-itensorlike`, `TensorTrain` (tree-based), `MPS`, and `MPO` are the same underlying type; MPS-like (1 site index per node) vs MPO-like (2 site indices per node) is a runtime property (`is_mps_like`/`is_mpo_like`), not a type. `tensor4all-simplett`'s positional chain type is a *different* type named `SimpleTensorTrain`. Use the representation-specific error type: `tensor4all_simplett::SimpleTensorTrainError` for `SimpleTensorTrain`, or `tensor4all_itensorlike::TensorTrainError` for the tree-based `TensorTrain`.
- **MPO-MPO contraction has two layers.** `tensor4all-simplett` (positional `SimpleTensorTrain`, `ContractionOptions`) and `tensor4all-treetn` (TreeTN, `apply_linear_operator`) both contract MPOs, but they are different API layers with different topology models. The TreeTN route is the canonical/general path used by the higher-level APIs; use it unless you specifically want the lightweight positional path.
- **Contraction method changes cost and reliability.** In `tensor4all-treetn`, MPO contraction supports different methods (naive / zip-up / fit, selected via `ContractionOptions::method` / `ApplyOptions`). The positional `tensor4all-simplett` layer exposes the naive and zip-up algorithms directly (`contract_naive` / `contract_zipup`), with compression controlled by its own `ContractionOptions` (`tolerance`, `max_bond_dim`, `factorize_method`). The default is a deliberate tradeoff; benchmark the method for your sizes. `naive` means local exact tensor-network contraction (not full dense materialization) unless the docs explicitly say dense/reference.
- **ACI tolerance scaling.** The option is named `scale_tolerance` (not `rescale_tolerance`). Enable it when the target function's scale varies across the domain: it makes the convergence tolerance scale-relative. It is not an accuracy certificate — hold out samples and check per-sweep diagnostics, and be aware of the early-convergence caveat tracked in tensor4all-rs issue #572.
- **0-indexing everywhere.** Sites and grid indices are 0-indexed in Rust (unlike ITensors.jl's 1-indexing). QuanticsTCI.jl scripts must subtract 1 from grid indices at the call boundary.
- **Bond cap / tolerance vocabulary.** The bond-dimension cap is `max_bond_dim: Option<usize>` (`None` = unlimited) everywhere — ITensors.jl `maxdim` maps to `max_bond_dim: Some(d)`, and `cutoff` maps to `rtol` with `rtol = sqrt(cutoff)`. See `docs/book/src/conventions.md`. Exception: `tensor4all-partitionedtreetn` adaptive patching uses `cutoff` directly (local discarded weight, best effort, no global bound).

## 5. If you are inside the tensor4all-rs repo itself

This skill is for *using* the library. If the working tree is the tensor4all-rs checkout (you see `AGENTS.md` and `REPOSITORY_RULES.md`), the repo's own rules take over — this skill does not override them:

- Read `AGENTS.md` then `REPOSITORY_RULES.md` before non-trivial work (`AGENTS.md` first points to the shared `tensor4all-agent-rules` repo). Early development: no backward compatibility; remove deprecated code.
- Follow the repo's Rust rules — `thiserror` typed errors in library APIs, `anyhow` only for internal plumbing/binaries/examples/tests, no `unwrap()`/`expect()` in library code. For general Rust idiom, lean on the `rust-skills` skill; this repo hard-enforces the error-handling and no-unwrap rules even where a generic style guide would leave it to judgement.
- Run `cargo fmt --all` and `cargo clippy` before committing. Doc examples must run with real assertions (no `ignore`/`no_run`); verify with `cargo test --doc --release --workspace` and `./scripts/test-mdbook.sh`.
- Dense linalg, SVD/QR/einsum go through `tensor4all-tensorbackend` wrappers (don't write hand-rolled matrix kernels, don't form explicit inverses — use solves). Graph traversals use `petgraph` (via `node_name_network` / `site_index_network`).

## Linear solves

For a global Krylov solve over a whole tree, nonempty `TreeTN` implements
`tensor4all_core::TensorVectorSpace`: use `gmres_with_truncation` or
`restart_gmres_with_truncation` and supply an explicit TreeTN truncation callback.
The vector-space algebra never truncates implicitly. Operator outputs must keep
the full physical indices; call `reindex_site_space_like` explicitly when
node-by-node matching is intended. Trait norms canonicalize a copy; elementwise
extrema are unsupported, and the core's f32/Complex32 QR/SVD restrictions apply.
See the [checked branched-tree example](../../crates/tensor4all-treetn/examples/gmres_tree.rs).

`tensor4all_treetn::square_linsolve` and `tensor4all_itensorlike::linsolve`
solve `(a0 I + a1 A)x = b`. Both `LinsolveOptions` types default to two-site
MALS (`nsite=2`) with projected GMRES as the local solver.

The local solver is chosen with
`.with_local_solver(LocalSolver::Cg(CgOptions::default()))` or
`LocalSolver::BiCgStab(BiCgStabOptions::default())`; `tensor4all-itensorlike`
re-exports `LocalSolver`, `CgOptions` and `BiCgStabOptions`. CG requires the
effective affine operator to be HPD. CG/BiCGSTAB use their native tolerances
and budgets, and the `gmres_*` controls must keep their defaults with them
(changed values are rejected). Core breakdown and operation errors propagate;
no other solver is tried.

Two-site MALS can adapt ranks by SVD. Use
`.with_nsite(1)` for one-site ALS and single-node systems: exact QR transports
the center, ranks cannot grow without enrichment, and redundant dimensions may
shrink. Supply a sufficient initial bond space, or (TreeTN only) add
`.with_enrichment(ResidualEnrichment::default())` to grow bonds from the
local residual. Explicit bond caps/SVD policies are invalid in
one-site mode. TreeTN results expose the true residual and convergence status;
the MPS facade returns the swept state.

## Sources of truth

- Library APIs: source + rustdoc (online rustdoc at `https://tensor4all.org/tensor4all-rs/rustdoc/tensor4all_core/`).
- Generated API dump: `target/api-dump/` (from `cargo xtask api-dump`; do not edit or commit).
- User guide: `docs/book/src/` (mdBook); online `https://tensor4all.org/tensor4all-rs/`.
- In a repository checkout, the developer entry point is `AGENTS.md`; durable repo rules are in `REPOSITORY_RULES.md`; shared agent rules live in the `tensor4all-agent-rules` repo.
- Julia bindings: https://github.com/tensor4all/Tensor4all.jl (wraps `tensor4all-capi`).
- Repository paths: design docs `docs/design/index.md`; plans `docs/plans/`; C API design `docs/CAPI_DESIGN.md`; provenance/citation `docs/PROVENANCE_AND_CITATION_POLICY.md`.

For MPI interpolative patches, select one of `hataori-mpi` or
`hataori-mpi-rsmpi-rt` and call `interpolate_patched_nd_mpi` with the
communicator, caller-owned `TenferroLanes`, and `root: i32`. All ranks enter
collectively with matching numerical arguments/lane counts on the initialization
thread (FUNNELED or stronger). Root returns `Some(patches)`; peers return `None`.
Use the crate's checked `examples/patched_mpi.rs` and
`docs/design/interpolativeqtt-mpi.md` for execution and error contracts.
