# tensor4all-rs crate reference

Per-crate key types and entry points. Pull the crate you landed on in step 2 of `SKILL.md`.
Signatures are abbreviated; confirm exact shapes in `target/api-dump/` or rustdoc before relying on them.
All `tensor4all_*` crate names map to `tensor4all-<name>` packages.

## tensor4all-core — foundation

Indices, dynamic-rank tensors, contraction, factorization. Most other crates re-export from here.

- `krylov::bicgstab(apply_a, &b, &x0, &BiCgStabOptions) -> Result<BiCgStabResult<T>, KrylovError>` —
  matrix-free BiCGSTAB over `TensorVectorSpace` for real nonsymmetric and complex
  non-Hermitian operators. Options `{ max_iter, rtol, atol }` default to
  `100`, `1e-10`, `0`. The true-residual threshold is `max(atol, rtol*||b||)`;
  `residual_norm` is absolute. Intermediate-step convergence consumes one cycle.
  An optimistic estimate restarts from the true residual within the cycle budget.
  Working vectors are rescaled by powers of two. Detected recurrence breakdowns
  return `KrylovError::NumericalBreakdown`, including for invertible operators.

- `krylov::cg(apply_a, &b, &x0, &CgOptions) -> Result<CgResult<T>, KrylovError>` —
  matrix-free conjugate gradients over `TensorVectorSpace` for Hermitian
  positive-definite operators. `CgOptions { max_iter, rtol, atol, hermitian_tol }`;
  defaults `100`, `1e-10`, `0`, `1e-10`. Convergence uses the true residual
  `||b-Ax|| <= max(atol, rtol*||b||)`. `CgResult::residual_norm` is absolute;
  `GmresResult::residual_norm` is relative by default. No preconditioning,
  truncation, or TreeTN local-solver selection is included.
  Working vectors are rescaled by powers of two. The Hermitian check applies
  `hermitian_tol * max(1, |q|)` to `q = p^H A p / p^H p`.

- `Index` (alias `DynIndex = Index<DynId, TagSet>`) — identifies a tensor axis by unique identity, optional tags, optional prime level.
  - `Index::new_dyn(dim)` — site index, auto id, no tags.
  - `Index::new_dyn_with_tag(dim, tag) -> Result` — named index.
  - `DynIndex::new_bond(dim) -> Result` — bond index; fallible (metadata validated).
  - `.prime()` / `.noprime()` — raise / clear prime level (ket vs bra).
  - `.dim()`, `.plev()` via the `IndexLike` trait (in `tensor4all_core::prelude`).
  - Two independently created indices are always distinct even with equal dim.
- `IdxTensor` — dynamic-rank tensor supporting `f32`, `f64`, `Complex32`, and `Complex64`; `f64`/`Complex64` may use compact dense/diagonal/structured snapshots while 32-bit tensors retain eager authoritative payloads. Axes are matched by index identity, with no fixed ordering.
  - `IdxTensor::from_dense(indices, data)` — column-major `data`; first index varies fastest.
  - `IdxTensor::zeros::<f64>(indices)`, `::random::<f64, _>(&mut rng, indices)`.
  - `.to_vec::<f32>()` / `.to_vec::<f64>()` / `.to_vec::<Complex32>()` / `.to_vec::<Complex64>()`, `.sum()`, `.dims()`.
  - `.norm()` uses scaled accumulation directly. Prefer it to
    `.norm_squared()?.sqrt()` when the norm's square might underflow or overflow.
- `contract(&[&a, &b, ...])` — sum over all shared indices; inputs must be connected (else error). `outer_product(&a, &b)` for disconnected products.
- `factorize(&t, &[left_indices], &opts) -> FactorizeResult { left, right, rank, singular_values }`.
  - `FactorizeOptions::svd().with_svd_policy(SvdTruncationPolicy::new(rtol))` / `.with_max_bond_dim(n)`.
  - `FactorizeOptions::qr().with_qr_rtol(tol)` / `.with_max_bond_dim(n)`.
  - `FactorizeOptions::rsvd(rank)` / `factorize_with_rng(..., rng)` — fixed-rank
    dense RSVD; explicit SVD threshold policies return `UnsupportedTruncationPolicy`.
  - `randomized_range` / `randomized_svd` — caller-RNG Gaussian basis/SVD for
    `f64` and `Complex64`; `f32`/`Complex32` are unsupported. See the [randomized factorization guide](https://tensor4all.org/tensor4all-rs/guides/randomized-factorization.html).

## tensor4all-simplett — lightweight TT/MPS

Plain generic tensor train (`f32`, `f64`, `Complex32`, or `Complex64` where the selected operations support the dtype); no named indices needed. Being retired in favour of `TreeTN`: use it where an API still produces or requires it (TCI, quantics TCI/transforms), not for new code.

- `SimpleTensorTrain::<f64>` / `::<Complex64>` — chain of 3-leg cores.
  - `SimpleTensorTrain::constant(&[dims], val)`, `::zeros(&[dims])`.
  - `SimpleTensorTrain::new(tensors: Vec<Tensor3>)`.
  - `trait AbstractTensorTrain`: `.evaluate(&[idx]) -> Result`, `.sum()`, `.norm()`, `.rank()`, `.len()`, `.site_dims()`, `.link_dims()`, `.site_tensor(i)`, `.add(&b)`, `.compressed(&CompressionOptions)`.
- `CompressionOptions { tolerance, max_bond_dim, .. }` — `tolerance` is the relative truncation threshold. Default ~1e-12 near-lossless; 1e-8..1e-6 for science.
- `SiteTensorTrain` (center-canonical), `VidalTensorTrain` (Vidal form with singular values).
- `Tensor3Ops` (`.left_dim()/.site_dim()/.right_dim()/.set3()`), `types::tensor3_zeros(l, s, r)`.
- Bridge: `tensor_train_to_treetn(&mps) -> (TreeTN, site_indices)` (re-exported
  from `tensor4all-treetn`; requires its explicit `simplett-bridge` feature).

## tensor4all-itensorlike — ITensors.jl-style TT

Named `DynIndex` objects; orthogonality-center tracking; multiple canonical forms. Use when you need named indices or ITensors.jl compatibility.

- `SimpleTensorTrain::new(vec![t0, t1, ...])` from `IdxTensor` cores.
- `.orthogonalize(site)`, `.orthogonalize_with(site, CanonicalForm::...)` (LU / CI forms).
- `.truncate(&TruncateOptions::svd().with_svd_policy(SvdTruncationPolicy::new(rtol)).with_max_bond_dim(n))`.
- `.inner(&other)` — `<self|other>`, conjugates left operand. `.norm()`, `.is_ortho()`, `.ortho_center()`, `.max_bond_dim()`.
- `TruncateOptions`, `CanonicalForm`. `ContractOptions` / `LinsolveOptions` with `with_nsweeps(n)` (= `with_nhalfsweeps(2*n)`).
- Build indices with `DynIndex::new_dyn(dim)` (site) and `DynIndex::new_bond(dim)?` (bond). `from_dense` data is column-major.

## tensor4all-tensorci — low-level TCI

Direct cross interpolation on integer indices. TCI2 is the primary algorithm; TCI1 is legacy.

- `crossinterpolate2::<T, F, B>(f, batched_f: Option<B>, local_dims, initial_pivots, TCI2Options) -> Result<TCI2OptimizationResult<T>>`. The result is a **struct** — access `result.tci` (`TensorCI2<T>`), `result.ranks`, `result.errors`, `result.termination`. (Not a tuple.)
  - `f: &MultiIndex -> T` — **0-indexed** multi-index (`MultiIndex = Vec<usize>`).
  - `batched_f: Option<B>`, `B: Fn(&[MultiIndex]) -> Vec<T>` — same function, batched; pass `None` when batching is unavailable.
  - `initial_pivots` — pick where `|f|` is large.
- `TCI2Options { tolerance, max_bond_dim, max_iter, seed, normalize_error, .. }`.
  - `tolerance` default 1e-8; 1e-6 explore, 1e-12 high accuracy.
  - `max_bond_dim` cap to prevent runaway on expensive functions.
  - `seed: Some(42)` for reproducibility.
- `crossinterpolate2_matrix::<T, F>(source, MatrixShape, local_dims, initial_pivots, TCI2Options)` — chain TCI2 for a genuinely matrix-valued function with shared structure (`F(x) = sum_k a_k(x) U_k V_k^T`); `source` returns whole column-major matrices per point. `crossinterpolate2_matrix_with_rng` takes a caller-owned RNG; the result is `MatrixTCI2Result` (with `MatrixSamplingStats`). All of these, plus `MatrixShape`, are in `tensor4all_tensorci::prelude`. The cache limit is the 256 MiB default and not tunable yet. For unrelated entries prefer separate `crossinterpolate2` fits.
- `opt_first_pivot::<T, F>(&f, &local_dims, &start, n_iters) -> MultiIndex` — local search for a large-`|f|` pivot.
- `TensorCI2::to_tensor_train() -> Result<SimpleTensorTrain>`. Convergence: check `result.termination == TCI2Termination::Converged` (bond-error, global-pivot history, and rank stability all met). `MaxBondDimension` / `MaxIterations` are stops, **not** convergence — treat them as "not done".

## tensor4all-core — caching + multi-index plumbing (TCI substrate, ex-tensor4all-tcicore)

Shared interpolation plumbing includes `CachedFunction`, `MultiIndex`, packed assignment keys, and floating-zone searches. Prefer the higher-level interpolation crates for complete algorithms. `MultiIndex` is re-exported from `tensor4all-core` (and from `tensor4all-simplett` / `tensor4all-treetci`).

- `CachedFunction::new(f, &local_dims)` — memoize expensive evaluations across sweeps. `.eval(&idx)`, `.cache_size()`, `.num_cache_hits()`. Worth it only when `f` is expensive; cheap functions lose to overhead.
- `MultiIndex` = `Vec<usize>`, the coordinate type threaded through `tensorci` and `treetci` callbacks.
- `index_key::IndexKey::owned_heap_bytes()` reports the key's owned heap payload, including spare dynamic-limb capacity; excludes its inline struct and allocator metadata. Use this when estimating a cache containing packed assignment keys.
- `floating_zone_walk` returns a typed `FloatingZoneError` that distinguishes invalid dimensions, starts, and stopping tolerances from callback failures (`FloatingZoneError::Evaluation`). `floating_zone_walk_with_initial_error` reuses a previously evaluated starting residual, then follows the same scan order, stopping rule, and validation. This avoids evaluating a batched guard start a second time.

`tensor4all-tensorbackend` is low-level infrastructure (`Matrix`, `CpuExecutionContext`, storage + linalg wrappers); prefer the higher-level crates and depend on it directly only for those building blocks.

## tensor4all-treeaci — native tree elementwise approximation

- `tree_elementwise`, `tree_elementwise_batched`, and `hadamard_many` return a
  `TreeAciResult` with the tree, sweep histories, diagnostics and stopping reason.
  Inspect `termination`; `RankLimited` and `MaxSweeps` do not establish convergence.
- An enabled global guard revalidates previously returned significant points
  against the current output. `max_nglobal_pivots` bounds both returned and
  retained points; unresolved points keep their slots before new discoveries.
  `global_pivots_found` includes still-failing retained points and does not count
  actual injections. Revalidation contributes to `diagnostics.evaluated_points`.
- On a tree with a vertex of local dimension 1, a guard search whose
  revalidation and walks found nothing also enumerates every configuration of
  each small edge side (at most 32 configurations) around its own random starts
  (#1466); those points count in `diagnostics.evaluated_points` too. The guard
  stays a randomized search: `Converged` is not a dense-error certificate.
- Local errors use the configured peak-relative or absolute policy. They are
  sampled estimates, not independent full-network Frobenius error bounds.
- Candidate expansion also covers branching nodes of degree at least 3 when
  at least two committed pivots share their local coordinate (#1435), under
  the existing incoming-rank slack. It keeps every local value in the grid;
  pivot agreement is a heuristic and does not certify a delta site.

## tensor4all-quanticstci — high-level quantics TCI

Quantics encoding (binary bits across sites) often yields far lower bond dims. Port of QuanticsTCI.jl.

- Entry points (return `(QuanticsTensorCI2, ranks, errors)`):
  - `quanticscrossinterpolate_discrete::<T, F>(&sizes, f, None, opts)` — integer grid; `f` receives **0-indexed** grid indices as `&[usize]` (`0..grid_size`). `sizes` must be equal powers of 2.
  - `quanticscrossinterpolate(&grid, f, None, opts)` — continuous domain via `DiscretizedGrid`.
  - `quanticscrossinterpolate_from_arrays` — explicit coordinate arrays.
  - `quanticscrossinterpolate_batched` — vector/tensor-valued `f`.
- `DiscretizedGrid::builder(&[r_bits]).with_lower_bound(&[x0]).with_upper_bound(&[x1]).include_endpoint(bool).build()`.
- `QtciOptions::default().with_tolerance(t).with_max_bond_dim(m).with_nrandominitpivot(k).with_unfoldingscheme(UnfoldingScheme::Interleaved)`.
  - `n_random_init_pivot` default 5; raise to 10–20 for multi-feature / high-dim.
- `QuanticsTensorCI2`: `.evaluate(&[idx])`, `.sum()`, `.integral()` (left Riemann sum; O(h)), `.tci()`.
- Interleaved multivariate encoding: site `n` encodes one bit per variable, local dim `2^num_vars`.

## tensor4all-quanticstransform — quantics operators

Every constructor returns a `LinearOperator` (from `tensor4all-treetn`). All use **big-endian** bits; `r` = bits per variable (`2^r` grid points).

- Fourier constructors and `FTCore` build TreeTN operators directly. For a
  Fourier-only build, disable the transform crate's defaults. TreeTN defaults
  leave `simplett-bridge` off. Add `partitioned`
  for patched Fourier. The default `simplett-transforms` feature provides the
  other transforms and SimpleTT conversions.
- `flip_operator(r, BoundaryCondition)`, `shift_operator(r, offset, BoundaryCondition)`, `phase_rotation_operator(r, theta)`, `cumsum_operator(r)`, `quantics_fourier_operator(r, FourierOptions)`, `affine_operator(r, &AffineParams, &bc)`.
- `_multivar` variants use interleaved encoding (site local dim `2^num_vars`).
- `BoundaryCondition::{Periodic, Open}`. `FourierOptions::{forward, inverse, default}` (`normalize` default true = isometry). QFT output is **bit-reversed**.
- `AffineParams::new(a: Vec<Rational64>, b: Vec<Rational64>, n_out, n_in)`.
- `LinearOperator`: `::new` / `::new_multi` (checked, return `Result`), `.mpo()`, `.map_mpo(|mpo| ...)`, `.place_on(state.site_index_network(), &nodes, &input_pairs, OutputPlacement::...)`, `.rename_nodes(&[(from, to)])`, `.set_input_space_from_state(&state)`, `.set_output_space_from_state(&state)`, `.get_input_mapping(&i)`, `.get_output_mapping(&i)`.
- Apply via `tensor4all_treetn::apply_linear_operator(&op, &state, ApplyOptions)`. Partial apply (subset of sites) builds a Steiner tree automatically — no manual identity tensors.
- `op.to_state_network(state.site_index_network()) -> StateOperatorNetwork`: the operator as a plain `TreeTN` on the state's whole tree (identity gaps, bonds routed along state paths, one scalar type), e.g. as a `contract_adaptive` operand. `.network()`, `.outputs()` = `(declared, leg)` pairs (legs are fresh where the declared output is a state index), `.into_parts()`.
- Error conditions: `r == 0`; `r == 1` for cumsum/triangle/fourier; `r >= 64` for shift (overflow); NaN/Inf `theta`.

## tensor4all-treetn — tree tensor networks

Generic `TreeTN` over arbitrary tree topology (TT/MPS is the path-graph special case).

- `TreeTN::<IdxTensor, V>::from_tensors(tensors, labels) -> Result` — topology inferred from shared bond indices; site indices appear once, bond indices appear twice. `V: Eq + Hash` labels vertices.
- `.node_count()`, `.edge_count()`, `ttn[v]` access, `.norm()`, `.to_dense()` (test/small only), `.add(&b)` (same topology + matching site indices; bonds grow as direct sum), `TreeTN::exact_sum(&[&a, &b, &c], SumEngine)` (exact sum of many networks; default `Binary` add chain, opt-in `Nary` / `NaryWithin { limit_bytes }` one-pass direct sum, result reports `used_nary`), `TreeTN::estimate_exact_sum_bytes(&terms)` (the size of that sum, before building it), `TreeTN::add_many(&[&a, &b, &c])` (the N-ary pass itself), `.replaceind(&old, &new)`.
- `.canonicalize([root], CanonicalizationOptions)`, `.truncate([root], TruncationOptions::default().with_max_bond_dim(n).with_rtol(t))`.
- `.truncate_with_report([root], options)` (and `truncate_with_report_on_session`) returns the same network and a `TruncationReport`: per sweep step the discarded Frobenius norm and the share that only the bond cap discarded, `error_bound()` (the sum, a bound on the Frobenius error) and `relative_error_bound()`. `by_max_bond_dim == 0` means that the cap cut nothing, also when a bond equals the cap. No extra factorization.
- `TreeTN::density_matrix_sum(&refs, &center, cutoff, max_bond_dim)` builds a compressed sum without summed input bonds. Returns `DensityMatrixSumResult { network, discarded_weight }`: the weight bounds squared Frobenius error in exact arithmetic, including cap losses. Without a binding cap the relative bound is `sqrt((R - 1) * cutoff)`. Pair-overlap environments cost quadratic memory/work in the term count; density matrices square the singular spectrum, so roundoff and cancellation limit accuracy. Use `network` directly or as a `fit_sum_with_report` seed.
- `TreeTN::fit_sum_with_pairwise_seed(&terms, PairwiseSumOrder::{Sequential, Balanced}, PerAddCutoff { center, cutoff, max_bond_dim }, FitOptions)` (and `fit_sum_with_pairwise_seed_on_session`) builds a truncated pairwise seed and fits all original terms. Fit truncation/caps are independent; provide a larger fit cap or SVD policy to grow the seed. Returns `FitSumResult { network, truncations, residual_check }`, with each fit region's absolute discarded norm, not an exact-sum error certificate, and the optional random-probe check (`FitOptions::with_residual_check(ResidualCheck::random_probe(rank, samples, seed, tol))`): its estimate, tolerance and verdict, reported without failing. `fit_sum_with_report(&terms, &seed, &center, options)` (and `fit_sum_with_report_on_session`) accepts any caller-built seed; `fit_sum` keeps its network-only result. Zero sweeps preserve the seed.
- `apply_linear_operator(&op, &state, ApplyOptions)`:
  - `ApplyOptions::naive()` — local exact, no truncation; bond dims grow as products. Small/debug only.
  - `ApplyOptions::zipup().with_max_bond_dim(n).with_svd_policy(policy)` — default; single sweep, controllable.
  - `ApplyOptions::fit().with_max_bond_dim(n).with_nfullsweeps(k)` — iterative; best compression.
- Sweep convention: `ApplyOptions::fit().with_nfullsweeps(k)` uses `nfullsweeps` (full = forward+back); `nfullsweeps = nhalfsweeps / 2`. The DMRG/TDVP option structs instead name the same full-sweep count `nsweeps` (no `full` prefix) — there is no `with_nfullsweeps` on `DmrgOptions`/`TdvpOptions`.
- `tensor_train_to_treetn(&mps) -> (TreeTN, Vec<site_index>)` bridge from simplett;
  requires the explicit `simplett-bridge` feature (off by default). The reverse
  conversion and the bridge's chain insertion/removal helpers require it too.
  Native chains use `TreeTN::from_chain_cores` without SimpleTT.
- Optimization sweeps (ground state + time evolution). All take a `LinearOperator` (or a bare MPO `TreeTN` via the `*_with_treetn_operator` wrappers), an initial `TreeTN` state, and a `center: &V` root node; the state is canonicalized at `center` first. v1: one input and one output site mapping per node. Build the mapping with `LinearOperator::from_mpo_and_state(mpo, &state)` when site indices are unambiguous, else hand-build `IndexMapping { true_index, internal_index }` input/output maps.
  - `dmrg(operator, init, center, DmrgOptions) -> Result<DmrgResult>` — two-site ground-state DMRG (Lanczos local solve; Rayleigh-quotient energy, no dense materialization). `DmrgOptions::default()` = `nsite 2, nsweeps 5, max_bond_dim None, svd_policy None, energy_tol None`. Builders: `with_nsweeps`, `with_max_bond_dim`, `with_svd_policy`, `with_energy_tol`, `with_lanczos_options`. `DmrgResult { state, energy, sweeps_completed, local_updates, converged, max_residual_norm }`. `nsite` must be 2.
  - `tdvp(operator, init, center, TdvpOptions) -> Result<TdvpResult>` — time-dependent variational principle via Krylov `exp(exponent_step·H)`. `exponent_step` is the Hamiltonian coefficient: real time `dt` → `Complex64::new(0.0, -dt)`; imaginary time `tau` → `-tau` (real negative). `TdvpOptions::default()` = `nsite 2, nsweeps 1, order 2, exponent_step -0.1i, max_bond_dim None, svd_policy None`. `order` ∈ {1,2,4} (Suzuki–Trotter/applyexp, ITensorNetworks.jl parity). `nsite 1` = fixed-rank one-site (rejects truncation options); `nsite 2` allows bond changes. For ITensors `cutoff` parity use `SvdTruncationPolicy::new(cutoff).with_squared_values().with_discarded_tail_sum()`. `TdvpResult { state, sweeps_completed, local_updates, max_error_estimate, max_krylov_iterations }`.
  - `gse_tdvp(operator, init, center, GseTdvpOptions) -> Result<GseTdvpResult>` — Global Subspace Expansion: build Krylov references `H·ψ, H²·ψ, …` and expand bond bases between TDVP sweeps to grow rank where needed. `GseTdvpOptions { gse: GseOptions, tdvp: TdvpOptions }`; `GseOptions::default()` = `krylov_dim 0, density_weight_cutoff 1e-12, hermitian_tol 1e-12, dense_budget DenseElementBudget::default(), normalize_references true, expand_before_first_sweep true`. Also `global_subspace_expand(operator, init, center, GseOptions)` and `global_subspace_expand_with_references(init, references, center, GseOptions)` for standalone expansion. v1: `IdxTensor` states, one state site index per node.

## tensor4all-aci — elementwise TT operations

Ports AlternatingCrossInterpolation.jl. Approximates an elementwise op on input TTs.

- `elementwise(|xs: &[f64]| ..., &[a, b, ...], &AciOptions::default()) -> AciResult`.
- `elementwise_batched(|batch: ElementwiseBatch, out: &mut [f64]| ..., &[a, b], &AciOptions)` — amortized batched callback; `batch.get(input, point)`.
- `AciOptions` controls tolerance, sweep limits, maximum bond dimension, scaling, initial guess, and random seed; `AciResult { tensor_train, ... }`.

## tensor4all-treetci — tree TCI

Ports TreeTCI.jl. Cross interpolation on tree-structured graphs → TreeTN.

- `crossinterpolate2()` (tree entry), `TreeTCI2`, `TreeTciGraph`.
- Tree entry points return `TreeTciRunResult`: access `result.treetn`,
  `result.ranks`, `result.errors`, `result.nglobal_pivots`, and `result.termination`. Optimizers return
  `TreeTciOptimizationResult` with the same diagnostics. `TreeTciTermination`
  distinguishes `Converged`, `MaxBondDimension`, `MaxIterations`,
  `DegenerateCandidateSet` (a bond error could not be measured), and
  `LocalThresholdFloor` (`StopRule::Sampled` only, trees with at least two
  edges: the local truncation threshold was tightened to `1 / E` and `ncheck_history`
  sweeps there left the sampled error at or above `tolerance`); convergence
  describes sampled errors, not a full-network residual bound.
- `TreeTciOptions::ncheck_history` defaults to 3 and must be positive; all stopping checks use it. `rank_slack` defaults to 0, preserving `last == min(window)`. Opt-in `0.03` allows rank noise via `last <= min(window) + rank_slack * max(window)`; validate accuracy independently.
- `tensor4all_treetci::materialize::to_treetn(tci_state, batch_eval, Some(root))` — materialize as TreeTN with a batched evaluator.
- Structured targets: implement `TreeTciBatchEvaluator<T>` (`evaluate_points` required; `evaluate_candidates(CandidateRequest)` receives edge and multi-factor site-tensor candidate matrices, `All` without a memo, the misses as `Pairs` with one) and call `crossinterpolate2_with_evaluator` or `TreeTciEvaluationMemo::{optimize_with_evaluator, to_treetn_with_evaluator}`. The default `evaluate_candidates` reproduces the closure entries bit for bit; `TreeTNCachedEvaluator::evaluate_candidates_typed` answers a request from a TreeTN.
- `optimize_with_proposer` / `optimize_default` return `TreeTciOptimizationResult { ranks, errors, nglobal_pivots, termination, local_threshold_factor, evaluation }`; only `TreeTciTermination::Converged` is convergence (`MaxBondDimension` / `MaxIterations` / `DegenerateCandidateSet` / `LocalThresholdFloor` are stops).
- `TreeTciInterpolator` — implements `tensor4all_treetn::interpolation::TreeInterpolator` (validated `InterpolationProblem` with named nodes, several or zero active sites per node, absolute tolerance, bond cap, seed). Accept a result only on `InterpolationTermination::Converged`.

## tensor4all-interpolativeqtt — interpolative QTT

Builds `TreeTN<IdxTensor, usize>` chains for real (`f64`) or complex (`Complex64`) functions.

- `interpolate_single_scale(exec, f, x_min, x_max, num_bits, polynomial_degree, &InterpolativeQttOptions::default())`, the multiscale constructors, and the adaptive constructors return `(tree, site_indices)`. Node names start at `0` and site indices run from the most-significant to least-significant bit level. At a fused level, axis zero varies fastest.
- Evaluate at one point with `tree.evaluate_point(&site_indices, &bits)` or use `TreeTNCachedEvaluator` for batches.
- `interpolate_patched_nd` takes a caller-owned CPU execution context. Each `InterpolativePatch` carries its `tree`, ordered `site_indices`, fixed dyadic `prefix`, and absolute per-value `error_estimate` from sampling.
- Use `invert_qtt::<T>(&tree, &site_indices, &basis, q)` for one-dimensional inverse reconstruction.

## tensor4all-partitionedtreetn — named TreeTN subdomains + adaptive patching

Use this crate for new partitioned work on named TreeTNs. It stores eagerly
masked `TreeTN<IdxTensor, V>` patches, supports branched topologies and multiple
site indices per node, and drives adaptive patched interpolation through any
engine implementing `tensor4all_treetn::interpolation::TreeInterpolator`
(it implements no engine and does not depend on `tensor4all-treetci`).

- `Projector` — maps full `DynIndex` identities to zero-based coordinates.
- `SubDomainTreeTN<V>` — eagerly masked TreeTN plus its projector.
- `PartitionedTreeTN<V>` — homogeneous, pairwise-disjoint patches.
  `contract_selected(&other, &center, options, &wanted)` forms only the output
  projectors in `wanted` and never contracts the pairs of other outputs; each
  returned patch equals the one `contract` returns under that key.
  `contract_selected_from_initial(&other, &center, options, &wanted, &initial)`
  (also `_on_session`, `_on_lanes`) needs `ContractionMethod::Fit` and starts
  the Fit of each wanted output formed by one pair from `initial`'s patch under
  that key (an earlier result) instead of the zip-up start.
  `ContractionOptions::with_residual_check(ResidualCheck::random_probe(..))`
  checks each pair's Fit without forming the product; a failed check returns
  `PartitionedTreeTNError::FitResidualCheckFailed` naming the output patch
  (exact pairs and multi-pair sums are not checked).
  `contract`/`contract_selected` take `impl Into<PartitionedContractionOptions>`
  (a plain treetn `ContractionOptions` uses the partitioned defaults);
  `PartitionedContractionOptions::sum_engine` chooses how contributions to one
  output projector are summed (`Binary` default, opt-in `Nary` /
  `NaryWithin { limit_bytes }`). `group_sum_limit_bytes` (default
  `DEFAULT_GROUP_SUM_LIMIT_BYTES`, 4 GiB) caps the estimated size of each built
  sum; every group is checked before any sum is built, and one above the cap
  returns `GroupSumLimit`. `to_treetn_with(engine) -> ExactSum` reports
  `used_nary` and `estimated_nary_bytes`; `to_treetn()` is `Binary`.
  `PartitionedTreeTN::sum(&[&a, &b, &c], &center, &PartitionedSumOptions)`
  (also `sum_on_lanes`) adds any number of partitions: `group_sum: GroupSum`
  chooses how the patches of one key are summed, `truncation` truncates every
  key held by two or more terms, and a key of one term is copied unchanged.
  `evaluate_batched(&indices, values)` evaluates points with the
  `TreeTN::evaluate` layout; each point goes to the patch that covers it, and
  uncovered points are zero.
- `PatchingOptions { cutoff, allocation, max_bond_dim, patch_order,
  split_strategy, sum_engine, group_sum_limit_bytes }` — `sum_engine` (default
  `Binary`) builds the equal-key and contribution sums of `add_with_patching` /
  `contract_adaptive`; `group_sum_limit_bytes` (default
  `DEFAULT_GROUP_SUM_LIMIT_BYTES`, 4 GiB) refuses such a sum
  before it is formed with `GroupSumLimit` (a global operator such as a Fourier
  transform puts every pair in one group: use `schedule_merge_refine`);
  `cutoff` is a non-negative discarded-weight budget shared
  across patches (ITensorMPS `cutoff` convention), not an SVD truncation-policy
  knob, and best effort (no global error bound). `allocation:
  BudgetAllocation` selects how it is spread: `Volume` (default) gives each
  patch the absolute threshold `cutoff · ‖F‖² · volume_p/total_volume`, applied
  whole per local SVD, and drops a patch whose squared norm is at most its
  threshold; `Norm` applies the relative squared tail-sum cutoff `cutoff` at
  every local SVD (the ITensor-style relative `TreeTN::truncate` rule), never
  drops a nonzero patch, and inherits no absolute budget to projected children.
  `BudgetAllocation` is `#[non_exhaustive]`.
- `PatchSplitStrategy::{Sequential, ExactParameterGain}` — exact gain uses
  checked logical local tensor element counts after child truncation.
- `add_with_patching(patches, &center, &options)` — split over-cap patches.
- `adaptive_interpolation::merge_sibling_patches(partition, patch_errors,
  &patch_order, tau, &center, &SiblingPatchMergeOptions)` — merge complete
  sibling groups using caller-supplied per-region RMS errors. The returned
  `SiblingPatchMergeResult::patch_errors` contains accounted errors for a
  complete canonical cut, including absent zero regions; pass it with the
  returned `partition` into a later merge, even under a tighter `tau`.
  Network regions preserve their inputs' certification; absent zero regions
  are certified only when every input bound of the call was certified.
- `adaptive_interpolation::patched_interpolate(&engine, topology, node_sites,
  initial_pivots, &mut ctx, evaluate, &PatchedInterpolationOptions)` —
  sequential tree pQTCI. `ctx` is the run's `EvalContext` over a session the
  caller entered (`tensor4all_treetn::interpolation::EvalContext::new`); every
  numerical stage runs on that session, and the result is published as compact
  host storage. Two fan-out entries run the same driver:
  `patched_interpolate_on_lanes(&mut lanes, ...)` takes a
  `hataori_tenferro::TenferroLanes` and an `Fn + Sync` evaluator (each patch runs
  on its lane's engine; each lane runs one patch at a time and may claim
  several patches per wave, while a small wave leaves lanes idle), and `patched_interpolate_mpi(&world, &mut
  lanes, root, ...)` (features `hataori-mpi` / `hataori-mpi-rsmpi-rt`)
  distributes waves over ranks through `hataori::pmap_lanes`, returning
  `Option<result>` (`Some` on the root only). `evaluate` receives a column-major `[n_sites, n_points]`
  batch of 0-based full-domain points in the derived site order (nodes
  ascending, each node's sites in order) and the same context. An unaccepted patch splits at the next site of the
  (partial) `patch_order`. `PatchedInterpolationOptions::new(max_bond_dim)`
  (at least 2) plus `with_*` builders: `error_norm` (crate-root `ErrorNorm`;
  default `ErrorNorm::L2 { reference: L2Reference::Required }`), `tolerance`
  (`ErrorTolerance { rtol, atol }`, default `1e-8`, `0`), `verification`
  (`VerificationOptions`: `samples` 64, `max_exhaustive_points` 1024,
  `retries` 1, `audit` true, `estimator`
  (`L2Estimator::ResidualTt` by default, or `UniformMonteCarlo`),
  `residual_bond_ratio` 0.25, `residual_bond_floor` 4), `variables` (empty;
  sites of each variable for the residual estimator's corner and edge
  starts), `n_initial_pivots` (5), `recycle_pivots`
  (false), `cache_candidates` (false; children also start from their
  largest cached values, a partial uniform-sampling mitigation), `seed` (0;
  per-patch streams, no `&mut R` API), `max_patches`,
  `min_patch_bits` (`None`; generalized bits = active sites, any dimension;
  a blocked failing patch is retained as `PatchStatus::ToleranceNotMet`),
  `capped_patches` (`CappedPatches::Split`; `AcceptUpTo { bits }` accepts
  small `BondCapReached` patches on their error check, `bits >= min`).
  Under L2 pass `ErrorNorm::l2(L2Reference::Given(l2_norm_of_f))` (an L2 norm,
  not `max |f|`), or `rtol = 0` with `atol`; `L2Reference::MonteCarlo` is an
  opt-in estimate. The driver measures every accepted and zero patch
  (exhaustive up to `max_exhaustive_points`, else estimated with
  `verification.estimator` and audited) and
  reports `report.norm` (`NormReport::L2 { tau, error: L2ErrorReport { global:
  GlobalL2Error::{Certified, Audited, AcceptanceOnly, ToleranceNotMet}, ..
  }, .. }`): `Certified` bounds the error and states that every patch met
  its allowance, only up to a calibrated (not proven) rounding model;
  `ToleranceNotMet` (a retained patch missed its allowance; check
  `report.tolerance_met()`) still bounds the error with an
  `ExactOrExhaustive` basis but is never certified; a non-exact run is an estimate only with the audit on, otherwise
  acceptance-only (neither a bound nor an estimate). The default
  `ResidualTt` estimator interpolates the residual from the patch corners and
  edges; `UniformMonteCarlo` samples uniformly and can miss a localized
  feature that enters a patch only through a corner or an edge, with an audit
  standard error that does not reveal it, so an `Audited` error can be orders
  of magnitude too small. Only `Certified` (exact or exhaustive) is a
  guarantee. `ErrorNorm::sampled_max()` /
  `sampled_max_with_reference(max_abs)` keep the M2 engine criterion (no
  certified bound, no measured error, no L2 claim). `MaxAbs`/`WeightedL2` are placeholders
  (`UnsupportedNorm`). Zero patches are in `report.zero_patches` (absent from
  the partition); supply pivots in the support of sparse functions. Patches
  with at most one free site are exact; every point is evaluated at most once.
- `truncate_adaptive(&partition, &center, cutoff, allocation, max_bond_dim)` —
  apply the selected allocation; `Volume` assigns volume-proportional absolute
  local cutoffs and drops patches at/below theirs, `Norm` truncates every patch
  relative to itself. `truncate_adaptive_with_reference(&partition, &center, cutoff, reference_norm_squared, total_volume, max_bond_dim)`
  and `truncate_adaptive_with_reference_on_lanes(&mut lanes, &partition, &center, cutoff, reference_norm_squared, total_volume, max_bond_dim, item_sites)`
  apply the `Volume` rule against caller-supplied `(reference_norm_squared, total_volume)` so disjoint pieces truncate identically to a single whole-partition call.
- `truncate_adaptive_with_report_on_session(&mut session, &partition, &center, cutoff, allocation, max_bond_dim, budget_sites)`
  (and `truncate_adaptive_with_report_on_lanes(&mut lanes, ..., item_sites, budget_sites)`)
  returns the same partition and a `PartitionTruncationReport`: one `PatchTruncation` per input patch
  (dropped ones have `truncation: None`), with `error_bound()` / `relative_error_bound()` per patch and
  for the partition, and the share of the bond cap in `by_max_bond_dim`. Refuses implicit-identity patches.
- `contract_adaptive(&left, &right, &center, &contract_options, &patching_options)` —
  contract and retruncate against the corrected output norm. Pairs are grouped
  by predicted output projector first; unequal overlapping outputs are refined
  onto a disjoint grid (limited by `AUTOMATIC_REFINEMENT_LIMIT`), and a
  `Sequential` group with a cap stops at its first saturated contribution.
  `contract_adaptive_selected(..., &wanted)` forms only the wanted output
  projectors (split outputs refine a wanted key); its `Volume` budget uses the
  totals of the selected outputs, so a block can be truncated differently than
  in the full call.
- `reconstruction::ReconstructionTarget::from_partition(&partition, exec)` —
  immutable disjoint-patch target with an L2 norm pinned on the host engine
  `exec`. `from_tensor_products(pairs)`
  accepts independent factor pairs on the same named topology, keeps them
  factorized until reconstruction, and validates disjoint product supports.
- `reconstruction::reconstruct(&target, &center, tolerance, &options)` — fixed
  global `max(atol, rtol * reference_scale)` allowance, measured local residuals,
  soft `target_bond_dim`, and gain-driven merging/splitting. This `rtol` is
  separate from `PatchingOptions::cutoff`. The output exposes superpositions
  via `regions()`; `into_partition()` rejects regions with multiple terms.
  The numerical error bound excludes floating-point roundoff.
  Options reuse `patch_order` and `PatchSplitStrategy`: `Sequential` tries only
  the next unprojected nontrivial index and stops on no gain or insufficient
  region capacity; default `ExactParameterGain` searches all permitted indices.
  For contiguous QTT intervals, use MSB-first order with `Sequential`, independent
  of TT site placement. No separate `PatchingOrder` enum is needed.
- `reconstruction::ReconstructionTarget::from_subset_operator(&preimage, &center,
  &operator, &selection, &SubsetOperatorOptions)` — applies an existing
  `LinearOperator` (for example a Fourier operator built with
  `tensor4all-quanticstransform`) to an ordered subset of full site indices.
  Spectators keep identity, dimension, and node assignment; selected indices that
  share one tree node are fused into one multi-site operator node, which requires
  those operator MPO nodes to form one connected group. The output norm is never
  measured and the images are never summed: `SubsetOperatorOptions::unitary`
  selects the amplification factor (`false`, the default, uses the
  selected-space operator's Frobenius norm as an upper bound; `true` is a caller
  guarantee of factor one), which multiplies the preimage reference scale and
  propagates across successive applications.
- `reconstruction::schedule_merge_refine(&preimage, &center, &operator, &selection,
  &SubsetOperatorOptions, tolerance, &MergeRefineOptions, exec)` — level-coupled
  input-merge/output-refine QFT schedule, run entirely on the host engine `exec`. The preimage must be the `2^d` dyadic
  input leaves of the `d` selected binary indices. Spectator constraints may
  differ: disjoint groups are kept directly and overlapping constraints use a
  common grid bounded by work and term limits before tensor operations. Each
  leaf fixes a contiguous prefix; complete selected coverage is checked per
  represented spectator cell, or missing leaves are exact zeros under
  `CoverageContract::ZeroForMissingLeaves`. Each original patch is transformed
  once and its application error is charged once before spectator restriction.
  Level `t` merges the input bit `k_(d-t+1)` and fixes the output
  bit `r_t`, restricting to the child region before adding, so no sum over the
  whole output domain is assembled and each object is reused by its descendants.
  `MergeRefineOptions::output_depth` stops early; `None` refines every selected
  bit. `merge_policy: MergePolicy::Exact` keeps the trajectory uniform and
  exact; `MergePolicy::RankGoal(NonZeroUsize)` makes it adaptive — a region is merged without
  splitting first and stops as soon as that candidate fits the goal, and a candidate
  above the goal is refined only when the children store no more parameters in total
  than the candidate they replace. A region that stops refining keeps its output
  key and still merges its input siblings on the remaining levels, and a merged
  pair is combined when it fits the goal or lowers the bond dimension (otherwise
  both operands stay as separate terms). A truncation is
  accepted only when it strictly lowers the bond dimension and its measured
  residual fits its level's share of the allowance, so the measured `error_bound`
  never exceeds the allowance. A contribution is dropped only when its measured norm
  fits its share, reported through `dropped_terms`/`dropped_error`, and exceeding
  `max_terms` returns a resource-limit error. `coordinate_groups` supplies several
  coordinate axes explicitly (each group states its input and output significance
  order; one level advances every non-exhausted axis by one bit, so two axes combine
  four input children and produce four output children), and the transform is never
  padded. `error_bound` records every measured
  component once, at the level and region where it was measured, so it does not grow
  with the number of refined regions. `MergePolicy::Tolerance` compresses without
  a rank goal, serially comparing unsplit, single-axis and joint candidates by
  storage. `report().levels` exposes absolute allocations and retained errors;
  unused allowance carries between potentially merging levels. The original
  application charge is `application_error_bound`.
  `MergeRefineOptions::application` opts into a truncating operator
  application: `OperatorApplication::Measured` applies both exactly and with the
  caller's options, measures each leaf's deviation, and charges the sum before any
  compression, rejecting an application error above the allowance;
  `OperatorApplication::certified(share)` (chain states only) never forms the exact
  image and charges proved bounds within `share` of the allowance;
  `OperatorApplication::isometric(fit_options, share)` (opt-in, requires
  `SubsetOperatorOptions::unitary`, which asserts the operator is an isometry)
  fits each leaf and charges the error measured from the overlap `<y|A|x>`,
  unresolved below about `sqrt(eps)` of a leaf's norm; it excludes the
  operator's own isometry defect unless
  `OperatorApplication::isometric_with_defect(fit_options, share, defect)`
  supplies a bound `defect >= ||A^H A - I||_2`, charged per leaf and as
  `sqrt(1 + defect)` amplification per product factor. All other entry points apply exactly. The `MergeRefineReport` reports `level_count`,
  `applied_operator_count`, `additions`, `projections`, `compression_attempts`,
  `compressions`, `work_items_per_level`, `peak_work_items`, `refined_regions`,
  `stopped_regions`, `pruned_regions` (the coverage count under an `output_regions`
  selection, separate from `error_bound`), region/term counts, `max_bond_dim`,
  `max_transient_bond_dim`, stored parameters, the pinned reference scale, the
  allowance, and the measured bound.

All truncating and contracting operations require an explicit existing node name
as `center`. Reconstruction remasks compressed candidates to preserve exact
support zeros. No production path materializes a full network densely.

## (removed) tensor4all-partitionedtt

The legacy positional-TT crate was removed in #915 D3 (settling #825). Use
`tensor4all-partitionedtreetn` above; the
[Partitioned TreeTN guide](../../../docs/book/src/guides/partitioned-treetn.md)
has the entry-point mapping (`PartitionedTT` -> `PartitionedTreeTN`,
`adaptiveinterpolate` -> `adaptive_interpolation::patched_interpolate`,
`rtol` -> `cutoff = rtol²`).

## tensor4all-hdf5 — ITensors.jl-compatible I/O

- `save_itensor()` / `load_itensor()` — `IdxTensor` as ITensors.jl `ITensor`.
- `save_mps()` / `load_mps()` — `tensor4all_itensorlike::TensorTrain` as ITensorMPS.jl `MPS`.
- `save_treetn()` / `load_treetn()` — one `TreeTN`, tensor4all-rs schema.
- `append_packed_treetns()` / `load_packed_treetns()` — many `TreeTN`s in one
  group; load all or a named subset. Use it for tens of trees or more.
- Features: `link` (default, compile-time HDF5), `runtime-loading` (dlopen for FFI).

## tensor4all-capi — C FFI

Status enum `t4a_status_code` with `T4A_` prefix (`T4A_SUCCESS`, `T4A_NULL_POINTER`, `T4A_INTERNAL_ERROR`). Header `crates/tensor4all-capi/include/tensor4all_capi.h` regenerated with `cbindgen`. See `docs/CAPI_DESIGN.md`. Wrapped by Tensor4all.jl. Not for direct Rust use.

## tensor4all-treersi — experimental tree RSI products

- `hadamard_many_in::<T, V>` computes a simultaneous Hadamard product in the inputs’ CPU execution context. `hadamard_many_with_rng_in` accepts a caller-owned RNG.
- `TreeRsiOptions` requires a positive `max_bond_dim` or `sketch_dim`. `rel_tol` controls local pivots, not global accuracy.
- Validate actual products on a small dense oracle or held-out batched points; errors and nonfinite results must fail acceptance. No arbitrary nonlinear or reciprocal API.
- [Guide](../../../docs/book/src/guides/tree-rsi.md), [runnable example](../../../crates/tensor4all-treersi/examples/validated_product.rs).
