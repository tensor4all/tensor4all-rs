# tensor4all-treetci

Tree Tensor Cross Interpolation — a Rust port of
[TreeTCI.jl](https://github.com/tensor4all/TreeTCI.jl) by Ryo Watanabe.

Computes tensor cross interpolation on tree-structured graphs, producing TreeTN output.

## Key Types

- `crossinterpolate2()` — high-level entry point for tree TCI
- `TreeTCI2` — algorithm state
- `TreeTciGraph` — graph structure definition
- `TreeTciInterpolator` — TreeTCI engine for the engine-independent
  `tensor4all_treetn::interpolation::TreeInterpolator` contract
- `TreeTciRunResult` — `treetn`, per-iteration `ranks` and `errors`, `termination`,
  and the final `local_threshold_factor` (always `1.0` under `StopRule::PerBond`)
- `TreeTciOptimizationResult` — diagnostics from optimizing a caller-owned state
- `TreeTciTermination` — `Converged`, `MaxBondDimension`, `MaxIterations`,
  `DegenerateCandidateSet`, or `LocalThresholdFloor` (`StopRule::Sampled` only)
- `TreeTciEvaluationStats` — oracle requests, successful evaluations and memo payload accounting
- `TreeTciEvaluationMemo` — caller-owned target memo shared across continued optimization calls and materialization

The entry points return named results rather than tuples. `Converged` means
the stopping criterion of `TreeTciOptions::stop_rule` passed: by default
(`StopRule::PerBond`) the largest bond pivot error stayed below `tolerance`;
`StopRule::Sampled` also counts residuals measured by the global search, and
tightens the local truncation threshold while that error fails `tolerance`
(#1371). It does not certify the full-network error. See the [stopping contract](../../docs/design/treetci-termination.md)
for the convergence window, global-search behavior, and limit precedence.

Global pivot search uses the retained-coordinate floating-zone walk from
chain TCI, with one cached tree evaluator shared across starts and scans.
When ordinary starts find no pivot, retained pivot pairs at dimension-one
endpoints and subtree-anchored restarts check observed support; each extra
family uses at most `nsearch` walks. Under the default `PerBond` rule a find
becomes a pivot only above `tolerance * tol_margin_global_search`; under
`Sampled`, errors found by search also contribute to the recorded iteration
error, even below the discovery margin. The walk is greedy and can still miss
unseen features, so convergence remains a diagnostic.

## Documentation

- [User Guide: Tree Tensor Networks](https://tensor4all.org/tensor4all-rs/guides/tree-tn.html)
- [API Reference](https://tensor4all.org/tensor4all-rs/rustdoc/tensor4all_treetci/)

## Random streams

`PivotCandidateProposer::candidates_with_rng` and
`optimize_with_proposer_with_rng` consume caller-owned streams directly.
The optimizer shares that stream between candidate generation and global
searches; reuse it across continued calls to preserve the draw sequence.
`DefaultProposer` consumes no draws.

Seeded proposer calls use `ChaCha8Rng`. The high-level optimizer creates one
candidate stream from the proposer's seed per call and a separate global-search
stream from `TreeTciOptions::seed`. No stream is derived by hashing edges,
ranks or history length. Fixed-seed trajectories intentionally change from the
former `DefaultHasher`/`SmallRng` implementation. Custom proposers implement
`candidates_with_rng` and may override `seed` for the high-level entry point.
See the [stream contract](../../docs/design/treetci-random-streams.md).

## Continued optimization

Reuse a `TreeTCI2` and call an optimizer again with a larger `max_bond_dim`
or no cap. Keep the same function, topology and local dimensions. Current
pivots and sampled normalization scale carry over. Proposers retain the current
edge's pivots directly from `ijset`; no historical full pivot maps are copied.
Custom proposers retaining that edge's previous pivots now read `ijset`.
The former `ijset_history` field is removed.

Each call starts its own diagnostics and convergence window and skips global
search after its final iteration. Several calls therefore need not match one
longer run. Seeded calls restart RNGs; reuse a caller-owned RNG to advance its
sequence across calls. See the [continuation contract](../../docs/design/treetci-termination.md#continued-optimization).

## Optional target memoization

Set `TreeTciOptions::evaluation_cache_bytes` to `Some(256 * 1024 * 1024)`
for an expensive target whose value at each multi-index is fixed throughout
the call. The default is `None`: every request reaches the target. Callbacks
may borrow mutable state, including a `TreeTNCachedEvaluator`, and return errors.

The run owns one mixed-radix cache shared across initial pivots, edge updates,
global searches and final materialization. Successful misses are deduplicated
within each batch, evaluated in first-occurrence order and scattered back into
request order. Failed callbacks and incorrect output lengths insert nothing.
The limit counts the memo's hash tables (buckets, entries and control bytes).
At the limit the oldest generation of entries is evicted and new values are kept;
while a table grows the outgoing one is alive too, so the transient peak is at
most 1.5x the limit + 8 bytes. `Some(0)` deduplicates within each batch but retains no
values. `Some(usize::MAX)` explicitly removes the bound. Packed keys support index
spaces up to 1024 bits, but edge candidate matrices are looked up through the
cache's own per-side keys, which exist for the `u64` and `u128` widths only. With
memoization enabled, an index space whose selected key width is above 128 bits
(and at most 1024) fails at setup with `CacheKeyError::SideKeyUnsupported`
instead of falling back to whole-point lookups, and one beyond 1024 bits fails
at cache construction with `CacheKeyError::Overflow`. Such spaces remain usable
with memoization disabled.

Inspect `result.evaluation`: `requested_points` includes all requests;
`evaluated_points` counts successful points passed to the target; `cache_hits`
and `cache_misses` count persistent lookups, so repeated cold-batch points
are misses even when evaluated once. `retained_bytes` is the size of the hash
tables, excluding allocator overhead. `evicted_entries` counts entries evicted
at the limit (evaluated again if requested); `dropped_inserts` counts values not
retained because the limit is below the smallest table. Small or cheap targets can
cost more with memoization; no speedup is assumed merely from fewer calls.

For standalone calls, the cache is dropped when the call returns: continued
calls to `optimize_with_proposer*` start a fresh cache, and a later standalone
`to_treetn` does not share the optimizer's cache. Use `crossinterpolate2` for a
single-call run, or create a `TreeTciEvaluationMemo` and drive continued
`optimize_with_proposer*` calls and `to_treetn` through it to share one memo
across continued runs and final materialization.
