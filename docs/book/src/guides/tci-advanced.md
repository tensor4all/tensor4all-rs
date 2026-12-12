# TCI Advanced Topics

This guide corresponds to the Julia [Quantics TCI (advanced topics)](https://tensor4all.org/T4APlutoExamples/quantics1d_advanced.html) notebook.

## Direct `crossinterpolate2` Usage

This path bypasses the high-level quantics wrapper and works directly with quantics bits. Use `vec![2; R]` as `local_dims`, because each site is binary.

```rust
use tensor4all_simplett::AbstractTensorTrain;
use tensor4all_tensorci::{crossinterpolate2, TCI2Options, TCI2Termination};

let r = 8;
let local_dims = vec![2; r];
let x_max = 1.0_f64;
let step = x_max / (1usize << r) as f64;

let f = move |idx: &Vec<usize>| {
    let q = idx.iter().fold(0usize, |acc, &bit| (acc << 1) | bit);
    let x = q as f64 * step;
    (-3.0 * x).exp()
};

let initial_pivots = vec![vec![0; r]];
let result = crossinterpolate2::<f64, _, fn(&[Vec<usize>]) -> Vec<f64>>(
    f,
    None,
    local_dims.clone(),
    initial_pivots,
    TCI2Options {
        tolerance: 1e-12,
        seed: Some(42),
        ..Default::default()
    },
).unwrap();

assert_eq!(result.termination, TCI2Termination::Converged);

let tt = result.tci.to_tensor_train().unwrap();
for bits in [
    vec![0, 0, 0, 0, 0, 0, 0, 0],
    vec![1, 0, 0, 0, 0, 0, 0, 0],
    vec![1, 1, 0, 0, 0, 0, 0, 0],
] {
    let q = bits.iter().fold(0usize, |acc, &bit| (acc << 1) | bit);
    let exact = (-3.0 * (q as f64 * step)).exp();
    let got = tt.evaluate(&bits).unwrap();
    assert!((got - exact).abs() < 1e-8);
}
```

## Initial Pivot Selection

Choose an initial pivot where `|f|` is large. That usually helps the first local solve. You can use `opt_first_pivot` for automatic local search, or pick candidates manually:

```rust
# let r = 8;
# let x_max = 1.0_f64;
# let step = x_max / (1usize << r) as f64;
# let f = move |idx: &Vec<usize>| {
#     let q = idx.iter().fold(0usize, |acc, &bit| (acc << 1) | bit);
#     let x = q as f64 * step;
#     (-3.0 * x).exp()
# };
let candidates = vec![
    vec![0; r],
    vec![1; r],
    vec![0, 1, 0, 1, 0, 1, 0, 1],
    vec![1, 1, 1, 1, 1, 1, 1, 1],
];

let first_pivot = candidates
    .into_iter()
    .max_by(|a, b| {
        let va = f(a).abs();
        let vb = f(b).abs();
        va.partial_cmp(&vb).unwrap()
    })
    .unwrap();

// f(0,...,0) = exp(0) = 1.0 is the maximum of exp(-3x) on [0,1)
assert_eq!(first_pivot, vec![0; r]);
```

Alternatively, use `opt_first_pivot` to refine any starting guess:

```rust
use tensor4all_tensorci::opt_first_pivot;

let f = |idx: &Vec<usize>| (idx[0] as f64 + idx[1] as f64 + 1.0).powi(2);
let local_dims = vec![4, 4];
let start = vec![0, 0];

let pivot = opt_first_pivot::<f64, _>(&f, &local_dims, &start, 1000);
assert_eq!(pivot, vec![3, 3]); // f(3,3) = 49.0 is the maximum
```

## `CachedFunction`

Wrap expensive evaluations with `CachedFunction` to avoid redundant calls. The cache is shared across all TCI sweeps.

```rust
use tensor4all_core::CachedFunction;
use tensor4all_simplett::AbstractTensorTrain;
use tensor4all_tensorci::{crossinterpolate2, TCI2Options};

let r = 8;
let local_dims = vec![2; r];
let x_max = 1.0_f64;
let step = x_max / (1usize << r) as f64;

let cf = CachedFunction::new(
    |idx: &[usize]| {
        let q = idx.iter().fold(0usize, |acc, &bit| (acc << 1) | bit);
        let x = q as f64 * step;
        (-3.0 * x).exp()
    },
    &local_dims,
).unwrap();

let cached_f = |idx: &Vec<usize>| cf.eval(idx).unwrap();
let tensor4all_tensorci::TCI2OptimizationResult { tci: tci_cached, ranks: _ranks, errors: _errors, .. } = crossinterpolate2::<f64, _, fn(&[Vec<usize>]) -> Vec<f64>>(
    cached_f,
    None,
    local_dims.clone(),
    vec![vec![0; r]],
    TCI2Options {
        tolerance: 1e-12,
        seed: Some(42),
        ..Default::default()
    },
).unwrap();

assert!(cf.cache_size() > 0);
assert!(tci_cached.rank() >= 1);

// The cache avoids recomputing values seen in previous sweeps
assert!(cf.num_cache_hits() > 0);
```

### `MultiIndexCache`: memoization when the target cannot be `CachedFunction`

`CachedFunction` owns its callback, so it requires `Fn(&[I]) -> V + Send +
Sync + 'static` and cannot return `Result`. Use `MultiIndexCache` instead when
your target is fallible, borrows a value that is not `Send` (for example an
interpreter handle), or must never have a failed evaluation cached. It encodes
the same mixed-radix keys, but the caller looks points up, evaluates the
misses, and inserts the successful results.

```rust
use tensor4all_core::MultiIndexCache;

let mut cache: MultiIndexCache<f64> = MultiIndexCache::new(&[2, 2]).unwrap();
let target = |idx: &[usize]| Ok::<f64, String>((idx[0] * 2 + idx[1]) as f64);

fn evaluate(
    cache: &mut MultiIndexCache<f64>,
    target: impl Fn(&[usize]) -> Result<f64, String>,
    idx: &[usize],
) -> Result<f64, String> {
    match cache.get(idx).unwrap() {
        Some(value) => Ok(value),
        None => {
            let value = target(idx)?; // a failure is never cached
            cache.insert(idx, value).unwrap();
            Ok(value)
        }
    }
}

assert_eq!(evaluate(&mut cache, target, &[1, 1]).unwrap(), 3.0);
assert_eq!(evaluate(&mut cache, target, &[1, 1]).unwrap(), 3.0);
assert_eq!(cache.hits(), 1);
assert_eq!(cache.misses(), 1);
// The first table: 4 buckets of a u64 key, an f64 value and a control byte, plus 16 control bytes.
assert_eq!(cache.retained_bytes(), 4 * (8 + 8 + 1) + 16);
```

When your requests are entries of a structure whose keys add -- a matrix over
two disjoint site sets, for example, because `key(i, j) = key_left[i] +
key_right[j]` -- `MultiIndexCache::evaluate_keyed` serves them from the cache's
own per-side keys (`left_keys` / `right_keys`), so a hit costs no point assembly
and no coordinate validation. The keys are built and validated by the cache,
tagged by side in the type system, and bound to that cache and its generation, so
a key of another cache or of a cleared cache is a typed error rather than a
silent miss. Only `u64` and `u128` caches build side keys; a wider cache returns
`CacheKeyError::SideKeyUnsupported`. A caller with plain points keeps using `get`
and `insert`.

### Performance guidance

- `CachedFunction` is most useful when the function evaluation is expensive
  (e.g., solving a differential equation for each index).
- For cheap functions (arithmetic, elementary functions), the caching overhead
  may not be worth it.
- The cache grows with the number of unique indices evaluated. For very
  high-dimensional problems, memory usage may become significant.
- The quantics TCI entry points now memoize their target this way, which removed
  the record-only `HashMap<Vec<usize>, V>` that used to sit on that path
  (issue #747).
- The components of `quanticscrossinterpolate_multicomponent` share one such memo
  per call: a point one component evaluated is not requested from the callback
  again (issue #1463). This assumes the callback is a pure function of the point.

## Manual Integral

For a uniform half-open grid on `[x_min, x_max)`, the quantics tensor train sum becomes a Riemann integral after multiplying by the cell width:

`integral = tt.sum().unwrap() * (x_max - x_min) / 2^R`

```rust
# use tensor4all_simplett::AbstractTensorTrain;
# use tensor4all_tensorci::{crossinterpolate2, TCI2Options};
# let r = 8;
# let local_dims = vec![2; r];
# let x_max = 1.0_f64;
# let step = x_max / (1usize << r) as f64;
# let f = move |idx: &Vec<usize>| {
#     let q = idx.iter().fold(0usize, |acc, &bit| (acc << 1) | bit);
#     let x = q as f64 * step;
#     (-3.0 * x).exp()
# };
# let tensor4all_tensorci::TCI2OptimizationResult { tci, ranks: _ranks, errors: _errors, .. } = crossinterpolate2::<f64, _, fn(&[Vec<usize>]) -> Vec<f64>>(
#     f, None, local_dims, vec![vec![0; r]],
#     TCI2Options { tolerance: 1e-12, seed: Some(42), ..Default::default() },
# ).unwrap();
let tt = tci.to_tensor_train().unwrap();
let integral = tt.sum().unwrap() * (x_max - 0.0) / (1usize << r) as f64;

// For f(x) = exp(-3x) on [0, 1): integral = (1 - e^{-3}) / 3
let exact_integral = (1.0 - (-3.0_f64).exp()) / 3.0;
// R=8 gives 256 grid points; Riemann sum error is O(h) ~ 1/256
assert!((integral - exact_integral).abs() < 1e-2);
```


## TreeTCI candidate-matrix evaluation

Every batch TreeTCI evaluates for an edge update, and for a site tensor with two
or more factors, is a candidate matrix: left candidates times right candidates,
the two sides together covering each site once. A `TreeTciBatchEvaluator`
receives those batches as a `CandidateRequest` (the two `CandidateSide`s and
`CandidateEntries::All` or `Pairs`) through `crossinterpolate2_with_evaluator`,
`TreeTciEvaluationMemo::optimize_with_evaluator` and
`TreeTciEvaluationMemo::to_treetn_with_evaluator`. All other batches go to its
required `evaluate_points`. Without a memo a matrix arrives whole, as `All`;
with one, each chunk's distinct misses arrive as `Pairs`. A target built from
tree tensor networks on the same topology can answer a request with
`TreeTNCachedEvaluator::evaluate_candidates_typed`, which takes the same two
sides.

The default `evaluate_candidates` assembles the requested points and calls
`evaluate_points` exactly as the closure entries do, so an evaluator that only
provides `evaluate_points` reproduces a closure run bit for bit:

```rust
# use tensor4all_treetci::{
#     crossinterpolate2, crossinterpolate2_with_evaluator, DefaultProposer, GlobalIndexBatch,
#     TreeTciBatchEvaluator, TreeTciGraph, TreeTciOptions,
# };
# fn main() -> Result<(), Box<dyn std::error::Error>> {
fn f(batch: GlobalIndexBatch<'_>) -> Vec<f64> {
    batch
        .data()
        .chunks_exact(batch.n_sites())
        .map(|p| 1.0 / (1.0 + p.iter().sum::<usize>() as f64))
        .collect()
}

struct PointsOnly;
impl TreeTciBatchEvaluator<f64> for PointsOnly {
    type Error = anyhow::Error;
    fn evaluate_points(&mut self, batch: GlobalIndexBatch<'_>) -> anyhow::Result<Vec<f64>> {
        Ok(f(batch))
    }
}

let options = TreeTciOptions { seed: Some(1), ..Default::default() };
let structured = crossinterpolate2_with_evaluator::<f64, _, _, _>(
    &mut PointsOnly, vec![3; 4], TreeTciGraph::linear_chain(4)?, vec![vec![0; 4]],
    options.clone(), None, &DefaultProposer, &mut (),
)?;
let flat = crossinterpolate2::<f64, _, _, _, _>(
    |batch| Ok::<_, anyhow::Error>(f(batch)), vec![3; 4], TreeTciGraph::linear_chain(4)?,
    vec![vec![0; 4]], options, None, &DefaultProposer, &mut (),
)?;
assert_eq!(structured.ranks, flat.ranks);
assert_eq!(structured.errors, flat.errors);
assert_eq!(structured.evaluation, flat.evaluation);
# Ok(())
# }
```

## TreeTCI stopping diagnostics

For tree interpolation (`tensor4all-treetci`), `TreeTciOptions::ncheck_history`
sets the positive trailing history window, default 3. Convergence requires all
recorded errors below `tolerance`, no global pivots found in that window, and
`last_rank <= min(window) + rank_slack * max(window)`. The same window controls
bond-cap saturation and the sampled local-threshold-floor stop.

Keep the default `rank_slack = 0.0` for the existing exact rank test, which
accepts shrinking ranks. Opting into `0.03` can avoid extra sweeps caused by
small rank fluctuations near the tolerance. A larger slack can stop while
new modes are still being discovered, so check the resulting network against
independent samples before adopting a nonzero value. This option changes no
error threshold and supplies no full-network error guarantee.

Both `TreeTciOptimizationResult` and `TreeTciRunResult` expose `nglobal_pivots`
alongside `ranks` and `errors`, with one count per completed iteration.
Disabled or skipped searches contribute zero; a zero alone does not mean an
independent residual check ran. `TreeTciInterpolator` requires
`max_iter >= ncheck_history`; raw tree entry points permit a shorter budget
and return `MaxIterations` without a complete window.
