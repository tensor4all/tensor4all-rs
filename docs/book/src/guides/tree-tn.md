# Tree Tensor Networks

For eager subdomain decomposition and volume-budgeted adaptive patching on
named TreeTNs, continue to the [Partitioned TreeTNs guide](partitioned-treetn.md).
It also covers adaptive patched interpolation of a function on a named tree
with an L2 error that the driver measures itself (`patched_interpolate`).

The `tensor4all-treetn` crate provides a generic tree tensor network (`TreeTN`) that supports
arbitrary tree topologies — not just linear chains. This guide covers construction, canonicalization,
common operations, and the sweep-counting convention used by iterative algorithms.

## Creating a TreeTN

Use `TreeTN::from_tensors` to build a network from individual tensors. The topology is inferred
automatically: two tensors are connected by an edge when they share a **bond index** (a `DynIndex`
that appears in both tensors). Physical (site) indices appear in exactly one tensor.

The example below builds a 3-site MPS chain `t0 -- t1 -- t2`:

```rust
use tensor4all_core::{DynIndex, IdxTensor, TensorLike};
use tensor4all_treetn::TreeTN;

// Site indices (appear in one tensor each)
let s0 = DynIndex::new_dyn(2);
let s1 = DynIndex::new_dyn(2);
let s2 = DynIndex::new_dyn(2);

// Bond indices (shared between adjacent tensors)
let b01 = DynIndex::new_dyn(3);
let b12 = DynIndex::new_dyn(3);

let t0 = IdxTensor::from_dense(vec![s0, b01.clone()], vec![1.0; 6]).unwrap();
let t1 = IdxTensor::from_dense(vec![b01, s1, b12.clone()], vec![1.0; 18]).unwrap();
let t2 = IdxTensor::from_dense(vec![b12, s2], vec![1.0; 6]).unwrap();

let ttn = TreeTN::<IdxTensor, usize>::from_tensors(
    vec![t0, t1, t2],
    vec![0, 1, 2],   // vertex labels
).unwrap();
assert_eq!(ttn.node_count(), 3);
assert_eq!(ttn.edge_count(), 2);
```

Each vertex is labelled by the user-supplied key (here `usize`). Any type that is `Eq + Hash` works.
The tensor at vertex `v` is retrieved with `ttn[v]`.

## Non-Chain Topologies

`TreeTN` is not limited to linear chains. Any tree structure works, including Y-shapes, stars,
and arbitrary branching topologies. Below is a **Y-shaped** tree with a central hub connected
to three leaves:

```rust
use tensor4all_core::{DynIndex, IdxTensor, TensorLike};
use tensor4all_treetn::TreeTN;

// Site indices for the four nodes
let s_hub = DynIndex::new_dyn(2);
let s_a   = DynIndex::new_dyn(2);
let s_b   = DynIndex::new_dyn(2);
let s_c   = DynIndex::new_dyn(2);

// Bond indices connecting hub to each leaf
let b_ha = DynIndex::new_dyn(3);
let b_hb = DynIndex::new_dyn(3);
let b_hc = DynIndex::new_dyn(3);

// Hub tensor has 1 site index + 3 bond indices (2 * 3 * 3 * 3 = 54 elements)
let t_hub = IdxTensor::from_dense(
    vec![s_hub, b_ha.clone(), b_hb.clone(), b_hc.clone()],
    vec![1.0_f64; 54],
).unwrap();

// Leaf tensors each have 1 site index + 1 bond index
let t_a = IdxTensor::from_dense(vec![b_ha, s_a], vec![1.0; 6]).unwrap();
let t_b = IdxTensor::from_dense(vec![b_hb, s_b], vec![1.0; 6]).unwrap();
let t_c = IdxTensor::from_dense(vec![b_hc, s_c], vec![1.0; 6]).unwrap();

let ttn = TreeTN::<_, String>::from_tensors(
    vec![t_hub, t_a, t_b, t_c],
    vec!["hub".into(), "A".into(), "B".into(), "C".into()],
).unwrap();

// Y-shape: 4 nodes, 3 edges
assert_eq!(ttn.node_count(), 4);
assert_eq!(ttn.edge_count(), 3);
```

## Canonicalization

Canonicalization orthogonalizes the network toward a chosen **root vertex**, turning all tensors
except the root into isometries. This puts the full norm information into the root tensor and is a
prerequisite for efficient norm computation and truncation.

```rust
use tensor4all_core::{DynIndex, IdxTensor, TensorLike};
use tensor4all_treetn::{TreeTN, CanonicalizationOptions, TruncationOptions};

let s0 = DynIndex::new_dyn(2);
let bond = DynIndex::new_dyn(3);
let s1 = DynIndex::new_dyn(2);

let t0 = IdxTensor::from_dense(
    vec![s0, bond.clone()], vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0],
).unwrap();
let t1 = IdxTensor::from_dense(
    vec![bond, s1], vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0],
).unwrap();

let ttn = TreeTN::<_, i32>::from_tensors(vec![t0, t1], vec![0, 1]).unwrap();

// Canonicalize toward vertex 0
let ttn = ttn.canonicalize([0], CanonicalizationOptions::default()).unwrap();
assert!(ttn.is_canonicalized());

// Truncate bond dimensions after canonicalization
let ttn = ttn.truncate([0], TruncationOptions::default().with_max_bond_dim(2)).unwrap();
assert_eq!(ttn.node_count(), 2);
```

`TruncationOptions` supports both a maximum rank (`with_max_bond_dim`) and a relative tolerance
(`with_rtol`). Truncation discards small singular values on each bond, reducing memory and
contraction cost at the expense of a controlled approximation error.

A bond that equals the maximum rank does not show whether the cap cut anything: the exact rank may
be the same number. `truncate_with_report` returns the same network and a `TruncationReport` that
answers this. `error_bound()` bounds the Frobenius distance to the input, and its field
`by_max_bond_dim` is the part that the cap discarded and the tolerance would have kept:

```rust
use tensor4all_core::{DynIndex, IdxTensor};
use tensor4all_treetn::{TreeTN, TruncationOptions};

// The matrix diag(4, 3) has norm 5 and the singular values 4 and 3.
let (s0, s1, bond) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2), DynIndex::new_dyn(2));
let t0 = IdxTensor::from_dense(vec![s0, bond.clone()], vec![1.0, 0.0, 0.0, 1.0]).unwrap();
let t1 = IdxTensor::from_dense(vec![bond, s1], vec![4.0, 0.0, 0.0, 3.0]).unwrap();
let ttn = TreeTN::<_, i32>::from_tensors(vec![t0, t1], vec![0, 1]).unwrap();

// A cap of 2 equals the rank and cuts nothing.
let options = TruncationOptions::default().with_max_bond_dim(2);
let (_, report) = ttn.clone().truncate_with_report([0], options).unwrap();
assert_eq!(report.error_bound().by_max_bond_dim, 0.0);

// A cap of 1 drops the singular value 3, which is 60 % of the norm.
let options = TruncationOptions::default().with_max_bond_dim(1);
let (_, report) = ttn.truncate_with_report([0], options).unwrap();
assert!((report.relative_error_bound().by_max_bond_dim - 0.6).abs() < 1e-14);
```

## Operations

### Batched Readout

Use `TreeTNCachedEvaluator` when reading many points from an unchanged network.
Its input is a column-major `[number_of_indices, number_of_points]` array;
the result follows the input column order, including duplicate points.

`CachedEvaluatorOptions::max_batch_points` defaults to `None`, choosing up to
256 points and reducing that limit when a batch's per-point buffers would pass a
32 MiB estimate: the largest local tensor where the generic centre contraction
stacks a core slice per point, the message columns plus one grouped branch GEMM's
rows where the raw centre kernels read the core in place. A node with three or
more rooted children falls back to the flat kernel above that GEMM's
4,194,304-element admission, so its rows are charged only below the admission; the
two-child kernel has no such admission and is charged at every size. The
raw-centre sizes apply only where the core-based estimate holds a single point; a
larger core-based estimate is kept as it is. This estimate is a sizing heuristic, not an
RSS limit.
`evaluate_candidates_typed` contracts no centre: where the raw kernels apply, its
batches are sized by the same 32 MiB estimate of the message buffers alone,
without the 256-point cap.
Set `Some(n)` for a fixed positive point limit. You can submit a larger batch directly: temporary contraction
buffers are released between internal batches. The input and result vectors
still grow with the point count, and temporary memory depends on bond ranks.
An automatic contraction center is chosen using the first internal batch;
pin `center` when the workload has a known favorable contraction direction.

When the points form a candidate matrix across one edge (left candidates on the
sites behind the edge times right candidates on the rest, as in TreeTCI),
`evaluate_candidates_typed` takes the two sides directly and returns the whole
matrix (column-major, left fastest) or selected `(left, right)` pairs. It
contracts one directed message per distinct candidate on each side and forms the
entries as their products, instead of building a key per assembled point. The
messages share the evaluator's message caches and budget, so a large request can
evict messages that later batches would reuse.

Persistent message payloads default to 64 MiB per evaluator, shared by its
directed-edge caches rather than split evenly between them, and prepared
branch slices default to 32 MiB per scalar kind. The existing byte-budget
options can disable retention with `0` or deliberately permit unlimited
retention with `usize::MAX`. Budgets account for logical payloads, excluding
map metadata and spare capacity. Start with the defaults; benchmark before
increasing the batch size or cache budgets for repeated-assignment workloads.

### Norm Computation

`norm()` returns the Frobenius norm of the tensor represented by the network. It canonicalizes
internally so the result is always exact (up to floating-point precision).

```rust
use tensor4all_core::prelude::*;
use tensor4all_treetn::prelude::*;

let s = DynIndex::new_dyn(2);
let t = IdxTensor::from_dense(vec![s], vec![3.0_f64, 4.0]).unwrap();
let mut ttn = TreeTN::<_, i32>::from_tensors(vec![t], vec![0]).unwrap();

let norm = ttn.norm().unwrap();
// ||[3, 4]|| = 5
assert!((norm - 5.0).abs() < 1e-10);
```

### Dense Conversion

`to_dense()` contracts all bond indices and returns a single `IdxTensor` whose indices are the
physical (site) indices of the network. For large networks this can be expensive — use it mainly
for testing or small examples.

```rust
use tensor4all_core::{DynIndex, IdxTensor, TensorIndex, TensorLike};
use tensor4all_treetn::TreeTN;

let s0 = DynIndex::new_dyn(2);
let bond = DynIndex::new_dyn(2);
let s1 = DynIndex::new_dyn(2);

let t0 = IdxTensor::from_dense(
    vec![s0, bond.clone()], vec![1.0_f64, 0.0, 0.0, 1.0],
).unwrap();
let t1 = IdxTensor::from_dense(
    vec![bond, s1], vec![1.0_f64, 0.0, 0.0, 1.0],
).unwrap();

let ttn = TreeTN::<_, i32>::from_tensors(vec![t0, t1], vec![0, 1]).unwrap();
let dense = ttn.to_dense().unwrap();
assert_eq!(dense.num_external_indices(), 2);
```

### Addition

Two `TreeTN`s with the **same topology and matching site indices** can be added with `add`. The
result has the same tree structure, but each bond dimension is the sum of the two input bond
dimensions (direct-sum construction).

```rust
use tensor4all_core::prelude::*;
use tensor4all_treetn::prelude::*;

let s = DynIndex::new_dyn(2);
let t = IdxTensor::from_dense(vec![s.clone()], vec![1.0_f64, 2.0]).unwrap();
let ttn = TreeTN::<_, usize>::from_tensors(vec![t], vec![0]).unwrap();

// sum represents ttn + ttn
let sum = ttn.add(&ttn).unwrap();
let dense = sum.to_dense().unwrap();
let expected = IdxTensor::from_dense(vec![s], vec![2.0, 4.0]).unwrap();
assert!(dense.distance(&expected).unwrap() < 1e-12);
```

To sum more than two networks exactly, use `TreeTN::exact_sum` with a `SumEngine`. The default,
`SumEngine::Binary`, adds the terms one by one, `((t0 + t1) + t2) + ...`, which copies the growing
partial sum at every add. `SumEngine::Nary` builds the same network in one N-ary direct-sum pass
(`TreeTN::add_many`), which is much faster for many terms. It allocates the whole summed network at
once, so it is opt-in. `SumEngine::NaryWithin { limit_bytes }` uses the N-ary pass only while the
estimated size of the sum fits the limit, and falls back to the binary chain otherwise. The result
reports which method ran:

```rust
use tensor4all_core::prelude::*;
use tensor4all_treetn::prelude::*;

let s = DynIndex::new_dyn(2);
let terms: Vec<_> = (1..=3)
    .map(|k| {
        let t = IdxTensor::from_dense(vec![s.clone()], vec![k as f64, 0.0]).unwrap();
        TreeTN::<_, usize>::from_tensors(vec![t], vec![0]).unwrap()
    })
    .collect();
let refs: Vec<_> = terms.iter().collect();

let engine = SumEngine::NaryWithin { limit_bytes: SumEngine::DEFAULT_NARY_LIMIT_BYTES };
let sum = TreeTN::exact_sum(&refs, engine).unwrap();
assert!(sum.used_nary);
let expected = IdxTensor::from_dense(vec![s], vec![6.0, 0.0]).unwrap();
assert!(sum.network.to_dense().unwrap().distance(&expected).unwrap() < 1e-12);
```

After addition the bond dimensions grow, so it is common to follow up with `truncate` to keep them
manageable.

### Contraction

A `TreeTN` can be fully contracted to a scalar or dense tensor via `to_dense()`. For
network-to-network contractions (e.g., computing inner products or applying operators), use the
higher-level contraction APIs provided by `tensor4all-treetn`. Refer to the crate documentation for
variational (fit) contraction, which avoids the exponential cost of naive full contraction.

## SimpleTT vs TreeTN

`tensor4all-simplett` provides a simpler `SimpleTensorTrain` type optimized for linear chains.
Choose based on your needs:

| Feature | `SimpleTensorTrain` (simplett) | `TreeTN` (treetn) |
|---------|--------------------------|-------------------|
| Topology | Linear chain only | Any tree |
| Storage | `Vec<Tensor3>` (3-leg tensors) | Named graph of arbitrary-rank tensors |
| Performance | Lower overhead for chains | General but slightly more overhead |
| Use case | MPS, simple 1D | Branching geometries, general TTN |

**Rule of thumb**: If your tensor network is a linear chain and you want maximum performance,
use `SimpleTensorTrain`. If you need branching structure, named nodes, or plan to compose multiple
operators on a tree, use `TreeTN`. You can convert between them using
`tensor_train_to_treetn` with the explicit `simplett-bridge` Cargo feature on
`tensor4all-treetn`; the bridge is off by default. Native chains can use
`TreeTN::from_chain_cores` directly.

## Sweep Counting

Iterative algorithms (DMRG-like local updates, fitting) sweep through the network edges multiple
times. `tensor4all-treetn` uses the **`nfullsweeps`** convention:

| Term | Meaning |
|------|---------|
| **Half sweep** | Visit each edge once in a single direction (used in `tensor4all-itensorlike`) |
| **Full sweep** | Visit each edge twice — forward **and** backward (Euler tour) |

The relationship is `nfullsweeps = nhalfsweeps / 2`.

Concretely:

- `nfullsweeps = 1` — each edge is updated twice (once per direction).
- `nfullsweeps = 2` — each edge is updated four times total.

When interoperating with code that uses `nhalfsweeps`, divide by two before passing the value to
`tensor4all-treetn` APIs.

A fit contraction starts its sweeps from a zip-up of the two inputs. With large bond dimensions that start can
dominate the time and memory; `ContractionOptions::with_initial_max_bond_dim(k)` (or the same method on
`FitOptions`) caps it at bond dimension `k`. The sweeps then grow the bonds as far as `svd_policy` or
`max_bond_dim` allows; with neither set they keep the start's bond dimensions. With a single sweep, `k` has to be
large enough for the requested accuracy.

## Experimental sketched products

For Hadamard products of existing compatible trees, see the
[experimental RSI guide](tree-rsi.md). Validate actual output error separately
from its local interpolation diagnostics.

## Krylov solvers over tree vectors

For global GMRES with a whole tree as each vector, see
[Krylov solvers over TreeTN vectors](tree-krylov.md). That guide covers exact
vector-space algebra, explicit truncation, and a checked branched-tree solve.
