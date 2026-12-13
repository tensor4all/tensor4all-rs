# tensor4all-interpolativeqtt

Interpolative Quantics Tensor Train construction for tensor4all-rs.

This crate ports the tested public algorithms from
`InterpolativeQTT.jl` to Rust. Single-scale, multiscale, sparse and adaptive
constructors return a TreeTN and its physical indices in most-significant
bit order. Each index fuses one bit per axis, with axis zero varying fastest.
The TreeTN retains the sampled function's `f64` or `Complex64` dtype.

```rust
use tensor4all_interpolativeqtt::prelude::*;

let context = tensor4all_tensorbackend::CpuExecutionContext::from_backend(

    tensor4all_tensorbackend::CpuBackend::with_threads(1).unwrap(),

);

let (tree, sites) = context

    .with_session(|exec| interpolate_single_scale(exec,
    |x| (-x * x).exp(),
    -2.0,
    2.0,
    5,
    12,
    &InterpolativeQttOptions::default(),
)).unwrap().unwrap();

let value = tree.evaluate_point(&sites, &[0, 0, 0, 0, 0]).unwrap().real();
let expected = (-4.0_f64).exp();
assert!((value - expected).abs() < 1e-10);
```

For unknown localized features, `interpolate_patched_nd` splits failed dyadic
boxes into independent `InterpolativePatch` values. It runs in a
`CpuExecutionContext` the caller configures and passes in. Each patch carries
its fixed leading bits, the local compressed TreeTN and its ordered site indices, and an absolute per-value
error estimate of that train (interpolation residual plus compression change),
which decides acceptance. Options bound rank,
split depth and patch count. Sampling can miss features
between validation points, so the estimate is not a certificate for arbitrary
functions.

The optional `parallel` feature adds `interpolate_patched_nd_on_lanes` for
caller-owned `hataori_tenferro::TenferroLanes`. Evaluator batches receive a
`threadteam::Exec` token from the same engine used for algebra and compression.
Each lane's linear algebra runs on tenferro's faer-backed CPU stack within its
own thread budget.

`interpolate_chebyshev_patches` builds a plain piecewise Chebyshev interpolant
instead of a QTT: an accepted dyadic box keeps its Chebyshev-Lobatto node values
and nothing is compressed. A box that fails its sampled L-infinity residual
splits into `2^D` children, whose node values are exactly the parent's validation
points, so a child never resamples its node grid: it inherits those values and
samples only its own validation points. (`ChebyshevPatches`)
evaluates the result on the continuous box, and `ExtraValidation` optionally
samples points beyond the inherited grid for a residual peak that lies between
them. `parallel` adds `interpolate_chebyshev_patches_on_lanes` with the same
lane contract; the inherited node values travel inside each lane's work item.

### Vector-valued functions (`R^D -> T^M`)

Every QTT constructor (`interpolate_single_scale_vector`,
`interpolate_single_scale_nd_vector`, `interpolate_single_scale_sparse_vector`,
`interpolate_single_scale_sparse_nd_vector`, `interpolate_multi_scale_vector`,
`interpolate_multi_scale_nd_vector`, `interpolate_adaptive_vector`,
`interpolate_adaptive_nd_vector`, `interpolate_patched_nd_vector`, and with
`parallel` `interpolate_patched_nd_vector_on_lanes`) and Chebyshev patch
constructor (`interpolate_chebyshev_patches_vector`, and with `parallel`
`interpolate_chebyshev_patches_vector_on_lanes`) has a vector-valued form whose
batch callback returns `M` values per point in column-major `[M, n]` layout
(external component index fastest).

In QTT constructors, the external `DynIndex` of dimension `M` sits in the most
significant core (node `0`) with index order `(external, quantics digit, right
bond)` and is returned alongside the quantics site indices (in
`VectorInterpolativeQtt::external_index` or
`InterpolativePatch::external_index`). SVD compression, patch acceptance, and
`error_estimate` treat all components jointly, with `error_estimate` reporting
the per-value maximum over all components. In `ChebyshevPatches`, each patch
stores `M * (degree + 1)^D` values (component fastest) and `evaluate` returns
column-major `[M, n]` values. Setting `M = 1` reproduces the scalar path
bitwise.

```rust
use tensor4all_interpolativeqtt::prelude::*;

let context = tensor4all_tensorbackend::CpuExecutionContext::from_backend(
    tensor4all_tensorbackend::CpuBackend::with_threads(1).unwrap(),
);
let qtt = context
    .with_session(|exec| {
        interpolate_single_scale_vector(
            exec,
            |xs| xs.iter().flat_map(|&x| [(-x * x).exp(), x * x]).collect(),
            2,
            -1.0,
            1.0,
            4,
            10,
            &InterpolativeQttOptions::default(),
        )
    })
    .unwrap()
    .unwrap();
let mut indices = vec![qtt.external_index.clone()];
indices.extend(qtt.site_indices.iter().cloned());
let v0 = qtt.tree.evaluate_point(&indices, &[0, 0, 0, 0, 0]).unwrap().real();
let v1 = qtt.tree.evaluate_point(&indices, &[1, 0, 0, 0, 0]).unwrap().real();
assert!((v0 - (-1.0_f64).exp()).abs() < 1e-10);
assert!((v1 - 1.0).abs() < 1e-10);
```

The [guide tutorial](../../docs/book/src/tutorials/quantics-basics/interpolative-qtt.md#independent-dyadic-patches)
links an executable complex 2D construction, TreeTN embedding and patched
Fourier reference check.

Optional `hataori-mpi` (system MPI) or `hataori-mpi-rsmpi-rt` (MPIwrapper
runtime loading) adds `interpolate_patched_nd_mpi(world, lanes, root, ...)`.
Select exactly one MPI feature. Every rank supplies the same configuration and
lane count, and a rank-independent off-grid evaluator. Call on the MPI
initialization thread with FUNNELED or stronger support. Root receives
`Some(patches)` in canonical prefix order; peers receive `None`.

Each rank supplies P engines of B threads, for P × B numerical threads plus
coordinator overhead. Scheduling uses Outer, batch size P and no prefetch;
narrow waves leave lanes idle. MPI sends compressed column-major chain cores,
preserving their values and gauge while rebuilding fresh indices and dropping
canonical-region metadata. MPI patch errors converge as `FanOut { message }`
on every rank and cannot preserve a callback's Rust source identity. Root
refinement-limit errors remain typed there; peers receive the agreed diagnostic
in `FanOut`. The former local-lane `FanOut(MapInError)` is now `LaneExecution`.

The runnable asserted example is `examples/patched_mpi.rs`: build with
`cargo build -p tensor4all-interpolativeqtt --features hataori-mpi --example patched_mpi`
and launch `mpiexec -n 2 target/debug/examples/patched_mpi`. For runtime MPI,
select `hataori-mpi-rsmpi-rt` instead and set `MPI_RT_LIB` to an absolute
MPIwrapper shared-library path. Open MPI run as root also needs
`--allow-run-as-root`; local oversubscription may need `--oversubscribe`.
`scripts/check-interpolativeqtt-mpi.sh` launches the numerical, concurrency,
error-convergence and execution-ownership tests at one and two ranks.
