# Interpolative QTT

Interpolative QTT builds a tensor train by sampling a function through local
Chebyshev-Lobatto interpolation. This is useful when the function is already
given on a physical interval and known nonsmooth or sharply localized points
should stay on a multiscale refinement path.

Runnable source: [`docs/tutorial-code/src/bin/interpolative_qtt.rs`](../../../../tutorial-code/src/bin/interpolative_qtt.rs)

## Key API Pieces

Use `interpolate_single_scale` for a smooth one-dimensional function on one
interval. The constructor returns a `TreeTN<IdxTensor, usize>` chain and its
physical indices in most-significant to least-significant bit order. A point
with all bits zero evaluates the left endpoint of the sampled interval.

```rust
# fn main() -> anyhow::Result<()> {
use tensor4all_interpolativeqtt::{interpolate_single_scale, InterpolativeQttOptions};

let options = InterpolativeQttOptions::default().with_tolerance(1e-12);
let context = tensor4all_tensorbackend::CpuExecutionContext::from_backend(
    tensor4all_tensorbackend::CpuBackend::with_threads(1).unwrap(),
);
let (tree, sites) = context
    .with_session(|exec| interpolate_single_scale(exec,
    |x| (-x * x).exp(),
    -1.0,
    1.0,
    5,
    12,
    &options,
))??;

let value = tree.evaluate_point(&sites, &[0, 0, 0, 0, 0])?.real();
assert!((value - (-1.0_f64).exp()).abs() < 1e-10);
# Ok(())
# }
```

Use `interpolate_multi_scale` when a known location should remain refined. The
following target is a finite, softened version of `1 / r^2`; the point `x = 0`
is still the sharp feature.

```rust
# fn main() -> anyhow::Result<()> {
use tensor4all_interpolativeqtt::{interpolate_multi_scale, InterpolativeQttOptions};

let epsilon = 0.2_f64;
let inverse_square = |x: f64| 1.0 / (x.abs() + epsilon).powi(2);
let options = InterpolativeQttOptions::default().with_tolerance(1e-12);
let context = tensor4all_tensorbackend::CpuExecutionContext::from_backend(
    tensor4all_tensorbackend::CpuBackend::with_threads(1).unwrap(),
);
let (tree, sites) = context
    .with_session(|exec| interpolate_multi_scale(exec,
    inverse_square,
    -1.0,
    1.0,
    5,
    16,
    &[0.0],
    &options,
))??;

let value = tree.evaluate_point(&sites, &[0, 0, 0, 0, 0])?.real();
assert!((value - inverse_square(-1.0)).abs() < 1e-8);
# Ok(())
# }
```

The multidimensional constructor fuses all variables at the same bit level. For
two variables each site has dimension `4`, corresponding to the two binary
digits at that level. In column-major order the first axis varies fastest, so
bits `x_bit` and `y_bit` form the site coordinate `x_bit + 2 * y_bit`.

```rust
# fn main() -> anyhow::Result<()> {
use tensor4all_interpolativeqtt::{interpolate_multi_scale_nd, InterpolativeQttOptions};

let epsilon = 0.2_f64;
let radial_inverse_square = |x: &[f64]| {
    1.0 / (x[0] * x[0] + x[1] * x[1] + epsilon * epsilon)
};
let options = InterpolativeQttOptions::default().with_tolerance(1e-12);
let context = tensor4all_tensorbackend::CpuExecutionContext::from_backend(
    tensor4all_tensorbackend::CpuBackend::with_threads(1).unwrap(),
);
let (tree, sites) = context
    .with_session(|exec| interpolate_multi_scale_nd(exec,
    radial_inverse_square,
    &[-1.0, -1.0],
    &[1.0, 1.0],
    4,
    8,
    &[vec![0.0, 0.0]],
    &options,
))??;

let value = tree.evaluate_point(&sites, &[0, 0, 0, 0])?.real();
assert!((value - radial_inverse_square(&[-1.0, -1.0])).abs() < 1e-8);
# Ok(())
# }
```

The tutorial binary runs these three constructions and uses
`TreeTNCachedEvaluator` to evaluate each grid in a batch before writing the CSV
output for the plots below.

## What It Computes

The first example uses single-scale interpolation for `exp(-x^2)`. The second
uses multiscale interpolation for a softened one-dimensional inverse-square
profile, keeping the origin on the refinement path.

![One-dimensional Interpolative QTT values](interpolative_qtt_1d_values.png)

The third example uses `interpolate_multi_scale_nd` for a two-dimensional
softened radial inverse-square profile. The error plot uses `log10` absolute
error so both the peak and the background remain visible.

![Two-dimensional Interpolative QTT values and error](interpolative_qtt_2d_values.png)

The final plot compares the bond dimensions for all three examples. The
multiscale cases need larger internal spaces near the refined point, and the
two-dimensional fused sites are more expensive than the one-dimensional sites.

![Bond dimensions for Interpolative QTT examples](interpolative_qtt_bond_dims.png)

## Independent dyadic patches

`interpolate_patched_nd` constructs separate boxes instead of refining inside a
single train. It runs in a CPU execution context the caller configures. Its
evaluator receives column-major `[D, n_points]` coordinates and that context's
engine execution token. Real and complex values use the same API. Each accepted
`InterpolativePatch` contains the fixed leading bits of each axis, a TreeTN
over the remaining bits with its ordered `site_indices`, and an absolute
per-value error estimate of that TreeTN.

The [patched tutorial source](../../../../tutorial-code/src/bin/patched_interpolative_qtt.rs)
constructs a complex two-dimensional Green's function, converts the patches to
`PartitionedTreeTN`, and checks the patched Fourier transform against a
sixteen-point direct DFT. Run it with
`cargo run -p tensor4all-tutorial-code --bin patched_interpolative_qtt`.

```rust
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# use std::convert::Infallible;
# use num_complex::Complex64;
# use tensor4all_interpolativeqtt::{interpolate_patched_nd, PatchedInterpolativeOptions};
# use tensor4all_tensorbackend::{CpuBackend, CpuExecutionContext};
# fn green(point: &[f64]) -> Complex64 {
#     let energy = (2.0 * std::f64::consts::PI * point[0]).cos()
#         + (2.0 * std::f64::consts::PI * point[1]).cos();
#     Complex64::new(1.0, 0.0) / Complex64::new(0.2 - energy, 0.1)
# }
{{#include ../../../../tutorial-code/src/bin/patched_interpolative_qtt.rs:construction}}
# Ok(())
# }
```

The caller creates the CPU execution context and passes it in; construction
never creates a backend. Each box is interpolated and then compressed with the
relative `compression_tolerance`. Its `error_estimate` is the checked Chebyshev
residual plus the largest change compression made at sampled grid points
(every point on short axes), so it describes the train that is returned. A box splits
when this estimate exceeds `tolerance`, or its compressed rank exceeds
`max_bond_dim`. With one site left it is sampled exactly. Hitting `max_depth` or `max_patches` produces
an error. The Chebyshev validation uses a single 1D stencil applied along each
axis through the supplied engine, preserving the order of the test points.
Node and validation coordinates use a single column-major buffer per batch.
Compression checks reuse the 1D Lagrange values and cached TreeTN environments.
Dyadic splits, including those in the existing
multiscale and adaptive constructors, fail if a midpoint is not representable.
Validation samples can miss an arbitrary feature, so this is an error
estimate rather than a rigorous certificate for unsampled points.

The tutorial attaches one-hot prefix tensors to each patch's TreeTN using
dimension-one links. It unfuses the remaining sites with
`LinearizationOrder::ColumnMajor` and calls `TreeTN::split_to` to place each
axis at its own node. All physical sites must exist before `SubDomainTreeTN::new`
applies the prefix projector.

For thread parallelism, enable `parallel` and call
`interpolate_patched_nd_on_lanes` with caller-owned `hataori_tenferro::TenferroLanes`.
Choose P engines of B threads each explicitly. Evaluator batches receive the
executing engine's `Exec` token: ignore it for serial callbacks, use
`for_ranges`/`fork`, or call external libraries inside `external`. Algebra and
compression use the same lane engine; narrow waves leave lanes idle. Keep the
callback pure and independent of thread count. Patches are merged and returned
in canonical prefix order. Each lane's algebra runs on tenferro's faer-backed
CPU stack within the lane's thread budget.

### Distributing independent patches with MPI

Enable exactly one of `hataori-mpi` (system MPI) or
`hataori-mpi-rsmpi-rt` (runtime-loaded MPIwrapper), and call
`interpolate_patched_nd_mpi(world, lanes, root, evaluate, lower, upper,
num_bits, polynomial_degree, options)`. The asserted source example
[`patched_mpi.rs`](https://github.com/tensor4all/tensor4all-rs/blob/main/crates/tensor4all-interpolativeqtt/examples/patched_mpi.rs)
constructs two caller-owned engines per rank and interpolates a complex 2D
function. Build it with `cargo build -p tensor4all-interpolativeqtt
--features hataori-mpi --example patched_mpi`, then launch
`mpiexec -n 2 target/debug/examples/patched_mpi`. Runtime loading additionally
requires `MPI_RT_LIB` to name an MPIwrapper shared library. The two features
are mutually exclusive.

All ranks enter on the MPI initialization thread with FUNNELED or stronger
support, the same configuration and lane count, and rank-independent callbacks.
The callback receives off-grid column-major physical coordinates and its engine's
`Exec`; it performs no MPI calls. With P lanes of B threads, budget P × B
numerical threads plus coordinator overhead per rank. Outer scheduling uses a
batch of P patches without prefetch. Early waves may have too little work to
occupy every lane; budgets are not rebalanced. The numerical body and
acceptance/split rules are shared with the serial and local-lane entries; MPI
support alone is not a scaling claim.

Root receives `Some(patches)` in canonical prefix order and peers receive `None`.
Transport preserves compressed core values, gauge, and column-major layout,
recreates physical indices, and drops canonical-region metadata. The sampled
error estimate keeps its original meaning. Identical prefixes are expected on
homogeneous native/faer setups; different CPUs may change near-threshold
acceptance, so cross-host comparisons use numerical tolerances.

MPI patch failures, including those executed on root, converge as
`FanOut { message }` with originating rank, patch identity, category, and
diagnostic text. Their original Rust source/downcast identity is lost. Root
`NotConverged`/`PatchLimit` transitions retain their typed variants there;
peers receive the same diagnostic in `FanOut`. The local-lane executor error
is named `LaneExecution`. Launched regression commands and the transport
contract are recorded in the [MPI design](https://github.com/tensor4all/tensor4all-rs/blob/main/docs/design/interpolativeqtt-mpi.md).

## Vector-valued functions (`R^D -> T^M`)

When approximating an `M`-component function `f: R^D -> T^M` (real `f64` or
complex `Complex64`), the `*_vector` constructors avoid building `M` separate
networks with mismatched patch structures. Every batch callback returns
`M * n` values in column-major `[M, n]` layout (the external component index
varies fastest):

- Full-domain QTT constructors (`interpolate_single_scale_vector`,
  `interpolate_single_scale_nd_vector`, `interpolate_single_scale_sparse_vector`,
  `interpolate_single_scale_sparse_nd_vector`, `interpolate_multi_scale_vector`,
  `interpolate_multi_scale_nd_vector`, `interpolate_adaptive_vector`, and
  `interpolate_adaptive_nd_vector`) return a `VectorInterpolativeQtt` carrying
  `tree`, `external_index`, and `site_indices`.
- Patched QTT constructors (`interpolate_patched_nd_vector` and, with the
  `parallel` feature, `interpolate_patched_nd_vector_on_lanes`) return
  `Vec<InterpolativePatch>` with a shared `external_index: Some(ext)` across all
  patches.
- Piecewise Chebyshev patches (`interpolate_chebyshev_patches_vector` and
  `interpolate_chebyshev_patches_vector_on_lanes`) store `M * (degree + 1)^D`
  node values per patch (external index fastest), inherit child node values bit
  for bit per component, and return `[M, n]` column-major values from
  `ChebyshevPatches::evaluate`.

In all QTT constructors, the external `DynIndex` of dimension `M` sits in the
most significant core (node `0`) with fixed index order `(external_index,
site_indices[0], right_bond)`. SVD compression and `error_estimate` treat the
external index like any other physical index of that core, with acceptance and
splitting driven by the worst component's per-value residual. For `M = 1`, the
vector-valued path reproduces the scalar path bitwise.

```rust
# fn main() -> Result<(), Box<dyn std::error::Error>> {
use tensor4all_interpolativeqtt::{
    interpolate_single_scale_vector, InterpolativeQttOptions,
};
use tensor4all_tensorbackend::{CpuBackend, CpuExecutionContext};

let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
let qtt = context.with_session(|exec| {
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
})??;

let mut all_indices = vec![qtt.external_index.clone()];
all_indices.extend(qtt.site_indices.iter().cloned());
let v0 = qtt.tree.evaluate_point(&all_indices, &[0, 0, 0, 0, 0])?.real();
let v1 = qtt.tree.evaluate_point(&all_indices, &[1, 0, 0, 0, 0])?.real();
assert!((v0 - (-1.0_f64).exp()).abs() < 1e-10);
assert!((v1 - 1.0).abs() < 1e-10);
# Ok(())
# }
```
