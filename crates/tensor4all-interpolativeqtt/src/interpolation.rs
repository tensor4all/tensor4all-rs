//! Interpolation constructors and analysis routines.

mod vector;

pub(crate) use vector::unfuse_external_index;
pub use vector::{
    interpolate_adaptive_nd_vector, interpolate_adaptive_vector, interpolate_multi_scale_nd_vector,
    interpolate_multi_scale_vector, interpolate_single_scale_nd_vector,
    interpolate_single_scale_sparse_nd_vector, interpolate_single_scale_sparse_vector,
    interpolate_single_scale_vector, VectorInterpolativeQtt,
};

use tensor4all_core::legacy::mat_mul;
use tensor4all_core::{
    ColMajorArray, ColMajorArrayRef, CommonScalar, DynIndex, IdxTensor, IndexLike,
};
use tensor4all_tensorbackend::{
    explicit::Session, BlasMul, ExecutionEngine, Matrix, StorageScalar, TensorElement,
};
use tensor4all_treetn::TreeTN;

use crate::basis::{direct_product_core_tensors, interpolation_tensor, LagrangePolynomials};
use crate::core_array::{core_at, core_buffer, core_from_fn, set_core};
use crate::error::{invalid_argument, InterpolativeQttError, Result};
use crate::interval::{Interval, NInterval};
use crate::options::InterpolativeQttOptions;
use crate::InterpolativeQtt;

/// The value type of an interpolative QTT: `f64` or `Complex64`.
///
/// Every constructor in this crate is generic over it. The function is sampled
/// in `T` and every core of the result is stored in `T`. The local Lagrange
/// basis and the refinement cores are computed in `f64` and lifted with
/// [`CommonScalar::from_f64`]. For `T = f64` that lift is the identity, so a
/// real interpolant is bit-for-bit the one the real-only constructors built.
///
/// The trait has a blanket implementation; it only names the bounds the
/// construction and the compression need, so callers can write
/// `T: InterpolativeScalar` in their own generic code. Its real type is `f64`
/// (`f64`), the precision of the basis.
///
/// # Examples
/// ```
/// use num_complex::Complex64;
/// use tensor4all_interpolativeqtt::{
///     interpolate_single_scale, InterpolativeQttOptions, InterpolativeScalar,
/// };
///
/// fn at_origin<T: InterpolativeScalar>(f: impl Fn(f64) -> T) -> (f64, f64) {
///     let context = tensor4all_tensorbackend::CpuExecutionContext::from_backend(
///         tensor4all_tensorbackend::CpuBackend::with_threads(1).unwrap(),
///     );
///     let (tree, sites) = context
///         .with_session(|exec| interpolate_single_scale(exec, f, 0.0, 1.0, 4, 6,
///         &InterpolativeQttOptions::default())).unwrap().unwrap();
///     let value = tree.evaluate_point(&sites, &[0, 0, 0, 0]).unwrap();
///     (value.real(), value.imag())
/// }
///
/// let (real, imag) = at_origin(|x| 1.0 + x);
/// assert!((real - 1.0).abs() < 1e-12 && imag == 0.0);
/// let (real, imag) = at_origin(|x| Complex64::new(1.0 + x, -2.0));
/// assert!((real - 1.0).abs() < 1e-12 && (imag + 2.0).abs() < 1e-12);
/// ```
pub trait InterpolativeScalar:
    TensorElement<Real = f64> + CommonScalar + StorageScalar + BlasMul
{
}

impl<T> InterpolativeScalar for T where
    T: TensorElement<Real = f64> + CommonScalar + StorageScalar + BlasMul
{
}

/// Lift a real basis core into the value type of the interpolant.
pub(crate) fn lift<T: InterpolativeScalar>(core: &ColMajorArray<f64>) -> Result<ColMajorArray<T>> {
    let dims = [core.shape()[0], core.shape()[1], core.shape()[2]];
    let mut data = core_buffer(dims)?;
    data.extend(core.data().iter().map(|&value| T::from_f64(value)));
    Ok(ColMajorArray::new(data, dims.to_vec())?)
}

/// Construct a one-dimensional single-scale interpolative QTT.
/// `f` is sampled through a Chebyshev-Lobatto local basis on `[a, b)`.
/// `num_bits` is the number of quantics sites, and `polynomial_degree`
/// controls the local interpolation order. The result is a binary
/// [`InterpolativeQtt`] whose site values are zero-based quantics digits;
/// `T` is the value type of `f` ([`InterpolativeScalar`]).
/// # Errors
/// Returns [`crate::error::InterpolativeQttError::InvalidArgument`] when the
/// domain bounds, `num_bits`, `polynomial_degree`, or `options` are invalid,
/// [`crate::error::InterpolativeQttError::NonFinite`] when `f` returns NaN or
/// infinity at a sample point, and
/// [`crate::error::InterpolativeQttError::Tree`] when a core
/// construction or the compression fails.
/// # Examples
/// ```
/// use tensor4all_interpolativeqtt::{
///     interpolate_single_scale, InterpolativeQttOptions,
/// };
/// let context = tensor4all_tensorbackend::CpuExecutionContext::from_backend(
///     tensor4all_tensorbackend::CpuBackend::with_threads(1).unwrap(),
/// );
/// let (tree, sites) = context
///     .with_session(|exec| interpolate_single_scale(exec,
///     |x| x * x,
///     0.0,
///     1.0,
///     4,
///     8,
///     &InterpolativeQttOptions::default(),
/// )).unwrap().unwrap();
/// let value = tree.evaluate_point(&sites, &[0, 0, 0, 0]).unwrap().real();
/// assert!(value.abs() < 1e-10);
/// ```
pub fn interpolate_single_scale<T, F>(
    exec: &mut dyn ExecutionEngine,
    f: F,
    a: f64,
    b: f64,
    num_bits: usize,
    polynomial_degree: usize,
    options: &InterpolativeQttOptions,
) -> Result<InterpolativeQtt>
where
    T: InterpolativeScalar,
    F: Fn(f64) -> T,
{
    interpolate_single_scale_nd(
        exec,
        |coords| f(coords[0]),
        &[a],
        &[b],
        num_bits,
        polynomial_degree,
        options,
    )
}

/// Construct a fused multidimensional single-scale interpolative QTT.
/// `lower` and `upper` define the box. Each quantics site fuses all dimensions
/// at the same bit level, so a `D`-dimensional interpolant has site dimension
/// `2^D` and `num_bits` sites.
/// # Errors
/// Returns [`crate::error::InterpolativeQttError::InvalidArgument`] when the
/// domain bounds, `num_bits`, `polynomial_degree`, or `options` are invalid,
/// [`crate::error::InterpolativeQttError::NonFinite`] when `f` returns NaN or
/// infinity at a sample point, and
/// [`crate::error::InterpolativeQttError::Tree`] when a core
/// construction or the compression fails.
/// # Examples
/// ```
/// use tensor4all_interpolativeqtt::{
///     interpolate_single_scale_nd, InterpolativeQttOptions,
/// };
/// let context = tensor4all_tensorbackend::CpuExecutionContext::from_backend(
///     tensor4all_tensorbackend::CpuBackend::with_threads(1).unwrap(),
/// );
/// let (tree, sites) = context
///     .with_session(|exec| interpolate_single_scale_nd(exec,
///     |x| x[0] + x[1],
///     &[0.0, 0.0],
///     &[1.0, 1.0],
///     3,
///     5,
///     &InterpolativeQttOptions::default(),
/// )).unwrap().unwrap();
/// assert_eq!(tree.node_count(), 3);
/// assert!((tree.evaluate_point(&sites, &[1, 2, 0]).unwrap().real() - 0.75).abs() < 1e-10);
/// ```
pub fn interpolate_single_scale_nd<T, F>(
    exec: &mut dyn ExecutionEngine,
    f: F,
    lower: &[f64],
    upper: &[f64],
    num_bits: usize,
    polynomial_degree: usize,
    options: &InterpolativeQttOptions,
) -> Result<InterpolativeQtt>
where
    T: InterpolativeScalar,
    F: Fn(&[f64]) -> T,
{
    let ndims = lower.len();
    let (tree, _, sites) = vector::interpolate_single_scale_nd_core(
        exec,
        &|points: ColMajorArrayRef<'_, f64>| points.data().chunks_exact(ndims).map(&f).collect(),
        1,
        lower,
        upper,
        num_bits,
        polynomial_degree,
        options,
        false,
    )?;
    Ok((tree, sites))
}

/// Construct a one-dimensional multiscale interpolative QTT.
/// `cusp_locations` identifies points that should remain on a refinement path
/// instead of being locally interpolated too early. This is useful for known
/// nonsmooth points such as absolute-value cusps or removable singularities.
/// # Errors
/// Returns [`crate::error::InterpolativeQttError::InvalidArgument`] when the
/// domain bounds, `num_bits`, `polynomial_degree`, `options`, or a cusp
/// location are invalid, and
/// [`crate::error::InterpolativeQttError::Tree`] when a core
/// construction or the compression fails.
/// # Examples
/// ```
/// use tensor4all_interpolativeqtt::{
///     interpolate_multi_scale, InterpolativeQttOptions,
/// };
/// let context = tensor4all_tensorbackend::CpuExecutionContext::from_backend(
///     tensor4all_tensorbackend::CpuBackend::with_threads(1).unwrap(),
/// );
/// let (tree, sites) = context
///     .with_session(|exec| interpolate_multi_scale(exec,
///     |x| x.abs(),
///     -1.0,
///     1.0,
///     4,
///     8,
///     &[0.0],
///     &InterpolativeQttOptions::default(),
/// )).unwrap().unwrap();
/// assert_eq!(tree.node_count(), 4);
/// assert!((tree.evaluate_point(&sites, &[0, 0, 0, 0]).unwrap().real() - 1.0).abs() < 1e-10);
/// ```
#[allow(clippy::too_many_arguments)] // `exec` joins the existing eight (tensor4all-rs#1379)
pub fn interpolate_multi_scale<T, F>(
    exec: &mut dyn ExecutionEngine,
    f: F,
    a: f64,
    b: f64,
    num_bits: usize,
    polynomial_degree: usize,
    cusp_locations: &[f64],
    options: &InterpolativeQttOptions,
) -> Result<InterpolativeQtt>
where
    T: InterpolativeScalar,
    F: Fn(f64) -> T,
{
    let cusps: Vec<_> = cusp_locations.iter().map(|&x| vec![x]).collect();
    interpolate_multi_scale_nd(
        exec,
        |coords| f(coords[0]),
        &[a],
        &[b],
        num_bits,
        polynomial_degree,
        &cusps,
        options,
    )
}

/// Construct a fused multidimensional multiscale interpolative QTT.
/// `cusp_locations` contains points in the original coordinate box. Any
/// interval containing one of these points is refined until the final level.
/// # Errors
/// Returns [`crate::error::InterpolativeQttError::InvalidArgument`] when the
/// domain bounds, `num_bits`, `polynomial_degree`, `options`, or a cusp
/// location are invalid, and
/// [`crate::error::InterpolativeQttError::Tree`] when a core
/// construction or the compression fails.
/// # Examples
/// ```
/// use tensor4all_interpolativeqtt::{
///     interpolate_multi_scale_nd, InterpolativeQttOptions,
/// };
/// let context = tensor4all_tensorbackend::CpuExecutionContext::from_backend(
///     tensor4all_tensorbackend::CpuBackend::with_threads(1).unwrap(),
/// );
/// let (tree, sites) = context
///     .with_session(|exec| interpolate_multi_scale_nd(exec,
///     |x| x[0] * x[1],
///     &[0.0, 0.0],
///     &[1.0, 1.0],
///     3,
///     4,
///     &[vec![0.0, 0.0]],
///     &InterpolativeQttOptions::default(),
/// )).unwrap().unwrap();
/// assert!((tree.evaluate_point(&sites, &[1, 2, 0]).unwrap().real() - 0.125).abs() < 1e-10);
/// ```
#[allow(clippy::too_many_arguments)] // `exec` joins the existing eight (tensor4all-rs#1379)
pub fn interpolate_multi_scale_nd<T, F>(
    exec: &mut dyn ExecutionEngine,
    f: F,
    lower: &[f64],
    upper: &[f64],
    num_bits: usize,
    polynomial_degree: usize,
    cusp_locations: &[Vec<f64>],
    options: &InterpolativeQttOptions,
) -> Result<InterpolativeQtt>
where
    T: InterpolativeScalar,
    F: Fn(&[f64]) -> T,
{
    let ndims = lower.len();
    let (tree, _, sites) = vector::interpolate_multi_scale_nd_core(
        exec,
        &|points: ColMajorArrayRef<'_, f64>| points.data().chunks_exact(ndims).map(&f).collect(),
        1,
        lower,
        upper,
        num_bits,
        polynomial_degree,
        cusp_locations,
        options,
        false,
    )?;
    Ok((tree, sites))
}

/// Construct a one-dimensional adaptive interpolative QTT.
/// The interval is recursively refined where the local interpolation error
/// exceeds `adaptive_tolerance`. Known singularities can be supplied to seed a
/// refinement path and avoid evaluating the function at those points.
/// # Errors
/// Returns [`crate::error::InterpolativeQttError::InvalidArgument`] when the
/// domain bounds, `num_bits`, `polynomial_degree`, `options`, adaptive
/// tolerance, or a singularity is invalid,
/// [`crate::error::InterpolativeQttError::NonFinite`] when no interval needs
/// refinement and the final sampling returns NaN or infinity, and
/// [`crate::error::InterpolativeQttError::Tree`] when a core
/// construction or the compression fails.
/// # Examples
/// ```
/// use tensor4all_interpolativeqtt::{
///     interpolate_adaptive, InterpolativeQttOptions,
/// };
/// let context = tensor4all_tensorbackend::CpuExecutionContext::from_backend(
///     tensor4all_tensorbackend::CpuBackend::with_threads(1).unwrap(),
/// );
/// let (tree, sites) = context
///     .with_session(|exec| interpolate_adaptive(exec,
///     |x| x.sin(),
///     0.0,
///     1.0,
///     4,
///     6,
///     1e-8,
///     &[],
///     &InterpolativeQttOptions::default(),
/// )).unwrap().unwrap();
/// let origin = tree.evaluate_point(&sites, &[0; 4]).unwrap().real();
/// assert!((origin - 0.0).abs() < 1e-10);
/// ```
#[allow(clippy::too_many_arguments)]
pub fn interpolate_adaptive<T, F>(
    exec: &mut dyn ExecutionEngine,
    f: F,
    a: f64,
    b: f64,
    num_bits: usize,
    polynomial_degree: usize,
    adaptive_tolerance: f64,
    singularities: &[f64],
    options: &InterpolativeQttOptions,
) -> Result<InterpolativeQtt>
where
    T: InterpolativeScalar,
    F: Fn(f64) -> T,
{
    let singularities_nd: Vec<_> = singularities.iter().map(|&x| vec![x]).collect();
    interpolate_adaptive_nd(
        exec,
        |coords| f(coords[0]),
        &[a],
        &[b],
        num_bits,
        polynomial_degree,
        adaptive_tolerance,
        &singularities_nd,
        options,
    )
}

/// Construct a fused multidimensional adaptive interpolative QTT.
/// The adaptive pass marks boxes whose local interpolation error exceeds
/// `adaptive_tolerance`, then builds a multiscale QTT using those marked
/// boxes.
/// # Errors
/// Returns [`crate::error::InterpolativeQttError::InvalidArgument`] when the
/// domain bounds, `num_bits`, `polynomial_degree`, `options`, adaptive
/// tolerance, or a singularity is invalid,
/// [`crate::error::InterpolativeQttError::NonFinite`] when no interval needs
/// refinement and the final sampling returns NaN or infinity, and
/// [`crate::error::InterpolativeQttError::Tree`] when a core
/// construction or the compression fails.
/// # Examples
/// ```
/// use tensor4all_interpolativeqtt::{
///     interpolate_adaptive_nd, InterpolativeQttOptions,
/// };
/// let context = tensor4all_tensorbackend::CpuExecutionContext::from_backend(
///     tensor4all_tensorbackend::CpuBackend::with_threads(1).unwrap(),
/// );
/// let (tree, sites) = context
///     .with_session(|exec| interpolate_adaptive_nd(exec,
///     |x| x[0] + x[1],
///     &[0.0, 0.0],
///     &[1.0, 1.0],
///     3,
///     4,
///     1e-8,
///     &[],
///     &InterpolativeQttOptions::default(),
/// )).unwrap().unwrap();
/// let origin = tree.evaluate_point(&sites, &[0; 3]).unwrap().real();
/// assert!((origin - 0.0).abs() < 1e-10);
/// ```
#[allow(clippy::too_many_arguments)]
pub fn interpolate_adaptive_nd<T, F>(
    exec: &mut dyn ExecutionEngine,
    f: F,
    lower: &[f64],
    upper: &[f64],
    num_bits: usize,
    polynomial_degree: usize,
    adaptive_tolerance: f64,
    singularities: &[Vec<f64>],
    options: &InterpolativeQttOptions,
) -> Result<InterpolativeQtt>
where
    T: InterpolativeScalar,
    F: Fn(&[f64]) -> T,
{
    let ndims = lower.len();
    let (tree, _, sites) = vector::interpolate_adaptive_nd_core(
        exec,
        &|points: ColMajorArrayRef<'_, f64>| points.data().chunks_exact(ndims).map(&f).collect(),
        1,
        lower,
        upper,
        num_bits,
        polynomial_degree,
        adaptive_tolerance,
        singularities,
        options,
        false,
    )?;
    Ok((tree, sites))
}

/// Construct a one-dimensional sparse single-scale interpolative QTT.
/// The sparse variant replaces the dense interpolation core by an angular
/// local Lagrange core with radius `window_radius`.
/// # Errors
/// Returns [`crate::error::InterpolativeQttError::InvalidArgument`] when the
/// domain bounds, `num_bits`, `polynomial_degree`, `window_radius`, or
/// `options` are invalid,
/// [`crate::error::InterpolativeQttError::NonFinite`] when `f` returns NaN or
/// infinity at a sample point, and
/// [`crate::error::InterpolativeQttError::Tree`] when a core
/// construction or the compression fails.
/// # Examples
/// ```
/// use tensor4all_interpolativeqtt::{
///     interpolate_single_scale_sparse, InterpolativeQttOptions,
/// };
/// let context = tensor4all_tensorbackend::CpuExecutionContext::from_backend(
///     tensor4all_tensorbackend::CpuBackend::with_threads(1).unwrap(),
/// );
/// let (tree, sites) = context
///     .with_session(|exec| interpolate_single_scale_sparse(exec,
///     |x| x.cos(),
///     0.0,
///     1.0,
///     4,
///     8,
///     2,
///     &InterpolativeQttOptions::default(),
/// )).unwrap().unwrap();
/// let origin = tree.evaluate_point(&sites, &[0; 4]).unwrap().real();
/// assert!((origin - 1.0).abs() < 1e-10);
/// ```
#[allow(clippy::too_many_arguments)] // `exec` joins the existing eight (tensor4all-rs#1379)
pub fn interpolate_single_scale_sparse<T, F>(
    exec: &mut dyn ExecutionEngine,
    f: F,
    a: f64,
    b: f64,
    num_bits: usize,
    polynomial_degree: usize,
    window_radius: usize,
    options: &InterpolativeQttOptions,
) -> Result<InterpolativeQtt>
where
    T: InterpolativeScalar,
    F: Fn(f64) -> T,
{
    interpolate_single_scale_sparse_nd(
        exec,
        |coords| f(coords[0]),
        &[a],
        &[b],
        num_bits,
        polynomial_degree,
        window_radius,
        options,
    )
}

/// Construct a fused multidimensional sparse single-scale interpolative QTT.
/// This is the multidimensional version of [`interpolate_single_scale_sparse`]
/// with fused local site dimensions.
/// # Errors
/// Returns [`crate::error::InterpolativeQttError::InvalidArgument`] when the
/// domain bounds, `num_bits`, `polynomial_degree`, `window_radius`, or
/// `options` are invalid,
/// [`crate::error::InterpolativeQttError::NonFinite`] when `f` returns NaN or
/// infinity at a sample point, and
/// [`crate::error::InterpolativeQttError::Tree`] when a core
/// construction or the compression fails.
/// # Examples
/// ```
/// use tensor4all_interpolativeqtt::{
///     interpolate_single_scale_sparse_nd, InterpolativeQttOptions,
/// };
/// let context = tensor4all_tensorbackend::CpuExecutionContext::from_backend(
///     tensor4all_tensorbackend::CpuBackend::with_threads(1).unwrap(),
/// );
/// let (tree, sites) = context
///     .with_session(|exec| interpolate_single_scale_sparse_nd(exec,
///     |x| x[0] + x[1],
///     &[0.0, 0.0],
///     &[1.0, 1.0],
///     3,
///     6,
///     2,
///     &InterpolativeQttOptions::default(),
/// )).unwrap().unwrap();
/// assert!((tree.evaluate_point(&sites, &[1, 2, 0]).unwrap().real() - 0.75).abs() < 1e-10);
/// ```
#[allow(clippy::too_many_arguments)] // `exec` joins the existing eight (tensor4all-rs#1379)
pub fn interpolate_single_scale_sparse_nd<T, F>(
    exec: &mut dyn ExecutionEngine,
    f: F,
    lower: &[f64],
    upper: &[f64],
    num_bits: usize,
    polynomial_degree: usize,
    window_radius: usize,
    options: &InterpolativeQttOptions,
) -> Result<InterpolativeQtt>
where
    T: InterpolativeScalar,
    F: Fn(&[f64]) -> T,
{
    let ndims = lower.len();
    let (tree, _, sites) = vector::interpolate_single_scale_sparse_nd_core(
        exec,
        &|points: ColMajorArrayRef<'_, f64>| points.data().chunks_exact(ndims).map(&f).collect(),
        1,
        lower,
        upper,
        num_bits,
        polynomial_degree,
        window_radius,
        options,
        false,
    )?;
    Ok((tree, sites))
}

/// Recover multiresolution Chebyshev-Lobatto values from a binary QTT.
/// Pass the tree and ordered physical indices from the constructor. Request
/// its stored scalar type as `T`. The supported value of `q` is 1.
/// The returned vector has one matrix per coarse level. Matrix `k - 1` has
/// `2^k` rows and `basis.len()` columns, where each row corresponds to one
/// subinterval and each column to one local Chebyshev-Lobatto node. The
/// matrices carry the train's value type `T`; the restriction between levels is
/// real.
///
/// # Accuracy of the finest level
/// The last QTT core holds the interpolant of each finest subinterval at the two
/// local points `t = 0` and `t = 1/2`, so two routes are possible and this
/// function picks between them from the train itself:
///
/// * If the train is still the **uncompressed construction** — every bond at the
///   construction's full dimension, the finest core proportional to
///   `L_alpha(sigma / 2)`, and the reconstruction agreeing with the train's own
///   samples where two subintervals meet — then the bond index names a local basis
///   function and the coefficients the parent levels produced are evaluated in that
///   basis at the node itself. The finest matrix is then exact at **every** node,
///   without a blend. Scaling the finest core keeps this route when it only
///   changes the core's overall factor.
/// * Otherwise, which includes every SVD-compressed train, the last bond is in an
///   arbitrary gauge and no more than the two stored samples per subinterval can
///   be used. The finest matrix is then the linear blend
///   `(1 - 2c) p(0) + 2c p(1/2)` for node `c`. It reproduces the exact node values
///   for `c = 0` and `c = 1/2`, and for every node when `basis.len() == 2`
///   (degree 1). For degree >= 2 the other nodes carry an `O(h^2)` error with
///   `h = 2^-(k_out)` times the subinterval width.
///
/// The uncompressed test is **sufficient, not necessary**: it measures how the
/// train was built, not the rank of the represented function, so a full-rank train
/// of a low-rank function takes the exact route. A compressed train that happens to
/// agree with the exact values is not detected as exact and keeps the blend, as does
/// a train whose finest core or earlier coefficient columns were rewritten in a way
/// that moves the reconstruction off the train's own samples.
///
/// What the check can and cannot hold: it detects a truncated train, a rescaled
/// train, and any rewrite that moves the reconstruction off the samples the train
/// stores — at `t = 0`, at `t = 1/2`, and at the shared endpoints between
/// subintervals. It cannot detect a rewrite whose component vanishes at all of those
/// points (for degree >= 3 a basis function such as `L_1` does), because the train
/// stores two samples per subinterval and carries no information there; the exact
/// route then reports what the rewritten coefficients say. The route is therefore a
/// statement about a train that is the direct output of this crate's constructors,
/// which is what it is for; a hand-modified train is outside that contract.
///
/// The coarser matrices inherit the finest level's error through the restriction
/// step.
/// # Errors
/// Returns [`crate::error::InterpolativeQttError::InvalidArgument`] when `q` is
/// outside the supported range, when the sites are not binary or the decode
/// matrix cannot be allocated. A mismatched chain, site order or dtype
/// returns [`crate::InterpolativeQttError::Tree`].
/// # Examples
/// ```
/// use tensor4all_interpolativeqtt::{
///     get_chebyshev_grid, interpolate_single_scale, invert_qtt, InterpolativeQttOptions,
/// };
/// let basis = get_chebyshev_grid(6).unwrap();
/// let context = tensor4all_tensorbackend::CpuExecutionContext::from_backend(
///     tensor4all_tensorbackend::CpuBackend::with_threads(1).unwrap(),
/// );
/// let (tree, sites) = context
///     .with_session(|exec| interpolate_single_scale(exec,
///     |x| (-x * x).exp(),
///     0.0,
///     1.0,
///     5,
///     6,
///     &InterpolativeQttOptions::default().with_tolerance(0.0),
/// )).unwrap().unwrap();
/// let values = invert_qtt::<f64>(&tree, &sites, &basis, 1).unwrap();
/// assert_eq!(values.len(), 4);
/// assert_eq!(values[3].ncols(), basis.len());
/// // Node `c = 0` of the first finest subinterval is the point x = 0.
/// assert!((values[3][[0, 0]] - 1.0).abs() < 1.0e-6);
/// ```
pub fn invert_qtt<T: InterpolativeScalar>(
    tree: &TreeTN<IdxTensor, usize>,
    site_indices: &[DynIndex],
    basis: &LagrangePolynomials,
    q: usize,
) -> Result<Vec<Matrix<T>>> {
    let num_sites = tree.node_count();
    if !(1..num_sites).contains(&q) {
        return Err(invalid_argument(format!(
            "q must satisfy 1 <= q < K={num_sites}, got {q}"
        )));
    }
    if q != 1 {
        return Err(invalid_argument("only q = 1 is currently supported"));
    }
    if site_indices.iter().any(|index| index.dim() != 2) {
        return Err(invalid_argument(
            "invert_qtt currently requires binary site dimensions",
        ));
    }

    let k_out = num_sites - q;
    let cores = tree.chain_cores::<T>(site_indices)?;
    let fine = invert_stage1(&cores, basis)?;
    let (r_left, r_right) = build_restriction(basis)?;

    let mut results = vec![Matrix::zeros(0, 0); k_out];
    results[k_out - 1] = fine;
    for level in (0..k_out - 1).rev() {
        results[level] = apply_stage2(&results[level + 1], &r_left, &r_right)?;
    }
    Ok(results)
}

/// Estimate the local interpolation error on a one-dimensional interval.
/// The function is sampled at the basis nodes, then the interpolant is checked
/// on a denser Chebyshev-Lobatto grid. The return value is a maximum absolute
/// error estimate, the modulus of the difference for a complex function.
/// # Errors
/// Returns [`crate::error::InterpolativeQttError::InvalidArgument`] when an
/// interval endpoint is not finite, when a test-point count overflows `usize`,
/// or when a basis evaluation fails.
/// # Examples
/// ```
/// use tensor4all_interpolativeqtt::{
///     estimate_interpolation_error, get_chebyshev_grid,
/// };
/// let basis = get_chebyshev_grid(6).unwrap();
/// let err = estimate_interpolation_error(|x| x.sin(), 0.0, 1.0, &basis).unwrap();
/// assert!(err >= 0.0);
/// ```
pub fn estimate_interpolation_error<T, F>(
    f: F,
    a: f64,
    b: f64,
    basis: &LagrangePolynomials,
) -> Result<f64>
where
    T: InterpolativeScalar,
    F: Fn(f64) -> T,
{
    let interval = Interval::new(a, b)?;
    estimate_interpolation_error_interval(&f, &interval, basis)
}

fn estimate_interpolation_error_interval<T, F>(
    f: &F,
    interval: &Interval,
    basis: &LagrangePolynomials,
) -> Result<f64>
where
    T: InterpolativeScalar,
    F: Fn(f64) -> T,
{
    let values = eval_interval_1d(f, interval, basis);
    let test_points = dense_test_points(basis.len())?;
    let mut max_error = 0.0_f64;

    for t in test_points {
        let x = interval.start() + interval.length() * t;
        let mut interp_value = T::zero();
        for (alpha, &value) in values.iter().enumerate() {
            interp_value = interp_value + value * T::from_f64(basis.evaluate(alpha, t)?);
        }
        max_error = max_error.max((interp_value - f(x)).abs_val());
    }
    Ok(max_error)
}

/// Estimate the local interpolation error on a multidimensional box.
/// The function is sampled at tensor-product basis nodes, then checked on a
/// denser tensor-product Chebyshev-Lobatto grid.
/// # Errors
/// Returns an error if basis evaluation fails or dimensions overflow.
/// # Examples
/// ```
/// use tensor4all_interpolativeqtt::{
///     estimate_interpolation_error_nd, get_chebyshev_grid,
/// };
/// let basis = get_chebyshev_grid(4).unwrap();
/// let err = estimate_interpolation_error_nd(
///     |x| x[0] + x[1],
///     &[0.0, 0.0],
///     &[1.0, 1.0],
///     &basis,
/// ).unwrap();
/// assert!(err >= 0.0);
/// assert!(err < 1e-10);
/// ```
pub fn estimate_interpolation_error_nd<T, F>(
    f: F,
    lower: &[f64],
    upper: &[f64],
    basis: &LagrangePolynomials,
) -> Result<f64>
where
    T: InterpolativeScalar,
    F: Fn(&[f64]) -> T,
{
    let interval = NInterval::new(lower, upper)?;
    estimate_interpolation_error_ninterval(&f, &interval, basis)
}

fn estimate_interpolation_error_ninterval<T, F>(
    f: &F,
    interval: &NInterval,
    basis: &LagrangePolynomials,
) -> Result<f64>
where
    T: InterpolativeScalar,
    F: Fn(&[f64]) -> T,
{
    let ndims = interval.ndims();
    estimate_interpolation_error_ninterval_vector(
        &|points: ColMajorArrayRef<'_, f64>| points.data().chunks_exact(ndims).map(f).collect(),
        1,
        interval,
        basis,
    )
}

pub(crate) fn estimate_interpolation_error_ninterval_vector<T, F>(
    evaluate: &F,
    num_components: usize,
    interval: &NInterval,
    basis: &LagrangePolynomials,
) -> Result<f64>
where
    T: InterpolativeScalar,
    F: Fn(ColMajorArrayRef<'_, f64>) -> Vec<T>,
{
    let ndims = interval.ndims();
    let basis_len = basis.len();
    let basis_dim = pow_usize(basis_len, ndims)?;
    let node_points = interval_points(interval, basis.grid())?;
    let node_shape = [ndims, basis_dim];
    let node_ref = ColMajorArrayRef::new(&node_points, &node_shape)
        .map_err(|e| invalid_argument(e.to_string()))?;
    let values = eval_batch_vector(evaluate, node_ref, num_components)?;

    let test_points = dense_test_points(basis_len)?;
    let test_dim = pow_usize(test_points.len(), ndims)?;
    let test_coords = interval_points(interval, &test_points)?;
    let test_shape = [ndims, test_dim];
    let test_ref = ColMajorArrayRef::new(&test_coords, &test_shape)
        .map_err(|e| invalid_argument(e.to_string()))?;
    let test_values = eval_batch_vector(evaluate, test_ref, num_components)?;

    let test_dims = vec![test_points.len(); ndims];
    let alpha_dims = vec![basis_len; ndims];
    let mut interp_values = vec![T::zero(); num_components];
    let mut max_error = 0.0_f64;

    for (t_flat, test_index) in MultiIndexIter::new(&test_dims).enumerate() {
        let ts: Vec<_> = test_index.iter().map(|&i| test_points[i]).collect();
        interp_values.fill(T::zero());
        for alpha_index in MultiIndexIter::new(&alpha_dims) {
            let alpha_flat = flatten_index(&alpha_index, basis_len)?;
            let mut basis_value = 1.0;
            for d in 0..ndims {
                basis_value *= basis.evaluate(alpha_index[d], ts[d])?;
            }
            let weight = T::from_f64(basis_value);
            let base = alpha_flat * num_components;
            for m in 0..num_components {
                interp_values[m] = interp_values[m] + values[base + m] * weight;
            }
        }
        let target_base = t_flat * num_components;
        for m in 0..num_components {
            max_error = max_error.max((interp_values[m] - test_values[target_base + m]).abs_val());
        }
    }

    Ok(max_error)
}

pub(crate) fn validate_common(
    lower: &[f64],
    upper: &[f64],
    num_bits: usize,
    polynomial_degree: usize,
    options: &InterpolativeQttOptions,
) -> Result<()> {
    if lower.is_empty() {
        return Err(invalid_argument("domain must have at least one dimension"));
    }
    if lower.len() != upper.len() {
        return Err(invalid_argument(format!(
            "domain shape mismatch: lower has {}, upper has {}",
            lower.len(),
            upper.len()
        )));
    }
    if lower.iter().chain(upper.iter()).any(|x| !x.is_finite()) {
        return Err(invalid_argument("domain bounds must be finite"));
    }
    if num_bits < 2 {
        return Err(invalid_argument("num_bits must be at least 2"));
    }
    if polynomial_degree == 0 {
        return Err(invalid_argument("polynomial_degree must be at least 1"));
    }
    validate_options(options)
}

pub(crate) fn validate_num_components(num_components: usize) -> Result<()> {
    if num_components == 0 {
        return Err(invalid_argument("num_components must be at least 1"));
    }
    Ok(())
}

fn validate_options(options: &InterpolativeQttOptions) -> Result<()> {
    if !options.tolerance.is_finite() || options.tolerance < 0.0 {
        return Err(invalid_argument(
            "compression tolerance must be finite and non-negative",
        ));
    }
    if options.max_bond_dim == Some(0) {
        return Err(invalid_argument("max_bond_dim must be at least 1"));
    }
    Ok(())
}

pub(crate) fn validate_points(points: &[Vec<f64>], ndims: usize, name: &str) -> Result<()> {
    for point in points {
        if point.len() != ndims {
            return Err(invalid_argument(format!(
                "{name} shape mismatch: expected {ndims}, got {}",
                point.len()
            )));
        }
        if point.iter().any(|x| !x.is_finite()) {
            return Err(invalid_argument(format!(
                "{name} coordinates must be finite"
            )));
        }
    }
    Ok(())
}

pub(crate) fn site_dim(ndims: usize) -> Result<usize> {
    1usize
        .checked_shl(ndims as u32)
        .ok_or_else(|| invalid_argument("fused site dimension overflows usize"))
}

pub(crate) fn pow_usize(base: usize, exp: usize) -> Result<usize> {
    let mut result = 1usize;
    for _ in 0..exp {
        result = result
            .checked_mul(base)
            .ok_or_else(|| invalid_argument("dimension product overflows usize"))?;
    }
    Ok(result)
}

pub(crate) fn checked_dim_add(lhs: usize, rhs: usize, description: &str) -> Result<usize> {
    lhs.checked_add(rhs)
        .ok_or_else(|| invalid_argument(format!("{description} overflows usize")))
}

pub(crate) fn checked_dim_mul(lhs: usize, rhs: usize, description: &str) -> Result<usize> {
    lhs.checked_mul(rhs)
        .ok_or_else(|| invalid_argument(format!("{description} overflows usize")))
}

pub(crate) fn flatten_index(index: &[usize], base: usize) -> Result<usize> {
    let mut flat = 0usize;
    let mut stride = 1usize;
    for &value in index {
        let term = value
            .checked_mul(stride)
            .ok_or_else(|| invalid_argument("flat index offset overflows usize"))?;
        flat = flat
            .checked_add(term)
            .ok_or_else(|| invalid_argument("flat index offset overflows usize"))?;
        stride = stride
            .checked_mul(base)
            .ok_or_else(|| invalid_argument("flat index stride overflows usize"))?;
    }
    Ok(flat)
}

fn decode_index(mut flat: usize, base: usize, ndims: usize) -> Vec<usize> {
    let mut index = Vec::with_capacity(ndims);
    for _ in 0..ndims {
        index.push(flat % base);
        flat /= base;
    }
    index
}

pub(crate) fn eval_batch_vector<T, F>(
    evaluate: &F,
    points: ColMajorArrayRef<'_, f64>,
    num_components: usize,
) -> Result<Vec<T>>
where
    T: InterpolativeScalar,
    F: Fn(ColMajorArrayRef<'_, f64>) -> Vec<T>,
{
    let expected = checked_dim_mul(num_components, points.shape()[1], "batch value count")?;
    let values = evaluate(points);
    if values.len() != expected {
        return Err(InterpolativeQttError::BatchLength {
            expected,
            actual: values.len(),
        });
    }
    Ok(values)
}

/// Reject NaN and infinite function values.
///
/// The real and imaginary parts are tested separately: the modulus of a finite
/// complex number can overflow.
pub(crate) fn require_finite<T: InterpolativeScalar>(values: &[T]) -> Result<()> {
    let is_finite = |value: &T| {
        let (re, im) = value.widened_parts();
        re.is_finite() && im.is_finite()
    };
    if values.iter().all(is_finite) {
        Ok(())
    } else {
        Err(InterpolativeQttError::NonFinite)
    }
}

pub(crate) fn left_core_nd_vector<T, F>(
    evaluate: &F,
    num_components: usize,
    lower: &[f64],
    upper: &[f64],
    basis: &LagrangePolynomials,
    site_dim: usize,
    basis_dim: usize,
) -> Result<ColMajorArray<T>>
where
    T: InterpolativeScalar,
    F: Fn(ColMajorArrayRef<'_, f64>) -> Vec<T>,
{
    let ndims = lower.len();
    let basis_len = basis.len();
    let fused_site_dim = checked_dim_mul(num_components, site_dim, "fused site dimension")?;
    let point_count = checked_dim_mul(site_dim, basis_dim, "sample point count")?;
    let coord_len = point_count
        .checked_mul(ndims)
        .filter(|&len| len <= isize::MAX as usize / std::mem::size_of::<f64>())
        .ok_or_else(|| invalid_argument("sample coordinate byte count overflows"))?;
    let mut points = Vec::new();
    points
        .try_reserve_exact(coord_len)
        .map_err(|err| invalid_argument(format!("cannot allocate sample points: {err}")))?;
    for beta_flat in 0..basis_dim {
        let betas = decode_index(beta_flat, basis_len, ndims);
        for site in 0..site_dim {
            let sigmas = decode_index(site, 2, ndims);
            for d in 0..ndims {
                let local = (sigmas[d] as f64 + basis.grid()[betas[d]]) / 2.0;
                points.push(lower[d] + (upper[d] - lower[d]) * local);
            }
        }
    }
    let shape = [ndims, point_count];
    let points_ref =
        ColMajorArrayRef::new(&points, &shape).map_err(|e| invalid_argument(e.to_string()))?;
    let values = eval_batch_vector(evaluate, points_ref, num_components)?;
    require_finite(&values)?;
    Ok(ColMajorArray::new(
        values,
        vec![1, fused_site_dim, basis_dim],
    )?)
}

pub(crate) fn right_core_1d(basis: &LagrangePolynomials) -> Result<ColMajorArray<f64>> {
    let dims = [basis.len(), 2, 1];
    let mut data = core_buffer(dims)?;
    for sigma in 0..2 {
        for alpha in 0..basis.len() {
            data.push(basis.evaluate(alpha, sigma as f64 / 2.0)?);
        }
    }
    Ok(ColMajorArray::new(data, dims.to_vec())?)
}

/// Fused center core `[(p+1)^D, 2^D, (p+1)^D]` of `ndims` equal axes.
pub(crate) fn center_core(basis: &LagrangePolynomials, ndims: usize) -> Result<ColMajorArray<f64>> {
    direct_product_core_tensors(&vec![interpolation_tensor(basis)?; ndims])
}

/// Fused last core `[(p+1)^D, 2^D, 1]` of `ndims` equal axes.
pub(crate) fn right_core(basis: &LagrangePolynomials, ndims: usize) -> Result<ColMajorArray<f64>> {
    direct_product_core_tensors(&vec![right_core_1d(basis)?; ndims])
}

pub(crate) fn compress_train_impl<T: InterpolativeScalar>(
    exec: &mut dyn ExecutionEngine,
    cores: Vec<ColMajorArray<T>>,
    options: &InterpolativeQttOptions,
    external_index: Option<&DynIndex>,
    site_dim: usize,
) -> Result<InterpolativeQtt> {
    let (mut tree, mut sites) = TreeTN::from_chain_cores(cores)?;
    if options.tolerance != 0.0 || options.max_bond_dim.is_some() {
        tree = tree.compress_chain_on_session(
            options.tolerance,
            options.max_bond_dim,
            &mut Session::new(exec),
        )?;
    }
    if let Some(ext) = external_index {
        unfuse_external_index::<T>(&mut tree, &mut sites, ext, site_dim)?;
    }
    Ok((tree, sites))
}

fn eval_interval_1d<T, F>(f: &F, interval: &Interval, basis: &LagrangePolynomials) -> Vec<T>
where
    T: InterpolativeScalar,
    F: Fn(f64) -> T,
{
    basis
        .grid()
        .iter()
        .map(|&t| f(interval.start() + interval.length() * t))
        .collect()
}

/// One batch of sample points requested by [`build_refined_cores`].
///
/// The kind is explicit so a sampler never has to infer the geometry of a
/// batch from its points.
#[derive(Debug, Clone, Copy)]
pub(crate) enum SampleBatch<'a> {
    /// The tensor-product Chebyshev nodes of `interval`, flattened column-major
    /// over the per-axis basis index (axis zero fastest).
    Nodes {
        // Only test samplers check which interval they are asked for.
        #[cfg_attr(not(test), allow(dead_code))]
        interval: &'a NInterval,
        points: ColMajorArrayRef<'a, f64>,
    },
    /// Exact grid points of the last core; they carry no polynomial structure.
    Grid { points: ColMajorArrayRef<'a, f64> },
}

impl<'a> SampleBatch<'a> {
    /// The points of this batch, whatever its kind.
    pub(crate) fn points(&self) -> ColMajorArrayRef<'a, f64> {
        match *self {
            Self::Nodes { points, .. } | Self::Grid { points } => points,
        }
    }
}

fn eval_interval_batched_vector<T, F>(
    f: &mut F,
    num_components: usize,
    interval: &NInterval,
    basis: &LagrangePolynomials,
    basis_dim: usize,
) -> Result<Vec<T>>
where
    T: InterpolativeScalar,
    F: FnMut(SampleBatch<'_>) -> Result<Vec<T>>,
{
    let ndims = interval.ndims();
    let points = interval_points(interval, basis.grid())?;
    let shape = [ndims, basis_dim];
    let points =
        ColMajorArrayRef::new(&points, &shape).map_err(|e| invalid_argument(e.to_string()))?;
    let values = f(SampleBatch::Nodes { interval, points })?;
    let expected = checked_dim_mul(num_components, basis_dim, "node sample batch length")?;
    if values.len() != expected {
        return Err(InterpolativeQttError::BatchLength {
            expected,
            actual: values.len(),
        });
    }
    Ok(values)
}

/// Coordinates `[D, n]` of a tensor-product grid, axis zero fastest.
/// The single coordinate buffer is shared by pointwise and batched sampling.
pub(crate) fn interval_points(interval: &NInterval, grid: &[f64]) -> Result<Vec<f64>> {
    let ndims = interval.ndims();
    let count = pow_usize(grid.len(), ndims)?;
    let len = count
        .checked_mul(ndims)
        .filter(|&len| len <= isize::MAX as usize / std::mem::size_of::<f64>())
        .ok_or_else(|| invalid_argument("sample coordinate byte count overflows"))?;
    let lengths = interval.lengths();
    let mut points = Vec::with_capacity(len);
    let mut index = vec![0; ndims];
    for _ in 0..count {
        for d in 0..ndims {
            points.push(interval.start()[d] + lengths[d] * grid[index[d]]);
        }
        for i in &mut index {
            *i += 1;
            if *i < grid.len() {
                break;
            }
            *i = 0;
        }
    }
    Ok(points)
}

// The multiscale assembly is shared by the pointwise constructors and the
// fallible batched patch driver. Sampling and execution ownership stay outside it;
// every request names its batch kind (`SampleBatch`), so the sampler never
// reconstructs a box from the points it receives.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn build_refined_cores<T, F, S>(
    f: &mut F,
    domain: &NInterval,
    num_bits: usize,
    basis: &LagrangePolynomials,
    is_safe: S,
) -> Result<Vec<ColMajorArray<T>>>
where
    T: InterpolativeScalar,
    F: FnMut(SampleBatch<'_>) -> Result<Vec<T>>,
    S: Fn(&NInterval, usize) -> bool,
{
    build_refined_cores_vector(f, 1, domain, num_bits, basis, is_safe)
}

pub(crate) fn build_refined_cores_vector<T, F, S>(
    f: &mut F,
    num_components: usize,
    domain: &NInterval,
    num_bits: usize,
    basis: &LagrangePolynomials,
    is_safe: S,
) -> Result<Vec<ColMajorArray<T>>>
where
    T: InterpolativeScalar,
    F: FnMut(SampleBatch<'_>) -> Result<Vec<T>>,
    S: Fn(&NInterval, usize) -> bool,
{
    validate_num_components(num_components)?;
    let ndims = domain.ndims();
    let site_dim = site_dim(ndims)?;
    let fused_site_dim = checked_dim_mul(
        num_components,
        site_dim,
        "first refined core fused site dimension",
    )?;
    let basis_len = basis.len();
    let basis_dim = pow_usize(basis_len, ndims)?;
    let center = center_core(basis, ndims)?;
    let mut cores = Vec::with_capacity(num_bits);

    let mut intervals = Vec::new();
    let mut first_unsafe = Vec::new();
    let mut first_safe_values = Vec::new();
    for (site, interval) in domain.split()?.into_iter().enumerate() {
        if is_safe(&interval, 0) {
            let values =
                eval_interval_batched_vector(f, num_components, &interval, basis, basis_dim)?;
            first_safe_values.push((site, values));
        } else {
            let next = first_unsafe.len();
            first_unsafe.push((site, next));
            intervals.push(interval);
        }
    }

    let first_unsafe_channels = checked_dim_mul(
        first_unsafe.len(),
        num_components,
        "first refined core unsafe channels",
    )?;
    let first_right_dim = checked_dim_add(
        basis_dim,
        first_unsafe_channels,
        "first refined core right dimension",
    )?;
    let mut first = core_from_fn([1, fused_site_dim, first_right_dim], |_| T::zero())?;
    for (site, values) in first_safe_values {
        for beta in 0..basis_dim {
            let base = beta * num_components;
            for m in 0..num_components {
                set_core(
                    &mut first,
                    0,
                    m + num_components * site,
                    beta,
                    values[base + m],
                );
            }
        }
    }
    for (site, next) in first_unsafe {
        let bond_base = basis_dim + next * num_components;
        for m in 0..num_components {
            set_core(
                &mut first,
                0,
                m + num_components * site,
                bond_base + m,
                T::one(),
            );
        }
    }
    cores.push(first);

    for level in 1..num_bits - 1 {
        let mut next_intervals = Vec::new();
        let qell = intervals.len();
        let mut safe_values = Vec::new();
        let mut transitions = Vec::new();

        for (interval_index, interval) in intervals.iter().enumerate() {
            for (site, subinterval) in interval.split()?.into_iter().enumerate() {
                if is_safe(&subinterval, level) {
                    let values = eval_interval_batched_vector(
                        f,
                        num_components,
                        &subinterval,
                        basis,
                        basis_dim,
                    )?;
                    safe_values.push((interval_index, site, values));
                } else {
                    let next = next_intervals.len();
                    transitions.push((interval_index, site, next));
                    next_intervals.push(subinterval);
                }
            }
        }

        let left_unsafe_channels =
            checked_dim_mul(qell, num_components, "refined core left unsafe channels")?;
        let right_unsafe_channels = checked_dim_mul(
            next_intervals.len(),
            num_components,
            "refined core right unsafe channels",
        )?;
        let core_left_dim = checked_dim_add(
            basis_dim,
            left_unsafe_channels,
            "refined core left dimension",
        )?;
        let core_right_dim = checked_dim_add(
            basis_dim,
            right_unsafe_channels,
            "refined core right dimension",
        )?;
        let mut core = core_from_fn([core_left_dim, site_dim, core_right_dim], |_| T::zero())?;
        copy_core(&center, &mut core, 0, 0);

        for (interval_index, site, values) in safe_values {
            let left_base = basis_dim + interval_index * num_components;
            for beta in 0..basis_dim {
                let val_base = beta * num_components;
                for m in 0..num_components {
                    set_core(&mut core, left_base + m, site, beta, values[val_base + m]);
                }
            }
        }
        for (interval_index, site, next) in transitions {
            let left_base = basis_dim + interval_index * num_components;
            let right_base = basis_dim + next * num_components;
            for m in 0..num_components {
                set_core(&mut core, left_base + m, site, right_base + m, T::one());
            }
        }

        cores.push(core);
        intervals = next_intervals;
    }

    cores.push(last_core_vector(
        f,
        num_components,
        basis,
        ndims,
        site_dim,
        basis_dim,
        &intervals,
    )?);
    Ok(cores)
}

fn copy_core<T: InterpolativeScalar>(
    source: &ColMajorArray<f64>,
    target: &mut ColMajorArray<T>,
    left_offset: usize,
    right_offset: usize,
) {
    for right in 0..source.shape()[2] {
        for site in 0..source.shape()[1] {
            for left in 0..source.shape()[0] {
                set_core(
                    target,
                    left_offset + left,
                    site,
                    right_offset + right,
                    T::from_f64(core_at(source, left, site, right)),
                );
            }
        }
    }
}

fn last_core_vector<T, F>(
    f: &mut F,
    num_components: usize,
    basis: &LagrangePolynomials,
    ndims: usize,
    site_dim: usize,
    basis_dim: usize,
    intervals: &[NInterval],
) -> Result<ColMajorArray<T>>
where
    T: InterpolativeScalar,
    F: FnMut(SampleBatch<'_>) -> Result<Vec<T>>,
{
    let right = right_core(basis, ndims)?;
    let unsafe_channels =
        checked_dim_mul(intervals.len(), num_components, "last core unsafe channels")?;
    let last_left_dim = checked_dim_add(basis_dim, unsafe_channels, "last core left dimension")?;
    let mut last = core_from_fn([last_left_dim, site_dim, 1], |_| T::zero())?;
    copy_core(&right, &mut last, 0, 0);

    let expected = checked_dim_mul(num_components, site_dim, "last core sample batch length")?;
    for (interval_index, interval) in intervals.iter().enumerate() {
        let pieces = interval.split()?;
        let points: Vec<_> = pieces
            .iter()
            .flat_map(|piece| piece.start().iter().copied())
            .collect();
        let shape = [ndims, site_dim];
        let points =
            ColMajorArrayRef::new(&points, &shape).map_err(|e| invalid_argument(e.to_string()))?;
        let values = f(SampleBatch::Grid { points })?;
        if values.len() != expected {
            return Err(InterpolativeQttError::BatchLength {
                expected,
                actual: values.len(),
            });
        }
        let left_base = basis_dim + interval_index * num_components;
        for site in 0..site_dim {
            let val_base = site * num_components;
            for m in 0..num_components {
                set_core(&mut last, left_base + m, site, 0, values[val_base + m]);
            }
        }
    }

    Ok(last)
}

pub(crate) fn add_singularity_path(
    dangerous_at_level: &mut [Vec<NInterval>],
    domain: &NInterval,
    singularity: &[f64],
) -> Result<()> {
    let mut interval = domain.clone();
    let levels_to_mark = dangerous_at_level.len().saturating_sub(1);
    for dangerous in dangerous_at_level.iter_mut().take(levels_to_mark) {
        if !is_dangerous(&interval, dangerous) {
            dangerous.push(interval.clone());
        }

        let mut next_interval = None;
        for subinterval in interval.split()? {
            if subinterval.contains(singularity) {
                next_interval = Some(subinterval);
                break;
            }
        }
        if let Some(next) = next_interval {
            interval = next;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn detect_dangerous_intervals_vector<T, F>(
    dangerous_at_level: &mut [Vec<NInterval>],
    evaluate: &F,
    num_components: usize,
    interval: &NInterval,
    level: usize,
    max_level: usize,
    basis: &LagrangePolynomials,
    tolerance: f64,
) -> Result<()>
where
    T: InterpolativeScalar,
    F: Fn(ColMajorArrayRef<'_, f64>) -> Vec<T>,
{
    if level > max_level {
        return Ok(());
    }

    let error =
        estimate_interpolation_error_ninterval_vector(evaluate, num_components, interval, basis)?;
    if error > tolerance {
        dangerous_at_level[level].push(interval.clone());
        for subinterval in interval.split()? {
            detect_dangerous_intervals_vector(
                dangerous_at_level,
                evaluate,
                num_components,
                &subinterval,
                level + 1,
                max_level,
                basis,
                tolerance,
            )?;
        }
    }
    Ok(())
}

pub(crate) fn is_dangerous(interval: &NInterval, dangerous_list: &[NInterval]) -> bool {
    dangerous_list.iter().any(|candidate| {
        same_point(candidate.start(), interval.start())
            && same_point(candidate.stop(), interval.stop())
    })
}

fn same_point(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(&left, &right)| (left - right).abs() < 1.0e-14)
}

fn matrix_from_fn<T: InterpolativeScalar>(
    nrows: usize,
    ncols: usize,
    mut f: impl FnMut(usize, usize) -> T,
) -> Result<Matrix<T>> {
    let len = nrows
        .checked_mul(ncols)
        .ok_or_else(|| invalid_argument("matrix shape overflows usize"))?;
    let mut data = Vec::new();
    data.try_reserve_exact(len).map_err(|err| {
        invalid_argument(format!("cannot allocate {nrows}x{ncols} matrix: {err}"))
    })?;
    for col in 0..ncols {
        for row in 0..nrows {
            data.push(f(row, col));
        }
    }
    Matrix::try_from_col_major_vec(nrows, ncols, data)
        .map_err(|err| invalid_argument(err.to_string()))
}

/// The scale at which the train is still the construction's uncompressed form, or
/// `None` when the two-point blend is the answer.
///
/// `Some(scale)` holds when **every** bond sits at the construction's full
/// dimension (`basis.len()`) and the finest core is proportional to
/// `L_alpha(sigma / 2)` with a factor `scale`. Both halves are needed:
///
/// * the bond dimensions are what a truncation lowers, so the all-bond test is the
///   "no bond was truncated" criterion, and it catches an earlier bond that was
///   truncated even if the finest core still looks canonical;
/// * the exact core comparison is what makes the last bond index *name* a basis
///   function, so the per-cell coefficients the parent levels produced can be
///   evaluated at any local node `c`: `scale * sum_alpha coefficient[alpha] *
///   L_alpha(c)` (tensor4all-rs #1175).
///
/// Repeated scaling of the finest core can round differently than applying
/// the combined factor, so a
/// legitimate rescale differs from `scale * L_alpha(sigma / 2)` by an ulp or two.
/// The bound is `1e-14` relative per nonzero entry and an exact zero for a canonical
/// zero, which is far below anything that matters, and the caller validates the
/// decoded value separately ([`finest_level_is_continuous`]), because a deviation in
/// the core meets the parent coefficients and can be amplified there.
///
/// The test is **sufficient, not necessary**: it measures how the train was built,
/// not the rank of the represented function, so a full-rank train of a low-rank
/// function takes the exact route and a compressed train that happens to agree with
/// the exact values does not.
pub(crate) fn finest_level_scale<T: InterpolativeScalar>(
    cores: &[ColMajorArray<T>],
    basis: &LagrangePolynomials,
) -> Result<Option<T>> {
    let Some((last, rest)) = cores.split_last() else {
        return Ok(None);
    };
    if rest.is_empty() || rest.iter().any(|core| core.shape()[2] != basis.len()) {
        return Ok(None);
    }

    let mut expected = Vec::with_capacity(basis.len() * 2);
    let mut anchor = (0_usize, 0.0_f64);
    for alpha in 0..basis.len() {
        for sigma in 0..2 {
            let value = basis.evaluate(alpha, sigma as f64 / 2.0)?;
            if value.abs() > anchor.1 {
                anchor = (alpha * 2 + sigma, value.abs());
            }
            expected.push(value);
        }
    }
    // The anchor is the entry of largest magnitude, so this division is the best
    // conditioned one available.
    let scale = core_at(last, anchor.0 / 2, anchor.0 % 2, 0).div_real(expected[anchor.0]);
    if !scale.abs_val().is_finite() {
        return Ok(None);
    }
    for alpha in 0..basis.len() {
        for sigma in 0..2 {
            let stored = core_at(last, alpha, sigma, 0);
            let canonical = scale * T::from_f64(expected[alpha * 2 + sigma]);
            // Repeated scaling multiplies the
            // core twice and the products do not associate, so a legitimate rescale
            // differs from `scale * L_alpha(sigma / 2)` by an ulp or two. The bound
            // stays far below any deviation that would matter, and a canonical zero
            // has to be an exact zero.
            let tolerance = if canonical.abs_val() == 0.0 {
                0.0
            } else {
                1.0e-14 * canonical.abs_val()
            };
            if (stored - canonical).abs_val() > tolerance {
                return Ok(None);
            }
        }
    }
    Ok(Some(scale))
}

/// Whether the polynomial the exact route reconstructs agrees with the train's own
/// samples where two cells meet.
///
/// The local basis is cardinal at `t = 0` (`L_alpha(0) = delta_{alpha, 0}`), so the
/// train's `t = 0` sample of cell `cell + 1` is `current[cell + 1, 0]`, and the
/// reconstructed `t = 1` value of cell `cell` is the same physical point. A gauge
/// that rescales a coefficient column of an *earlier* core leaves every bond and
/// the finest core canonical — the basis functions that vanish at the sampled points
/// carry no sample — but moves this boundary value, so the check is what rejects it
/// (tensor4all-rs#1175 review).
///
/// The comparison is on the decoded value itself, so it bounds the output error, not
/// the size of an input perturbation. The measured residual for an untouched
/// construction is `0`, which leaves the `1e-12` bound twelve orders of magnitude
/// above it.
///
/// The last cell has no successor to meet, so a perturbation confined to its
/// interior is not detectable: the train stores two samples per cell and does not
/// carry that information at all.
fn finest_level_is_continuous<T: InterpolativeScalar>(
    current: &Matrix<T>,
    basis: &LagrangePolynomials,
) -> Result<bool> {
    let cells = current.nrows();
    if current.ncols() != basis.len() {
        return Ok(false);
    }
    let mut end = Vec::with_capacity(basis.len());
    for alpha in 0..basis.len() {
        end.push(basis.evaluate(alpha, 1.0)?);
    }
    for cell in 0..cells.saturating_sub(1) {
        let mut value = T::zero();
        for alpha in 0..basis.len() {
            value = value + current[[cell, alpha]] * T::from_f64(end[alpha]);
        }
        let next = current[[cell + 1, 0]];
        let tolerance = 1.0e-12 * value.abs_val().max(next.abs_val()).max(1.0);
        if (value - next).abs_val() > tolerance {
            return Ok(false);
        }
    }
    Ok(true)
}

fn invert_stage1<T: InterpolativeScalar>(
    cores: &[ColMajorArray<T>],
    basis: &LagrangePolynomials,
) -> Result<Matrix<T>> {
    let num_sites = cores.len();
    let k_out = num_sites - 1;
    let basis_len = basis.len();
    let last = &cores[num_sites - 1];
    let r_last = last.shape()[0];

    let first = &cores[0];
    let mut current = matrix_from_fn(first.shape()[1], first.shape()[2], |site, right| {
        core_at(first, 0, site, right)
    })?;

    for core in cores.iter().take(k_out).skip(1) {
        let next_rows = current
            .nrows()
            .checked_mul(core.shape()[1])
            .ok_or_else(|| invalid_argument("inverse QTT matrix row count overflows usize"))?;
        let mut next = Matrix::try_zeros(next_rows, core.shape()[2])
            .map_err(|err| invalid_argument(err.to_string()))?;
        for row in 0..current.nrows() {
            for site in 0..core.shape()[1] {
                for right in 0..core.shape()[2] {
                    let mut sum = T::zero();
                    for left in 0..core.shape()[0] {
                        sum = sum + current[[row, left]] * core_at(core, left, site, right);
                    }
                    next[[row * core.shape()[1] + site, right]] = sum;
                }
            }
        }
        current = next;
    }

    // The exact route needs both halves: a construction that was never truncated
    // and a reconstruction that still agrees with the train's own samples.
    let exact_scale = match finest_level_scale(cores, basis)? {
        Some(scale) if finest_level_is_continuous(&current, basis)? => Some(scale),
        _ => None,
    };

    let mut decode =
        Matrix::try_zeros(r_last, basis_len).map_err(|err| invalid_argument(err.to_string()))?;
    for left in 0..r_last {
        for beta in 0..basis_len {
            let c = basis.grid()[beta];
            let value = match exact_scale {
                // Uncompressed: `left` is the local basis index, so evaluate the
                // parent-basis interpolant at the node instead of blending.
                Some(scale) => T::from_f64(basis.evaluate(left, c)?) * scale,
                None => {
                    core_at(last, left, 0, 0) * T::from_f64(1.0 - 2.0 * c)
                        + core_at(last, left, 1, 0) * T::from_f64(2.0 * c)
                }
            };
            decode[[left, beta]] = value;
        }
    }

    if current.ncols() != decode.nrows() {
        return Err(invalid_argument(format!(
            "matrix shape mismatch: {}x{} times {}x{}",
            current.nrows(),
            current.ncols(),
            decode.nrows(),
            decode.ncols()
        )));
    }
    mat_mul(&current, &decode)
        .map_err(|err| invalid_argument(format!("decode multiply failed: {err}")))
}

fn build_restriction(basis: &LagrangePolynomials) -> Result<(Matrix<f64>, Matrix<f64>)> {
    let n = basis.len();
    let mut left = Matrix::zeros(n, n);
    let mut right = Matrix::zeros(n, n);

    for (gamma, &c) in basis.grid().iter().enumerate() {
        if c <= 0.5 {
            for beta in 0..n {
                left[[gamma, beta]] = basis.evaluate(beta, 2.0 * c)?;
            }
        } else {
            for beta in 0..n {
                right[[gamma, beta]] = basis.evaluate(beta, 2.0 * c - 1.0)?;
            }
        }
    }
    Ok((left, right))
}

fn apply_stage2<T: InterpolativeScalar>(
    fine: &Matrix<T>,
    r_left: &Matrix<f64>,
    r_right: &Matrix<f64>,
) -> Result<Matrix<T>> {
    if !fine.nrows().is_multiple_of(2) {
        return Err(invalid_argument("fine matrix row count must be even"));
    }
    let mut coarse = Matrix::zeros(fine.nrows() / 2, fine.ncols());
    for row in 0..coarse.nrows() {
        for gamma in 0..coarse.ncols() {
            let mut value = T::zero();
            for beta in 0..fine.ncols() {
                value = value + T::from_f64(r_left[[gamma, beta]]) * fine[[2 * row, beta]];
                value = value + T::from_f64(r_right[[gamma, beta]]) * fine[[2 * row + 1, beta]];
            }
            coarse[[row, gamma]] = value;
        }
    }
    Ok(coarse)
}

pub(crate) fn dense_test_points(basis_len: usize) -> Result<Vec<f64>> {
    let doubled = basis_len
        .checked_mul(2)
        .ok_or_else(|| invalid_argument("dense test-point count overflows usize"))?;
    let denominator = doubled
        .checked_sub(1)
        .ok_or_else(|| invalid_argument("dense test-point denominator underflows usize"))?
        as f64;
    Ok((0..doubled)
        .map(|i| 0.5 * (1.0 - ((i as f64) * std::f64::consts::PI / denominator).cos()))
        .collect())
}

struct MultiIndexIter {
    dims: Vec<usize>,
    current: Vec<usize>,
    done: bool,
}

impl MultiIndexIter {
    fn new(dims: &[usize]) -> Self {
        Self {
            dims: dims.to_vec(),
            current: vec![0; dims.len()],
            done: dims.contains(&0),
        }
    }
}

impl Iterator for MultiIndexIter {
    type Item = Vec<usize>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }

        let result = self.current.clone();
        for axis in 0..self.dims.len() {
            self.current[axis] += 1;
            if self.current[axis] < self.dims[axis] {
                return Some(result);
            }
            self.current[axis] = 0;
        }
        self.done = true;
        Some(result)
    }
}
