//! Vector-valued interpolative QTT constructors with an external index.
//!
//! Each constructor accepts a batch callback returning `M` values per point in
//! column-major `[M, n]` layout (component index fastest) and returns a
//! [`VectorInterpolativeQtt`] whose external [`DynIndex`] of dimension `M`
//! sits in the most significant core (node `0`) with index order
//! `(external_index, site_indices[0], right_bond)`.

use tensor4all_core::{ColMajorArrayRef, DynIndex, IdxTensor, IndexLike};
use tensor4all_tensorbackend::ExecutionEngine;
use tensor4all_treetn::TreeTN;

use crate::basis::{
    angular_local_lagrange, direct_product_core_tensors, get_chebyshev_grid, interpolation_tensor,
};
#[allow(unused_imports)] // referenced by rustdoc links
use crate::error::InterpolativeQttError;
use crate::error::{invalid_argument, Result};
use crate::interpolation::{
    add_singularity_path, build_refined_cores_vector, compress_train_impl,
    detect_dangerous_intervals_vector, eval_batch_vector, is_dangerous, left_core_nd_vector, lift,
    pow_usize, right_core_1d, site_dim, validate_common, validate_num_components, validate_points,
    SampleBatch,
};
use crate::interval::NInterval;
use crate::options::InterpolativeQttOptions;
use crate::InterpolativeScalar;

/// A vector-valued interpolated TreeTN, its external component index, and its
/// ordered quantics site indices.
///
/// Node names are bit levels `0..K`, most significant first. Within each site,
/// the fused quantics digit stores axis zero in the least significant bit.
/// `external_index` has dimension `M` (the number of output components) and
/// sits on node `0` alongside `site_indices[0]`, with tensor index order
/// `(external_index, site_indices[0], right_bond)` (or
/// `(external_index, site_indices[0])` for a single-site train).
///
/// # Examples
///
/// ```
/// use tensor4all_interpolativeqtt::{
///     interpolate_single_scale_vector, InterpolativeQttOptions, VectorInterpolativeQtt,
/// };
/// use tensor4all_tensorbackend::{CpuBackend, CpuExecutionContext};
///
/// let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
/// let qtt: VectorInterpolativeQtt = context.with_session(|exec| {
///     interpolate_single_scale_vector(
///         exec,
///         |xs| xs.iter().flat_map(|&x| [1.0 + x, 2.0 - x]).collect(),
///         2,
///         0.0,
///         1.0,
///         3,
///         2,
///         &InterpolativeQttOptions::default(),
///     )
/// })??;
///
/// let mut all_indices = vec![qtt.external_index.clone()];
/// all_indices.extend(qtt.site_indices.iter().cloned());
/// // Grid point [1, 0, 1] corresponds to x = 5/8 = 0.625.
/// let c0 = qtt.tree.evaluate_point(&all_indices, &[0, 1, 0, 1])?.real();
/// let c1 = qtt.tree.evaluate_point(&all_indices, &[1, 1, 0, 1])?.real();
/// assert!((c0 - 1.625).abs() < 1e-12);
/// assert!((c1 - 1.375).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone)]
pub struct VectorInterpolativeQtt {
    /// Interpolated TreeTN with node names `0..K`, most significant bit first.
    pub tree: TreeTN<IdxTensor, usize>,
    /// External component index of dimension `M` on node `0`.
    pub external_index: DynIndex,
    /// Quantics physical indices in most-significant-first order (`0..K`).
    pub site_indices: Vec<DynIndex>,
}

/// Unfuse node `0`'s `[M * site_dim]` site axis into `[external_index, site0]`
/// on the host without entering any global backend.
///
/// Node `0` keeps exact index order `(external_index, site0, right_bond)` when
/// a right bond is present, or `(external_index, site0)` on a single-node chain.
pub(crate) fn unfuse_external_index<T: InterpolativeScalar>(
    tree: &mut TreeTN<IdxTensor, usize>,
    sites: &mut [DynIndex],
    external_index: &DynIndex,
    site_dim: usize,
) -> Result<()> {
    let fused_site = &sites[0];
    let node0 = tree
        .node_index(&0)
        .ok_or_else(|| invalid_argument("missing node 0 in TreeTN chain"))?;
    let tensor = tree
        .tensor(node0)
        .ok_or_else(|| invalid_argument("missing tensor at node 0 in TreeTN chain"))?;
    let indices = tensor.indices();
    let fused_axis = indices
        .iter()
        .position(|idx| idx == fused_site)
        .ok_or_else(|| invalid_argument("fused site index missing from node 0 tensor"))?;
    let fused_dim = fused_site.dim();
    let (new_indices, data) = match indices.len() {
        1 => {
            let data = tensor
                .with_dense_host_slice::<T, _>(|slice| slice.to_vec())
                .map_err(|err| invalid_argument(err.to_string()))?;
            let site0 = DynIndex::new_dyn(site_dim);
            sites[0] = site0.clone();
            (vec![external_index.clone(), site0], data)
        }
        2 => {
            let bond_axis = 1 - fused_axis;
            let right_bond = indices[bond_axis].clone();
            let bond_dim = right_bond.dim();
            let data = tensor
                .with_dense_host_slice::<T, _>(|slice| {
                    if fused_axis == 0 {
                        slice.to_vec()
                    } else {
                        let mut reordered = Vec::with_capacity(slice.len());
                        for right in 0..bond_dim {
                            for fused in 0..fused_dim {
                                reordered.push(slice[right + bond_dim * fused]);
                            }
                        }
                        reordered
                    }
                })
                .map_err(|err| invalid_argument(err.to_string()))?;
            let site0 = DynIndex::new_dyn(site_dim);
            sites[0] = site0.clone();
            (vec![external_index.clone(), site0, right_bond], data)
        }
        rank => {
            return Err(invalid_argument(format!(
                "unexpected node 0 tensor rank {rank}"
            )));
        }
    };
    let replacement = IdxTensor::from_dense_compact(new_indices, data)
        .map_err(|err| invalid_argument(err.to_string()))?;
    // Splitting and reordering legs keeps node 0 an isometry towards its
    // neighbor, so a center elsewhere stays valid. `replace_tensor` keeps the
    // recorded gauge only for a node of the canonical region.
    let outside = tree.is_canonicalized() && !tree.canonical_region().contains(&0);
    if outside {
        tree.add_to_canonical_region(0)?;
    }
    tree.replace_tensor(node0, replacement)?;
    if outside {
        tree.remove_from_canonical_region(&0);
    }
    Ok(())
}

/// Construct a one-dimensional vector-valued single-scale interpolative QTT.
///
/// `evaluate` receives a slice of `n` coordinates in `[a, b)` and returns
/// `num_components * n` values in column-major `[num_components, n]` order
/// (component index fastest). The external index of dimension `num_components`
/// sits in the most significant core (node `0`) with index order
/// `(external_index, site_indices[0], right_bond)`.
///
/// For `num_components == 1`, every core payload reproduces
/// [`crate::interpolate_single_scale`] bitwise.
///
/// # Errors
///
/// Returns [`InterpolativeQttError::InvalidArgument`] when `num_components == 0`
/// or the domain, `num_bits`, `polynomial_degree`, or `options` are invalid,
/// [`InterpolativeQttError::BatchLength`] when `evaluate` returns the wrong
/// number of values, [`InterpolativeQttError::NonFinite`] when a sampled value is
/// NaN or infinite, and [`InterpolativeQttError::Tree`] when core construction or
/// compression fails.
///
/// # Examples
///
/// ```
/// use tensor4all_interpolativeqtt::{
///     interpolate_single_scale_vector, InterpolativeQttOptions,
/// };
/// use tensor4all_tensorbackend::{CpuBackend, CpuExecutionContext};
///
/// let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
/// let qtt = context.with_session(|exec| {
///     interpolate_single_scale_vector(
///         exec,
///         |xs| xs.iter().flat_map(|&x| [(-x * x).exp(), x * x]).collect(),
///         2,
///         0.0,
///         1.0,
///         4,
///         8,
///         &InterpolativeQttOptions::default(),
///     )
/// })??;
///
/// let mut indices = vec![qtt.external_index.clone()];
/// indices.extend(qtt.site_indices.iter().cloned());
/// let v0 = qtt.tree.evaluate_point(&indices, &[0, 1, 0, 0, 0])?.real();
/// let v1 = qtt.tree.evaluate_point(&indices, &[1, 1, 0, 0, 0])?.real();
/// assert!((v0 - (-0.25_f64).exp()).abs() < 1e-10);
/// assert!((v1 - 0.25).abs() < 1e-10);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[allow(clippy::too_many_arguments)]
pub fn interpolate_single_scale_vector<T, F>(
    exec: &mut dyn ExecutionEngine,
    evaluate: F,
    num_components: usize,
    a: f64,
    b: f64,
    num_bits: usize,
    polynomial_degree: usize,
    options: &InterpolativeQttOptions,
) -> Result<VectorInterpolativeQtt>
where
    T: InterpolativeScalar,
    F: Fn(&[f64]) -> Vec<T>,
{
    interpolate_single_scale_nd_vector(
        exec,
        |points| evaluate(points.data()),
        num_components,
        &[a],
        &[b],
        num_bits,
        polynomial_degree,
        options,
    )
}

/// Construct a fused multidimensional vector-valued single-scale interpolative QTT.
///
/// `evaluate` receives column-major coordinates of shape `[D, n]` and returns
/// `num_components * n` values in column-major `[num_components, n]` order
/// (component index fastest). The external index of dimension `num_components`
/// sits on node `0` with index order `(external_index, site_indices[0], right_bond)`.
///
/// For `num_components == 1`, every core payload reproduces
/// [`crate::interpolate_single_scale_nd`] bitwise.
///
/// # Errors
///
/// Returns [`InterpolativeQttError::InvalidArgument`] when `num_components == 0`
/// or the domain, `num_bits`, `polynomial_degree`, or `options` are invalid,
/// [`InterpolativeQttError::BatchLength`] when `evaluate` returns the wrong
/// number of values, [`InterpolativeQttError::NonFinite`] when a sampled value is
/// NaN or infinite, and [`InterpolativeQttError::Tree`] when core construction or
/// compression fails.
///
/// # Examples
///
/// ```
/// use tensor4all_interpolativeqtt::{
///     interpolate_single_scale_nd_vector, InterpolativeQttOptions,
/// };
/// use tensor4all_tensorbackend::{CpuBackend, CpuExecutionContext};
///
/// let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
/// let qtt = context.with_session(|exec| {
///     interpolate_single_scale_nd_vector(
///         exec,
///         |points| {
///             points
///                 .data()
///                 .chunks_exact(2)
///                 .flat_map(|p| [p[0] + p[1], p[0] - p[1]])
///                 .collect()
///         },
///         2,
///         &[0.0, 0.0],
///         &[1.0, 1.0],
///         3,
///         4,
///         &InterpolativeQttOptions::default(),
///     )
/// })??;
///
/// let mut indices = vec![qtt.external_index.clone()];
/// indices.extend(qtt.site_indices.iter().cloned());
/// // Site digits [1, 2, 0] correspond to (x, y) = (0.5, 0.25).
/// let sum = qtt.tree.evaluate_point(&indices, &[0, 1, 2, 0])?.real();
/// let diff = qtt.tree.evaluate_point(&indices, &[1, 1, 2, 0])?.real();
/// assert!((sum - 0.75).abs() < 1e-10);
/// assert!((diff - 0.25).abs() < 1e-10);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[allow(clippy::too_many_arguments)]
pub fn interpolate_single_scale_nd_vector<T, F>(
    exec: &mut dyn ExecutionEngine,
    evaluate: F,
    num_components: usize,
    lower: &[f64],
    upper: &[f64],
    num_bits: usize,
    polynomial_degree: usize,
    options: &InterpolativeQttOptions,
) -> Result<VectorInterpolativeQtt>
where
    T: InterpolativeScalar,
    F: Fn(ColMajorArrayRef<'_, f64>) -> Vec<T>,
{
    let (tree, external_index, site_indices) = interpolate_single_scale_nd_core(
        exec,
        &evaluate,
        num_components,
        lower,
        upper,
        num_bits,
        polynomial_degree,
        options,
        true,
    )?;
    Ok(VectorInterpolativeQtt {
        tree,
        external_index: external_index.ok_or_else(|| invalid_argument("missing external index"))?,
        site_indices,
    })
}

/// Internal result of the shared scalar/vector QTT builders.
pub(crate) type BuiltQtt = (TreeTN<IdxTensor, usize>, Option<DynIndex>, Vec<DynIndex>);

#[allow(clippy::too_many_arguments)]
pub(crate) fn interpolate_single_scale_nd_core<T, F>(
    exec: &mut dyn ExecutionEngine,
    evaluate: &F,
    num_components: usize,
    lower: &[f64],
    upper: &[f64],
    num_bits: usize,
    polynomial_degree: usize,
    options: &InterpolativeQttOptions,
    attach_external: bool,
) -> Result<BuiltQtt>
where
    T: InterpolativeScalar,
    F: Fn(ColMajorArrayRef<'_, f64>) -> Vec<T>,
{
    validate_common(lower, upper, num_bits, polynomial_degree, options)?;
    validate_num_components(num_components)?;
    let ndims = lower.len();
    let basis = get_chebyshev_grid(polynomial_degree)?;
    let sdim = site_dim(ndims)?;
    let basis_order = polynomial_degree
        .checked_add(1)
        .ok_or_else(|| invalid_argument("polynomial basis order overflows usize"))?;
    let basis_dim = pow_usize(basis_order, ndims)?;
    let mut cores = Vec::with_capacity(num_bits);

    cores.push(left_core_nd_vector(
        evaluate,
        num_components,
        lower,
        upper,
        &basis,
        sdim,
        basis_dim,
    )?);

    let center_1d = interpolation_tensor(&basis)?;
    let center = lift(&direct_product_core_tensors(&vec![center_1d; ndims])?)?;
    for _ in 0..num_bits.saturating_sub(2) {
        cores.push(center.clone());
    }

    let right_1d = right_core_1d(&basis)?;
    cores.push(lift(&direct_product_core_tensors(&vec![right_1d; ndims])?)?);

    let external_index = attach_external.then(|| DynIndex::new_dyn(num_components));
    let (tree, sites) = compress_train_impl(exec, cores, options, external_index.as_ref(), sdim)?;
    Ok((tree, external_index, sites))
}

/// Construct a one-dimensional vector-valued sparse single-scale interpolative QTT.
///
/// `evaluate` receives a slice of `n` coordinates in `[a, b)` and returns
/// `num_components * n` values in column-major `[num_components, n]` order.
/// The external index sits on node `0` with index order
/// `(external_index, site_indices[0], right_bond)`.
///
/// # Errors
///
/// Returns [`InterpolativeQttError::InvalidArgument`] when `num_components == 0`
/// or the domain, `num_bits`, `polynomial_degree`, `window_radius`, or `options`
/// are invalid, [`InterpolativeQttError::BatchLength`] on length mismatch,
/// [`InterpolativeQttError::NonFinite`] when a sampled value is NaN or infinite,
/// and [`InterpolativeQttError::Tree`] on core or compression failure.
///
/// # Examples
///
/// ```
/// use tensor4all_interpolativeqtt::{
///     interpolate_single_scale_sparse_vector, InterpolativeQttOptions,
/// };
/// use tensor4all_tensorbackend::{CpuBackend, CpuExecutionContext};
///
/// let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
/// let qtt = context.with_session(|exec| {
///     interpolate_single_scale_sparse_vector(
///         exec,
///         |xs| xs.iter().flat_map(|&x| [x.cos(), x.sin()]).collect(),
///         2,
///         0.0,
///         1.0,
///         4,
///         8,
///         2,
///         &InterpolativeQttOptions::default(),
///     )
/// })??;
///
/// let mut indices = vec![qtt.external_index.clone()];
/// indices.extend(qtt.site_indices.iter().cloned());
/// assert!((qtt.tree.evaluate_point(&indices, &[0, 0, 0, 0, 0])?.real() - 1.0).abs() < 1e-10);
/// assert!(qtt.tree.evaluate_point(&indices, &[1, 0, 0, 0, 0])?.real().abs() < 1e-10);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[allow(clippy::too_many_arguments)]
pub fn interpolate_single_scale_sparse_vector<T, F>(
    exec: &mut dyn ExecutionEngine,
    evaluate: F,
    num_components: usize,
    a: f64,
    b: f64,
    num_bits: usize,
    polynomial_degree: usize,
    window_radius: usize,
    options: &InterpolativeQttOptions,
) -> Result<VectorInterpolativeQtt>
where
    T: InterpolativeScalar,
    F: Fn(&[f64]) -> Vec<T>,
{
    interpolate_single_scale_sparse_nd_vector(
        exec,
        |points| evaluate(points.data()),
        num_components,
        &[a],
        &[b],
        num_bits,
        polynomial_degree,
        window_radius,
        options,
    )
}

/// Construct a fused multidimensional vector-valued sparse single-scale interpolative QTT.
///
/// `evaluate` receives column-major coordinates of shape `[D, n]` and returns
/// `num_components * n` values in column-major `[num_components, n]` order.
/// The external index sits on node `0` with index order
/// `(external_index, site_indices[0], right_bond)`.
///
/// # Errors
///
/// Returns [`InterpolativeQttError::InvalidArgument`] when `num_components == 0`
/// or the domain, `num_bits`, `polynomial_degree`, `window_radius`, or `options`
/// are invalid, [`InterpolativeQttError::BatchLength`] on length mismatch,
/// [`InterpolativeQttError::NonFinite`] when a sampled value is NaN or infinite,
/// and [`InterpolativeQttError::Tree`] on core or compression failure.
///
/// # Examples
///
/// ```
/// use tensor4all_interpolativeqtt::{
///     interpolate_single_scale_sparse_nd_vector, InterpolativeQttOptions,
/// };
/// use tensor4all_tensorbackend::{CpuBackend, CpuExecutionContext};
///
/// let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
/// let qtt = context.with_session(|exec| {
///     interpolate_single_scale_sparse_nd_vector(
///         exec,
///         |points| {
///             points
///                 .data()
///                 .chunks_exact(2)
///                 .flat_map(|p| [p[0] + p[1], 1.0 + p[0]])
///                 .collect()
///         },
///         2,
///         &[0.0, 0.0],
///         &[1.0, 1.0],
///         3,
///         6,
///         2,
///         &InterpolativeQttOptions::default(),
///     )
/// })??;
///
/// let mut indices = vec![qtt.external_index.clone()];
/// indices.extend(qtt.site_indices.iter().cloned());
/// assert!((qtt.tree.evaluate_point(&indices, &[0, 1, 2, 0])?.real() - 0.75).abs() < 1e-10);
/// assert!((qtt.tree.evaluate_point(&indices, &[1, 1, 2, 0])?.real() - 1.5).abs() < 1e-10);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[allow(clippy::too_many_arguments)]
pub fn interpolate_single_scale_sparse_nd_vector<T, F>(
    exec: &mut dyn ExecutionEngine,
    evaluate: F,
    num_components: usize,
    lower: &[f64],
    upper: &[f64],
    num_bits: usize,
    polynomial_degree: usize,
    window_radius: usize,
    options: &InterpolativeQttOptions,
) -> Result<VectorInterpolativeQtt>
where
    T: InterpolativeScalar,
    F: Fn(ColMajorArrayRef<'_, f64>) -> Vec<T>,
{
    let (tree, external_index, site_indices) = interpolate_single_scale_sparse_nd_core(
        exec,
        &evaluate,
        num_components,
        lower,
        upper,
        num_bits,
        polynomial_degree,
        window_radius,
        options,
        true,
    )?;
    Ok(VectorInterpolativeQtt {
        tree,
        external_index: external_index.ok_or_else(|| invalid_argument("missing external index"))?,
        site_indices,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn interpolate_single_scale_sparse_nd_core<T, F>(
    exec: &mut dyn ExecutionEngine,
    evaluate: &F,
    num_components: usize,
    lower: &[f64],
    upper: &[f64],
    num_bits: usize,
    polynomial_degree: usize,
    window_radius: usize,
    options: &InterpolativeQttOptions,
    attach_external: bool,
) -> Result<BuiltQtt>
where
    T: InterpolativeScalar,
    F: Fn(ColMajorArrayRef<'_, f64>) -> Vec<T>,
{
    validate_common(lower, upper, num_bits, polynomial_degree, options)?;
    validate_num_components(num_components)?;
    let ndims = lower.len();
    let basis = get_chebyshev_grid(polynomial_degree)?;
    let sdim = site_dim(ndims)?;
    let basis_order = polynomial_degree
        .checked_add(1)
        .ok_or_else(|| invalid_argument("polynomial basis order overflows usize"))?;
    let basis_dim = pow_usize(basis_order, ndims)?;
    let mut cores = Vec::with_capacity(num_bits);

    cores.push(left_core_nd_vector(
        evaluate,
        num_components,
        lower,
        upper,
        &basis,
        sdim,
        basis_dim,
    )?);

    let center_1d = angular_local_lagrange(&basis, window_radius)?;
    let center = lift(&direct_product_core_tensors(&vec![center_1d; ndims])?)?;
    for _ in 0..num_bits.saturating_sub(2) {
        cores.push(center.clone());
    }

    let right_1d = right_core_1d(&basis)?;
    cores.push(lift(&direct_product_core_tensors(&vec![right_1d; ndims])?)?);

    let external_index = attach_external.then(|| DynIndex::new_dyn(num_components));
    let (tree, sites) = compress_train_impl(exec, cores, options, external_index.as_ref(), sdim)?;
    Ok((tree, external_index, sites))
}

/// Construct a one-dimensional vector-valued multiscale interpolative QTT.
///
/// `evaluate` receives a slice of `n` coordinates in `[a, b)` and returns
/// `num_components * n` values in column-major `[num_components, n]` order.
/// Intervals containing any point in `cusp_locations` remain refined down to
/// the finest level, and the external index of dimension `num_components` sits
/// on node `0`.
///
/// # Errors
///
/// Returns [`InterpolativeQttError::InvalidArgument`] for invalid inputs,
/// [`InterpolativeQttError::BatchLength`] when `evaluate` returns the wrong
/// number of values, and [`InterpolativeQttError::Tree`] on core or compression
/// failure.
///
/// # Examples
///
/// ```
/// use tensor4all_interpolativeqtt::{
///     interpolate_multi_scale_vector, InterpolativeQttOptions,
/// };
/// use tensor4all_tensorbackend::{CpuBackend, CpuExecutionContext};
///
/// let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
/// let qtt = context.with_session(|exec| {
///     interpolate_multi_scale_vector(
///         exec,
///         |xs| xs.iter().flat_map(|&x| [x.abs(), 1.0 + x]).collect(),
///         2,
///         -1.0,
///         1.0,
///         4,
///         8,
///         &[0.0],
///         &InterpolativeQttOptions::default(),
///     )
/// })??;
///
/// let mut indices = vec![qtt.external_index.clone()];
/// indices.extend(qtt.site_indices.iter().cloned());
/// assert!((qtt.tree.evaluate_point(&indices, &[0, 0, 0, 0, 0])?.real() - 1.0).abs() < 1e-10);
/// assert!(qtt.tree.evaluate_point(&indices, &[1, 0, 0, 0, 0])?.real().abs() < 1e-10);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[allow(clippy::too_many_arguments)]
pub fn interpolate_multi_scale_vector<T, F>(
    exec: &mut dyn ExecutionEngine,
    evaluate: F,
    num_components: usize,
    a: f64,
    b: f64,
    num_bits: usize,
    polynomial_degree: usize,
    cusp_locations: &[f64],
    options: &InterpolativeQttOptions,
) -> Result<VectorInterpolativeQtt>
where
    T: InterpolativeScalar,
    F: Fn(&[f64]) -> Vec<T>,
{
    let cusps: Vec<_> = cusp_locations.iter().map(|&x| vec![x]).collect();
    interpolate_multi_scale_nd_vector(
        exec,
        |points| evaluate(points.data()),
        num_components,
        &[a],
        &[b],
        num_bits,
        polynomial_degree,
        &cusps,
        options,
    )
}

/// Construct a fused multidimensional vector-valued multiscale interpolative QTT.
///
/// `evaluate` receives column-major coordinates of shape `[D, n]` and returns
/// `num_components * n` values in column-major `[num_components, n]` order.
/// Intervals containing any point in `cusp_locations` remain refined down to
/// the finest level, and the external index of dimension `num_components` sits
/// on node `0`.
///
/// # Errors
///
/// Returns [`InterpolativeQttError::InvalidArgument`] for invalid inputs,
/// [`InterpolativeQttError::BatchLength`] when `evaluate` returns the wrong
/// number of values, and [`InterpolativeQttError::Tree`] on core or compression
/// failure.
///
/// # Examples
///
/// ```
/// use tensor4all_interpolativeqtt::{
///     interpolate_multi_scale_nd_vector, InterpolativeQttOptions,
/// };
/// use tensor4all_tensorbackend::{CpuBackend, CpuExecutionContext};
///
/// let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
/// let qtt = context.with_session(|exec| {
///     interpolate_multi_scale_nd_vector(
///         exec,
///         |points| {
///             points
///                 .data()
///                 .chunks_exact(2)
///                 .flat_map(|p| [p[0] * p[1], p[0] + p[1]])
///                 .collect()
///         },
///         2,
///         &[0.0, 0.0],
///         &[1.0, 1.0],
///         3,
///         4,
///         &[vec![0.0, 0.0]],
///         &InterpolativeQttOptions::default(),
///     )
/// })??;
///
/// let mut indices = vec![qtt.external_index.clone()];
/// indices.extend(qtt.site_indices.iter().cloned());
/// assert!((qtt.tree.evaluate_point(&indices, &[0, 1, 2, 0])?.real() - 0.125).abs() < 1e-10);
/// assert!((qtt.tree.evaluate_point(&indices, &[1, 1, 2, 0])?.real() - 0.75).abs() < 1e-10);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[allow(clippy::too_many_arguments)]
pub fn interpolate_multi_scale_nd_vector<T, F>(
    exec: &mut dyn ExecutionEngine,
    evaluate: F,
    num_components: usize,
    lower: &[f64],
    upper: &[f64],
    num_bits: usize,
    polynomial_degree: usize,
    cusp_locations: &[Vec<f64>],
    options: &InterpolativeQttOptions,
) -> Result<VectorInterpolativeQtt>
where
    T: InterpolativeScalar,
    F: Fn(ColMajorArrayRef<'_, f64>) -> Vec<T>,
{
    let (tree, external_index, site_indices) = interpolate_multi_scale_nd_core(
        exec,
        &evaluate,
        num_components,
        lower,
        upper,
        num_bits,
        polynomial_degree,
        cusp_locations,
        options,
        true,
    )?;
    Ok(VectorInterpolativeQtt {
        tree,
        external_index: external_index.ok_or_else(|| invalid_argument("missing external index"))?,
        site_indices,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn interpolate_multi_scale_nd_core<T, F>(
    exec: &mut dyn ExecutionEngine,
    evaluate: &F,
    num_components: usize,
    lower: &[f64],
    upper: &[f64],
    num_bits: usize,
    polynomial_degree: usize,
    cusp_locations: &[Vec<f64>],
    options: &InterpolativeQttOptions,
    attach_external: bool,
) -> Result<BuiltQtt>
where
    T: InterpolativeScalar,
    F: Fn(ColMajorArrayRef<'_, f64>) -> Vec<T>,
{
    validate_common(lower, upper, num_bits, polynomial_degree, options)?;
    validate_num_components(num_components)?;
    validate_points(cusp_locations, lower.len(), "cusp location")?;

    let basis = get_chebyshev_grid(polynomial_degree)?;
    let domain = NInterval::new(lower, upper)?;
    let cusps = cusp_locations.to_vec();
    let sdim = site_dim(lower.len())?;
    let cores = build_refined_cores_vector(
        &mut |batch: SampleBatch<'_>| eval_batch_vector(evaluate, batch.points(), num_components),
        num_components,
        &domain,
        num_bits,
        &basis,
        |interval, _level| !cusps.iter().any(|cusp| interval.contains(cusp)),
    )?;
    let external_index = attach_external.then(|| DynIndex::new_dyn(num_components));
    let (tree, sites) = compress_train_impl(exec, cores, options, external_index.as_ref(), sdim)?;
    Ok((tree, external_index, sites))
}

/// Construct a one-dimensional vector-valued adaptive interpolative QTT.
///
/// `evaluate` receives a slice of `n` coordinates in `[a, b)` and returns
/// `num_components * n` values in column-major `[num_components, n]` order.
/// An interval is refined whenever the maximum absolute interpolation residual
/// across all `num_components` components exceeds `adaptive_tolerance`.
///
/// # Errors
///
/// Returns [`InterpolativeQttError::InvalidArgument`] for invalid inputs,
/// [`InterpolativeQttError::BatchLength`] when `evaluate` returns the wrong
/// number of values, [`InterpolativeQttError::NonFinite`] when no interval needs
/// refinement and the final sampling returns NaN or infinity, and
/// [`InterpolativeQttError::Tree`] on core or compression failure.
///
/// # Examples
///
/// ```
/// use tensor4all_interpolativeqtt::{
///     interpolate_adaptive_vector, InterpolativeQttOptions,
/// };
/// use tensor4all_tensorbackend::{CpuBackend, CpuExecutionContext};
///
/// let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
/// let qtt = context.with_session(|exec| {
///     interpolate_adaptive_vector(
///         exec,
///         |xs| xs.iter().flat_map(|&x| [x.sin(), x.cos()]).collect(),
///         2,
///         0.0,
///         1.0,
///         4,
///         6,
///         1e-8,
///         &[],
///         &InterpolativeQttOptions::default(),
///     )
/// })??;
///
/// let mut indices = vec![qtt.external_index.clone()];
/// indices.extend(qtt.site_indices.iter().cloned());
/// assert!(qtt.tree.evaluate_point(&indices, &[0, 0, 0, 0, 0])?.real().abs() < 1e-10);
/// assert!((qtt.tree.evaluate_point(&indices, &[1, 0, 0, 0, 0])?.real() - 1.0).abs() < 1e-10);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[allow(clippy::too_many_arguments)]
pub fn interpolate_adaptive_vector<T, F>(
    exec: &mut dyn ExecutionEngine,
    evaluate: F,
    num_components: usize,
    a: f64,
    b: f64,
    num_bits: usize,
    polynomial_degree: usize,
    adaptive_tolerance: f64,
    singularities: &[f64],
    options: &InterpolativeQttOptions,
) -> Result<VectorInterpolativeQtt>
where
    T: InterpolativeScalar,
    F: Fn(&[f64]) -> Vec<T>,
{
    let singularities_nd: Vec<_> = singularities.iter().map(|&x| vec![x]).collect();
    interpolate_adaptive_nd_vector(
        exec,
        |points| evaluate(points.data()),
        num_components,
        &[a],
        &[b],
        num_bits,
        polynomial_degree,
        adaptive_tolerance,
        &singularities_nd,
        options,
    )
}

/// Construct a fused multidimensional vector-valued adaptive interpolative QTT.
///
/// `evaluate` receives column-major coordinates of shape `[D, n]` and returns
/// `num_components * n` values in column-major `[num_components, n]` order.
/// A box is refined whenever the maximum absolute interpolation residual over
/// all `num_components` components exceeds `adaptive_tolerance`.
///
/// # Errors
///
/// Returns [`InterpolativeQttError::InvalidArgument`] for invalid inputs,
/// [`InterpolativeQttError::BatchLength`] when `evaluate` returns the wrong
/// number of values, [`InterpolativeQttError::NonFinite`] when no interval needs
/// refinement and the final sampling returns NaN or infinity, and
/// [`InterpolativeQttError::Tree`] on core or compression failure.
///
/// # Examples
///
/// ```
/// use tensor4all_interpolativeqtt::{
///     interpolate_adaptive_nd_vector, InterpolativeQttOptions,
/// };
/// use tensor4all_tensorbackend::{CpuBackend, CpuExecutionContext};
///
/// let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
/// let qtt = context.with_session(|exec| {
///     interpolate_adaptive_nd_vector(
///         exec,
///         |points| {
///             points
///                 .data()
///                 .chunks_exact(2)
///                 .flat_map(|p| [p[0] + p[1], 1.0 + p[0] * p[1]])
///                 .collect()
///         },
///         2,
///         &[0.0, 0.0],
///         &[1.0, 1.0],
///         3,
///         4,
///         1e-8,
///         &[],
///         &InterpolativeQttOptions::default(),
///     )
/// })??;
///
/// let mut indices = vec![qtt.external_index.clone()];
/// indices.extend(qtt.site_indices.iter().cloned());
/// assert!(qtt.tree.evaluate_point(&indices, &[0, 0, 0, 0])?.real().abs() < 1e-10);
/// assert!((qtt.tree.evaluate_point(&indices, &[1, 0, 0, 0])?.real() - 1.0).abs() < 1e-10);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[allow(clippy::too_many_arguments)]
pub fn interpolate_adaptive_nd_vector<T, F>(
    exec: &mut dyn ExecutionEngine,
    evaluate: F,
    num_components: usize,
    lower: &[f64],
    upper: &[f64],
    num_bits: usize,
    polynomial_degree: usize,
    adaptive_tolerance: f64,
    singularities: &[Vec<f64>],
    options: &InterpolativeQttOptions,
) -> Result<VectorInterpolativeQtt>
where
    T: InterpolativeScalar,
    F: Fn(ColMajorArrayRef<'_, f64>) -> Vec<T>,
{
    let (tree, external_index, site_indices) = interpolate_adaptive_nd_core(
        exec,
        &evaluate,
        num_components,
        lower,
        upper,
        num_bits,
        polynomial_degree,
        adaptive_tolerance,
        singularities,
        options,
        true,
    )?;
    Ok(VectorInterpolativeQtt {
        tree,
        external_index: external_index.ok_or_else(|| invalid_argument("missing external index"))?,
        site_indices,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn interpolate_adaptive_nd_core<T, F>(
    exec: &mut dyn ExecutionEngine,
    evaluate: &F,
    num_components: usize,
    lower: &[f64],
    upper: &[f64],
    num_bits: usize,
    polynomial_degree: usize,
    adaptive_tolerance: f64,
    singularities: &[Vec<f64>],
    options: &InterpolativeQttOptions,
    attach_external: bool,
) -> Result<BuiltQtt>
where
    T: InterpolativeScalar,
    F: Fn(ColMajorArrayRef<'_, f64>) -> Vec<T>,
{
    validate_common(lower, upper, num_bits, polynomial_degree, options)?;
    validate_num_components(num_components)?;
    if !adaptive_tolerance.is_finite() || adaptive_tolerance < 0.0 {
        return Err(invalid_argument(
            "adaptive tolerance must be finite and non-negative",
        ));
    }
    validate_points(singularities, lower.len(), "singularity")?;

    let basis = get_chebyshev_grid(polynomial_degree)?;
    let domain = NInterval::new(lower, upper)?;
    let mut dangerous_at_level = vec![Vec::<NInterval>::new(); num_bits];

    for singularity in singularities {
        if domain.contains(singularity) {
            add_singularity_path(&mut dangerous_at_level, &domain, singularity)?;
        }
    }

    for subinterval in domain.split()? {
        detect_dangerous_intervals_vector(
            &mut dangerous_at_level,
            evaluate,
            num_components,
            &subinterval,
            0,
            num_bits - 2,
            &basis,
            adaptive_tolerance,
        )?;
    }

    if dangerous_at_level.iter().all(Vec::is_empty) {
        return interpolate_single_scale_nd_core(
            exec,
            evaluate,
            num_components,
            lower,
            upper,
            num_bits,
            polynomial_degree,
            options,
            attach_external,
        );
    }

    let sdim = site_dim(lower.len())?;
    let cores = build_refined_cores_vector(
        &mut |batch: SampleBatch<'_>| eval_batch_vector(evaluate, batch.points(), num_components),
        num_components,
        &domain,
        num_bits,
        &basis,
        |interval, level| !is_dangerous(interval, &dangerous_at_level[level]),
    )?;
    let external_index = attach_external.then(|| DynIndex::new_dyn(num_components));
    let (tree, sites) = compress_train_impl(exec, cores, options, external_index.as_ref(), sdim)?;
    Ok((tree, external_index, sites))
}
