//! Quantics Fourier Transform (QFT) operator
//!
//! This implements the Chen & Lindsey method for efficient QFT in tensor train form.
//! Reference: J. Chen and M. Lindsey, "Direct Interpolative Construction of the
//! Discrete Fourier Transform as a Matrix Product Operator", arXiv:2404.03182.

use crate::error::QuanticsTransformError;
use anyhow::Result;
use num_complex::Complex64;
use std::f64::consts::PI;
use tensor4all_core::{
    compress_chain_lu_observed, compress_chain_lu_on_session_observed, ChainLuOptions,
    ChainSweepStep, ColMajorArray,
};

use crate::layout::quantics_fourier_layout;

pub(crate) mod compression_bound;
#[cfg(feature = "partitioned")]
pub(crate) use compression_bound::{
    certified_fourier_cores_on_session, fourier_axis_product_bound, CompressedFourierErrorBound,
};
#[cfg(test)]
mod dense_reference;
pub(crate) mod error_bound;
#[cfg(feature = "partitioned")]
pub(crate) use error_bound::validate_certified_options;
mod gram;
mod trig_check;

use crate::common::{
    binary_cores_to_operator, checked_allocation_len, try_vec_with_capacity, QuanticsOperator,
};

fn checked_fourier_order(k: usize) -> Result<usize> {
    if k == 0 {
        return Err(anyhow::anyhow!(
            "Fourier Chebyshev order k must be positive"
        ));
    }
    k.checked_add(1)
        .ok_or_else(|| anyhow::anyhow!("Fourier Chebyshev grid size overflows usize for k={k}"))
}

fn checked_tensor4_size(dims: [usize; 4], name: &str) -> Result<usize> {
    checked_allocation_len::<Complex64>(&dims, name)
}

fn checked_fourier_core_size(k: usize) -> Result<(usize, usize)> {
    let count = checked_fourier_order(k)?;
    let total = checked_tensor4_size([count, 2, 2, count], "Fourier core tensor")?;
    Ok((count, total))
}

fn checked_tensor3_size(
    left_dim: usize,
    site_dim: usize,
    right_dim: usize,
    name: &str,
) -> Result<usize> {
    checked_allocation_len::<Complex64>(&[left_dim, site_dim, right_dim], name)
}

pub(crate) fn zero_fourier_core(
    left_dim: usize,
    right_dim: usize,
    name: &str,
) -> Result<ColMajorArray<Complex64>> {
    let total_size = checked_tensor3_size(left_dim, 4, right_dim, name)?;
    let mut data = try_vec_with_capacity::<Complex64>(name, total_size)?;
    data.resize(total_size, Complex64::default());
    Ok(ColMajorArray::new(data, vec![left_dim, 4, right_dim])?)
}

/// Options for Fourier transform construction.
/// Controls the sign convention, compression parameters, and normalization
/// of the quantics Fourier transform MPO.
///
/// | Field | Default | Meaning |
/// |-------|---------|---------|
/// | `sign` | `-1.0` | Exponent sign: `-1.0` forward, `1.0` inverse |
/// | `max_bond_dim` | `None` | Optional cap on each per-axis bond; uncapped ranks are selected by `tolerance` |
/// | `tolerance` | `1e-14` | Relative LU pivot threshold |
/// | `k` | `25` | Chebyshev interpolation order (`k + 1` points) |
/// | `normalize` | `true` | Scale each axis by `1/sqrt(2^r)` |
///
/// Each axis is built from cores with bond dimension `k + 1` and then
/// compressed by rank-revealing LU. The forward sweep applies a fixed
/// `1e-14` relative pivot cutoff and no rank cap. The backward sweep uses
/// `tolerance`; `max_bond_dim` adds an optional per-axis cap. Without a cap,
/// pivot cutoffs select the rank, which cannot exceed the initial `k + 1` bond.
/// `k` sets the interpolation accuracy of the uncompressed construction.
/// Multi-axis products multiply the per-axis bonds at each cut, so their bonds
/// can exceed an individual axis's cap when one is set.
/// # Examples
/// ```
/// use tensor4all_quanticstransform::FourierOptions;
/// // Forward transform (default): sign = -1
/// let fwd = FourierOptions::forward();
/// assert_eq!(fwd.sign, -1.0);
/// assert!(fwd.normalize);
/// assert_eq!(fwd.max_bond_dim, None);
/// // Inverse transform: sign = +1
/// let inv = FourierOptions::inverse();
/// assert_eq!(inv.sign, 1.0);
/// // Custom options
/// let opts = FourierOptions {
///     max_bond_dim: Some(20),
///     tolerance: 1e-12,
///     ..FourierOptions::forward()
/// };
/// assert_eq!(opts.max_bond_dim, Some(20));
/// ```
#[derive(Clone, Debug)]
pub struct FourierOptions {
    /// Sign in the exponent: -1.0 (forward) or 1.0 (inverse)
    pub sign: f64,
    /// Optional positive cap on each per-axis bond after compression. `None`
    /// lets the pivot cutoffs select the rank, bounded by the initial `k + 1`
    /// core bond; set a cap when an explicit per-axis rank limit is required.
    pub max_bond_dim: Option<usize>,
    /// Finite nonnegative LU pivot threshold for the backward sweep, relative
    /// to the largest pivot of each bond. Zero selects the `1e-14` cutoff.
    pub tolerance: f64,
    /// Positive Chebyshev interpolation order, giving `k + 1` points.
    pub k: usize,
    /// Whether to scale each axis transform by `1/sqrt(2^r)`.
    pub normalize: bool,
}

impl Default for FourierOptions {
    fn default() -> Self {
        Self {
            sign: -1.0,
            max_bond_dim: None,
            tolerance: 1e-14,
            k: 25,
            normalize: true,
        }
    }
}

impl FourierOptions {
    pub(crate) fn validate(&self) -> std::result::Result<(), QuanticsTransformError> {
        if self.sign != -1.0 && self.sign != 1.0 {
            return Err(QuanticsTransformError::InvalidConfiguration {
                message: "sign must be exactly -1.0 or 1.0".to_string(),
            });
        }
        if !self.tolerance.is_finite() || self.tolerance < 0.0 {
            return Err(QuanticsTransformError::InvalidConfiguration {
                message: "tolerance must be finite and nonnegative".to_string(),
            });
        }
        if self.max_bond_dim == Some(0) {
            return Err(QuanticsTransformError::InvalidConfiguration {
                message: "max_bond_dim must be positive when specified".to_string(),
            });
        }
        if self.k == 0 {
            return Err(QuanticsTransformError::InvalidConfiguration {
                message: "k must be positive".to_string(),
            });
        }
        Ok(())
    }

    /// Create options for forward Fourier transform.
    pub fn forward() -> Self {
        Self::default()
    }

    /// Create options for inverse Fourier transform.
    pub fn inverse() -> Self {
        Self {
            sign: 1.0,
            ..Self::default()
        }
    }
}

/// Convenience wrapper for forward/backward Fourier transform.
/// Caches compressed forward cores for [`FTCore::forward()`]. Each call to
/// [`FTCore::backward()`] constructs and compresses the inverse cores.
/// # Examples
/// ```
/// use tensor4all_quanticstransform::{FTCore, FourierOptions};
/// let ft = FTCore::new(4, FourierOptions::default()).unwrap();
/// assert_eq!(ft.r(), 4);
/// let fwd_op = ft.forward().unwrap();
/// assert_eq!(fwd_op.mpo().node_count(), 4);
/// let bwd_op = ft.backward().unwrap();
/// assert_eq!(bwd_op.mpo().node_count(), 4);
/// ```
#[derive(Clone)]
pub struct FTCore {
    forward_cores: Vec<ColMajorArray<Complex64>>,
    r: usize,
    options: FourierOptions,
}

impl FTCore {
    /// Create a new FTCore for r bits.
    ///
    /// # Errors
    ///
    /// Returns [`QuanticsTransformError::InvalidConfiguration`] for invalid
    /// Fourier options or site counts. It also returns an error when a
    /// dimension overflows.
    ///
    pub fn new(
        r: usize,
        options: FourierOptions,
    ) -> std::result::Result<Self, QuanticsTransformError> {
        options.validate()?;
        let forward_options = FourierOptions {
            sign: -1.0,
            ..options.clone()
        };
        let forward_cores = fourier_cores(r, &forward_options)?;
        Ok(Self {
            forward_cores,
            r,
            options,
        })
    }

    /// Get the forward Fourier transform operator.
    ///
    /// # Errors
    /// Returns [`QuanticsTransformError::Operation`] when the cached cores
    /// cannot be assembled into a linear operator.
    pub fn forward(&self) -> std::result::Result<QuanticsOperator, QuanticsTransformError> {
        binary_cores_to_operator(&self.forward_cores, &quantics_fourier_layout(self.r))
    }

    /// Get the backward (inverse) Fourier transform operator.
    ///
    /// # Errors
    ///
    /// Returns [`QuanticsTransformError::Operation`] when Fourier core
    /// construction or operator assembly fails.
    ///
    pub fn backward(&self) -> std::result::Result<QuanticsOperator, QuanticsTransformError> {
        let inverse_options = FourierOptions {
            sign: 1.0,
            normalize: self.options.normalize,
            ..self.options.clone()
        };
        binary_cores_to_operator(
            &fourier_cores(self.r, &inverse_options)?,
            &quantics_fourier_layout(self.r),
        )
    }

    /// Get the number of bits.
    pub fn r(&self) -> usize {
        self.r
    }
}

/// Create a Quantics Fourier Transform operator.
/// This implements the Chen & Lindsey construction of the DFT as a matrix product operator.
/// The resulting operator transforms a quantics tensor train representing a function
/// to its Fourier transform in quantics tensor train form.
/// # Index ordering
/// Before the Fourier transform, the leftmost index corresponds to the most significant
/// bit (largest length scale). After transformation, the leftmost index corresponds to
/// the least significant bit (smallest length scale) - this allows for a small bond
/// dimension construction. [`quantics_fourier_layout`](crate::quantics_fourier_layout)
/// returns the input and output bit of every node.
/// # Arguments
/// * `r` - Number of bits
/// * `options` - Fourier transform options
/// # Returns
/// LinearOperator representing the QFT
/// # Errors
///
/// Returns [`QuanticsTransformError::InvalidConfiguration`] for invalid
/// Fourier options or site counts. It also returns an error when operator
/// construction or allocation overflows.
///
/// # Examples
/// ```
/// use tensor4all_quanticstransform::{quantics_fourier_operator, FourierOptions};
/// // Create a forward QFT operator for 4-bit quantics representation
/// let op = quantics_fourier_operator(4, FourierOptions::forward()).unwrap();
/// // The operator has one MPO tensor per bit
/// assert_eq!(op.mpo().node_count(), 4);
/// ```
pub fn quantics_fourier_operator(
    r: usize,
    options: FourierOptions,
) -> std::result::Result<QuanticsOperator, QuanticsTransformError> {
    binary_cores_to_operator(&fourier_cores(r, &options)?, &quantics_fourier_layout(r))
}

#[cfg(feature = "partitioned")]
pub(crate) fn quantics_fourier_operator_on_session(
    r: usize,
    options: FourierOptions,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
) -> std::result::Result<QuanticsOperator, QuanticsTransformError> {
    binary_cores_to_operator(
        &fourier_cores_on_session(r, &options, session)?,
        &quantics_fourier_layout(r),
    )
}

pub(crate) fn fourier_cores(
    r: usize,
    options: &FourierOptions,
) -> std::result::Result<Vec<ColMajorArray<Complex64>>, QuanticsTransformError> {
    fourier_cores_with(r, options, None)
}

#[cfg(feature = "partitioned")]
pub(crate) fn fourier_cores_on_session(
    r: usize,
    options: &FourierOptions,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
) -> std::result::Result<Vec<ColMajorArray<Complex64>>, QuanticsTransformError> {
    fourier_cores_with(r, options, Some(session))
}

/// The normalized Chen–Lindsey cores of bond `k + 1`, without the LU
/// compression that [`quantics_fourier_operator`] applies.
///
/// [`error_bound::uncompressed_fourier_error_bound`] certifies the operator
/// these cores represent; it does not apply to the compressed cores.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "only tests compare the uncompressed operator with its bound (#1777)"
    )
)]
pub(crate) fn uncompressed_fourier_cores(
    r: usize,
    options: &FourierOptions,
) -> std::result::Result<Vec<ColMajorArray<Complex64>>, QuanticsTransformError> {
    let mut cores = raw_fourier_cores(r, options)?;
    if options.normalize {
        normalize_fourier_cores(&mut cores);
    }
    Ok(cores)
}

/// Validated, unnormalized and uncompressed Chen–Lindsey cores.
pub(crate) fn raw_fourier_cores(
    r: usize,
    options: &FourierOptions,
) -> std::result::Result<Vec<ColMajorArray<Complex64>>, QuanticsTransformError> {
    options.validate()?;
    if r < 2 {
        return Err(QuanticsTransformError::InvalidConfiguration {
            message: format!("Number of sites must be at least 2, got {r}"),
        });
    }

    let (count, _) = checked_fourier_core_size(options.k)?;
    let mut cores = try_vec_with_capacity("Fourier MPO site list", r)?;
    let (grid, bary_weights) = chebyshev_grid(options.k)?;
    let bulk = build_dft_core_tensor(&grid, &bary_weights, options.sign)?;

    cores.push(first_fourier_core(&bulk)?);
    let last = last_fourier_core(&bulk)?;
    for _ in 2..r - 1 {
        let mut data = try_vec_with_capacity("Fourier middle tensor", bulk.len())?;
        data.extend_from_slice(bulk.data());
        cores.push(ColMajorArray::new(data, vec![count, 4, count]).map_err(anyhow::Error::from)?);
    }
    if r > 2 {
        cores.push(bulk);
    }
    cores.push(last);
    Ok(cores)
}

/// The first core: the bulk core with its leading `alpha` summed.
fn first_fourier_core(bulk: &ColMajorArray<Complex64>) -> Result<ColMajorArray<Complex64>> {
    let count = bulk.shape()[0];
    let mut first = zero_fourier_core(1, count, "Fourier first tensor")?;
    for (sum, values) in first
        .data_mut()
        .iter_mut()
        .zip(bulk.data().chunks_exact(count))
    {
        *sum = values.iter().copied().sum();
    }
    Ok(first)
}

/// The last core: the bulk core with its trailing `beta` fixed to zero.
fn last_fourier_core(bulk: &ColMajorArray<Complex64>) -> Result<ColMajorArray<Complex64>> {
    let count = bulk.shape()[0];
    let mut last = zero_fourier_core(count, 1, "Fourier last tensor")?;
    last.data_mut().copy_from_slice(&bulk.data()[..count * 4]);
    Ok(last)
}

/// The per-core normalization factor `fl(1 / fl(sqrt 2))`.
pub(crate) fn fourier_normalization_factor() -> f64 {
    1.0 / 2.0_f64.sqrt()
}

/// Scale every core by [`fourier_normalization_factor`], entry by entry.
fn normalize_fourier_cores(cores: &mut [ColMajorArray<Complex64>]) {
    let factor = Complex64::new(fourier_normalization_factor(), 0.0);
    for core in cores {
        for value in core.data_mut() {
            *value *= factor;
        }
    }
}

fn fourier_cores_with(
    r: usize,
    options: &FourierOptions,
    session: Option<&mut tensor4all_tensorbackend::explicit::Session<'_>>,
) -> std::result::Result<Vec<ColMajorArray<Complex64>>, QuanticsTransformError> {
    let mut cores = raw_fourier_cores(r, options)?;
    compress_fourier_cores(&mut cores, options, session, |_| {})?;
    if options.normalize {
        normalize_fourier_cores(&mut cores);
    }
    Ok(cores)
}

/// Compress raw Fourier cores in place with the two LU sweeps of
/// [`FourierOptions`], reporting every sweep step to `observe`.
///
/// This is the only place the production cores are compressed;
/// [`compression_bound`] observes the same call.
fn compress_fourier_cores(
    cores: &mut [ColMajorArray<Complex64>],
    options: &FourierOptions,
    session: Option<&mut tensor4all_tensorbackend::explicit::Session<'_>>,
    observe: impl FnMut(ChainSweepStep<'_, Complex64>),
) -> std::result::Result<(), QuanticsTransformError> {
    let compression = ChainLuOptions {
        tolerance: options.tolerance,
        max_bond_dim: options.max_bond_dim,
        normalize_error: true,
        ..ChainLuOptions::default()
    };
    match session {
        Some(session) => {
            compress_chain_lu_on_session_observed(session, cores, &compression, observe)
                .map_err(|err| anyhow::Error::new(err).context("Fourier MPO compression failed"))?;
        }
        None => {
            compress_chain_lu_observed(cores, &compression, observe)
                .map_err(|err| anyhow::Error::new(err).context("Fourier MPO compression failed"))?;
        }
    }
    Ok(())
}

/// Get Chebyshev grid points and barycentric weights.
/// Returns (grid, bary_weights) where:
/// - grid[j] = 0.5 * (1 - cos(π*j/K)) for j = 0, ..., K
/// - bary_weights are the barycentric interpolation weights
fn chebyshev_grid(k: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    let count = checked_fourier_order(k)?;
    let mut grid = try_vec_with_capacity::<f64>("Fourier Chebyshev grid", count)?;
    let mut bary_weights = try_vec_with_capacity::<f64>("Fourier barycentric weights", count)?;

    // Compute Chebyshev grid points
    for j in 0..count {
        let x = 0.5 * (1.0 - (PI * j as f64 / k as f64).cos());
        grid.push(x);
    }

    // Compute barycentric weights
    for j in 0..count {
        let mut weight = 1.0;
        for m in 0..count {
            if j != m {
                weight /= grid[j] - grid[m];
            }
        }
        bary_weights.push(weight);
    }

    Ok((grid, bary_weights))
}

/// Evaluate Lagrange polynomial P_alpha(x).
fn lagrange_polynomial(grid: &[f64], bary_weights: &[f64], alpha: usize, x: f64) -> f64 {
    // Check if x is very close to grid[alpha]
    if (x - grid[alpha]).abs() < 1e-14 {
        return 1.0;
    }
    lagrange_formula(
        node_polynomial(grid, x),
        bary_weights[alpha],
        x - grid[alpha],
    )
}

/// The node polynomial `prod_m (x - grid[m])`, multiplied in grid order.
fn node_polynomial(grid: &[f64], x: f64) -> f64 {
    let mut prod = 1.0;
    for &g in grid {
        prod *= x - g;
    }
    prod
}

/// The first-form barycentric value `node_polynomial * weight / (x - grid[alpha])`.
fn lagrange_formula(node_polynomial: f64, weight: f64, offset: f64) -> f64 {
    node_polynomial * weight / offset
}

/// The evaluation point `(sigma + point) / 2` of a core column.
fn core_point(sigma: usize, point: f64) -> f64 {
    (sigma as f64 + point) / 2.0
}

/// The argument `2 pi sign x tau` of a core entry's phase, as rounded.
fn core_phase_argument(sign: f64, x: f64, tau: usize) -> f64 {
    2.0 * PI * sign * x * tau as f64
}

/// The phase factor `exp(2 pi i sign x tau)` of a core entry, from the
/// platform `cos` and `sin`.
fn core_phase(sign: f64, x: f64, tau: usize) -> Complex64 {
    let phase = core_phase_argument(sign, x, tau);
    Complex64::new(phase.cos(), phase.sin())
}

/// One core entry: `P_alpha(x)` times the phase, as a complex product.
fn core_entry(p_alpha: f64, phase: Complex64) -> Complex64 {
    Complex64::new(p_alpha, 0.0) * phase
}

/// Build the Chen–Lindsey core A[alpha, tau, sigma, beta], with
/// the two physical bits fused as 2*tau + sigma (tau is output).
fn build_dft_core_tensor(
    grid: &[f64],
    bary_weights: &[f64],
    sign: f64,
) -> Result<ColMajorArray<Complex64>> {
    if grid.is_empty() || grid.len() != bary_weights.len() {
        anyhow::bail!("Fourier grid and barycentric weights have incompatible lengths");
    }
    let count = grid.len();
    let mut core = zero_fourier_core(count, count, "Fourier core tensor")?;
    for (beta, &point) in grid.iter().enumerate() {
        for tau in 0..2 {
            for sigma in 0..2 {
                let x = core_point(sigma, point);
                let exp_phase = core_phase(sign, x, tau);
                let start = count * (2 * tau + sigma + 4 * beta);
                for (alpha, value) in core.data_mut()[start..start + count].iter_mut().enumerate() {
                    let p_alpha = lagrange_polynomial(grid, bary_weights, alpha, x);
                    *value = core_entry(p_alpha, exp_phase);
                }
            }
        }
    }

    Ok(core)
}

#[cfg(test)]
mod tests;
