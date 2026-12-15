//! Native real `f64` Quantics Cosine Transform (QCT) operator.
//!
//! Constructs the periodic symmetric discrete cosine transform
//! `C_{r, m} = cos(2 * pi * r * m / 2^R)` (scaled by `2^{-R/2}` when
//! `normalize = true`) directly as a real `f64` matrix product operator.
//!
//! Raw real cores are derived from the Chen–Lindsey complex QFT cores via the
//! exact `2 x 2` real block ring homomorphism `phi(R + i I) = [[R, -I], [I, R]]`,
//! then compressed in `f64` with rank-revealing LU.

use anyhow::Result;
use num_complex::Complex64;
use tensor4all_core::{compress_chain_lu_observed, ChainLuOptions, ColMajorArray};

use crate::common::{
    binary_cores_to_operator, checked_allocation_len, try_vec_with_capacity, QuanticsOperator,
};
use crate::error::QuanticsTransformError;
use crate::fourier::{fourier_normalization_factor, raw_fourier_cores, FourierOptions};
use crate::layout::quantics_fourier_layout;

fn checked_real_tensor3_size(
    left_dim: usize,
    site_dim: usize,
    right_dim: usize,
    name: &str,
) -> Result<usize> {
    checked_allocation_len::<f64>(&[left_dim, site_dim, right_dim], name)
}

pub(crate) fn zero_cosine_core(
    left_dim: usize,
    right_dim: usize,
    name: &str,
) -> Result<ColMajorArray<f64>> {
    let total_size = checked_real_tensor3_size(left_dim, 4, right_dim, name)?;
    let mut data = try_vec_with_capacity::<f64>(name, total_size)?;
    data.resize(total_size, 0.0);
    Ok(ColMajorArray::new(data, vec![left_dim, 4, right_dim])?)
}

/// Options for periodic symmetric cosine transform construction.
///
/// Controls compression parameters and normalization of the native real `f64`
/// quantics cosine transform MPO. Because `cos(2*pi*r*m / 2^R)` is even, the
/// forward and inverse transforms are identical and no sign option is needed.
///
/// # Mathematical assumptions and error bound
///
/// For a real periodic-even input `f((N - m) mod N) = f(m)` (`N = 2^R`), the
/// discrete Fourier transform reduces identically to its real part, the
/// periodic symmetric cosine transform `C_R = Re(F_R)`. Taking `Re` is
/// justified specifically by this periodic-even real-input assumption and does
/// not apply to arbitrary complex inputs.
///
/// Because `Re(.)` is a contraction in operator 2-norm on real inputs
/// (`||(Re(F̃_R) - Re(F_R)) x||_2 <= ||(F̃_R - F_R) x||_2`), the uncompressed
/// complex Chen–Lindsey interpolation bound transfers without weakening to the
/// uncompressed real block cores `Re(F̃_R)`. Real `f64` rank-revealing LU
/// compression (`tolerance` and optional `max_bond_dim`) then adds the
/// standard second-stage compression tolerance on top.
///
/// | Field | Default | Meaning |
/// |-------|---------|---------|
/// | `max_bond_dim` | `None` | Optional cap on each per-axis bond; uncapped ranks are selected by `tolerance` |
/// | `tolerance` | `1e-14` | Relative LU pivot threshold |
/// | `k` | `25` | Chebyshev interpolation order (`k + 1` points) |
/// | `normalize` | `true` | Scale each axis by `1/sqrt(2^r)` |
///
/// # Examples
/// ```
/// use tensor4all_quanticstransform::CosineOptions;
/// let opts = CosineOptions::default();
/// assert!(opts.normalize);
/// assert_eq!(opts.k, 25);
/// assert_eq!(opts.max_bond_dim, None);
/// ```
#[derive(Clone, Debug)]
pub struct CosineOptions {
    /// Optional positive cap on each per-axis bond after compression. `None`
    /// lets the pivot cutoffs select the rank, bounded by the initial
    /// `2 * (k + 1)` real block core bond.
    pub max_bond_dim: Option<usize>,
    /// Finite nonnegative LU pivot threshold for the backward sweep, relative
    /// to the largest pivot of each bond. Zero selects the `1e-14` cutoff.
    pub tolerance: f64,
    /// Positive Chebyshev interpolation order, giving `k + 1` points.
    pub k: usize,
    /// Whether to scale each axis transform by `1/sqrt(2^r)`.
    pub normalize: bool,
}

impl Default for CosineOptions {
    fn default() -> Self {
        Self {
            max_bond_dim: None,
            tolerance: 1e-14,
            k: 25,
            normalize: true,
        }
    }
}

impl CosineOptions {
    pub(crate) fn validate(&self) -> std::result::Result<(), QuanticsTransformError> {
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

    fn to_fourier_options(&self) -> FourierOptions {
        FourierOptions {
            sign: -1.0,
            max_bond_dim: self.max_bond_dim,
            tolerance: self.tolerance,
            k: self.k,
            normalize: self.normalize,
        }
    }
}

/// Create a native real `f64` Quantics Cosine Transform (QCT) operator.
///
/// Constructs the periodic symmetric discrete cosine transform
/// `C_{r, m} = cos(2 * pi * r * m / 2^R)` (scaled by `2^{-R/2}` when
/// `options.normalize` is `true`) as a real `f64` matrix product operator.
///
/// # Mathematical assumptions and error bound
///
/// On a real periodic-even function `f((N - m) mod N) = f(m)` (`N = 2^R`), the
/// 1D DFT reduces to `Re(F_R f) = C_R f`. That periodic-even real-input
/// assumption is the reason `Re` is taken; the resulting operator does not
/// replace the complex QFT on arbitrary complex or non-even inputs.
///
/// Raw real cores are formed from the Chen–Lindsey complex cores `F̃_R` via the
/// exact `2 x 2` real block ring homomorphism `phi(R + i I) = [[R, -I], [I, R]]`,
/// giving `Re(F̃_R)` identically. Since `||(Re(F̃_R) - Re(F_R)) x||_2 <= ||(F̃_R - F_R) x||_2`
/// for real `x`, the complex Chen–Lindsey operator-norm bound is not weakened
/// by taking `Re(F̃_R)`. Subsequent `f64` rank-revealing LU compression
/// (`options.tolerance`) adds the standard second-stage compression tolerance
/// on top.
///
/// # Index ordering
///
/// Uses the same bit-reversed output ordering as [`crate::quantics_fourier_operator`].
/// [`quantics_fourier_layout`](crate::quantics_fourier_layout) returns the input
/// and output bit of every node.
///
/// # Arguments
/// * `r` - Number of bits (must be at least 2)
/// * `options` - Cosine transform options
///
/// # Returns
/// `LinearOperator` with real `f64` site tensors representing the QCT.
///
/// # Errors
///
/// Returns [`QuanticsTransformError::InvalidConfiguration`] for invalid cosine
/// options or site counts (`r < 2`). It also returns an error when operator
/// construction or allocation overflows.
///
/// # Examples
/// ```
/// use tensor4all_quanticstransform::{quantics_cosine_operator, CosineOptions};
/// let op = quantics_cosine_operator(4, CosineOptions::default())?;
/// assert_eq!(op.mpo().node_count(), 4);
/// # Ok::<(), tensor4all_quanticstransform::QuanticsTransformError>(())
/// ```
pub fn quantics_cosine_operator(
    r: usize,
    options: CosineOptions,
) -> std::result::Result<QuanticsOperator, QuanticsTransformError> {
    binary_cores_to_operator(&cosine_cores(r, &options)?, &quantics_fourier_layout(r))
}

pub(crate) fn cosine_cores(
    r: usize,
    options: &CosineOptions,
) -> std::result::Result<Vec<ColMajorArray<f64>>, QuanticsTransformError> {
    options.validate()?;
    let fourier_opts = options.to_fourier_options();
    let complex_cores = raw_fourier_cores(r, &fourier_opts)?;
    let mut cores = real_part_mpo_cores(&complex_cores)?;
    compress_cosine_cores(&mut cores, options)?;
    if options.normalize {
        normalize_cosine_cores(&mut cores);
    }
    Ok(cores)
}

/// Convert complex MPO cores `W_j = R_j + i I_j` into exact real `f64` MPO
/// cores representing `Re(W_0 W_1 ... W_{r-1})` via the `2 x 2` real block
/// ring homomorphism `phi(R + i I) = [[R, -I], [I, R]]`.
fn real_part_mpo_cores(
    complex_cores: &[ColMajorArray<Complex64>],
) -> std::result::Result<Vec<ColMajorArray<f64>>, QuanticsTransformError> {
    let n = complex_cores.len();
    let mut real_cores = try_vec_with_capacity("Cosine MPO site list", n)?;

    for (j, core) in complex_cores.iter().enumerate() {
        let d_l = core.shape()[0];
        let d_r = core.shape()[2];
        let src = core.data();

        if j == 0 {
            // First core: [R_0, -I_0] of shape [1, 4, 2 * d_r].
            let out_r = d_r
                .checked_mul(2)
                .ok_or_else(|| anyhow::anyhow!("Cosine first core bond dimension overflows"))?;
            let mut out = zero_cosine_core(1, out_r, "Cosine first tensor")?;
            let dst = out.data_mut();
            for r_idx in 0..d_r {
                for s in 0..4 {
                    let z = src[s + 4 * r_idx];
                    dst[s + 4 * r_idx] = z.re;
                    dst[s + 4 * (d_r + r_idx)] = -z.im;
                }
            }
            real_cores.push(out);
        } else if j + 1 == n {
            // Last core: [R_{n-1}; I_{n-1}] of shape [2 * d_l, 4, 1].
            let out_l = d_l
                .checked_mul(2)
                .ok_or_else(|| anyhow::anyhow!("Cosine last core bond dimension overflows"))?;
            let mut out = zero_cosine_core(out_l, 1, "Cosine last tensor")?;
            let dst = out.data_mut();
            for s in 0..4 {
                for l_idx in 0..d_l {
                    let z = src[l_idx + d_l * s];
                    dst[l_idx + out_l * s] = z.re;
                    dst[(d_l + l_idx) + out_l * s] = z.im;
                }
            }
            real_cores.push(out);
        } else {
            // Bulk core: [[R_j, -I_j], [I_j, R_j]] of shape [2 * d_l, 4, 2 * d_r].
            let out_l = d_l
                .checked_mul(2)
                .ok_or_else(|| anyhow::anyhow!("Cosine bulk core left bond overflows"))?;
            let out_r = d_r
                .checked_mul(2)
                .ok_or_else(|| anyhow::anyhow!("Cosine bulk core right bond overflows"))?;
            let mut out = zero_cosine_core(out_l, out_r, "Cosine bulk tensor")?;
            let dst = out.data_mut();
            for r_idx in 0..d_r {
                for s in 0..4 {
                    for l_idx in 0..d_l {
                        let z = src[l_idx + d_l * (s + 4 * r_idx)];
                        dst[l_idx + out_l * (s + 4 * r_idx)] = z.re;
                        dst[l_idx + out_l * (s + 4 * (d_r + r_idx))] = -z.im;
                        dst[(d_l + l_idx) + out_l * (s + 4 * r_idx)] = z.im;
                        dst[(d_l + l_idx) + out_l * (s + 4 * (d_r + r_idx))] = z.re;
                    }
                }
            }
            real_cores.push(out);
        }
    }

    Ok(real_cores)
}

fn normalize_cosine_cores(cores: &mut [ColMajorArray<f64>]) {
    let factor = fourier_normalization_factor();
    for core in cores {
        for value in core.data_mut() {
            *value *= factor;
        }
    }
}

fn compress_cosine_cores(
    cores: &mut [ColMajorArray<f64>],
    options: &CosineOptions,
) -> std::result::Result<(), QuanticsTransformError> {
    let compression = ChainLuOptions {
        tolerance: options.tolerance,
        max_bond_dim: options.max_bond_dim,
        normalize_error: true,
        ..ChainLuOptions::default()
    };
    compress_chain_lu_observed(cores, &compression, |_| {})
        .map_err(|err| anyhow::Error::new(err).context("Cosine MPO compression failed"))?;
    Ok(())
}
