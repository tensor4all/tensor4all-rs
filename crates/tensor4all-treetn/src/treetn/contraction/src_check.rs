//! Optional check of the SRC error from the lost norm (#1872).
//!
//! SRC projects `AX` orthogonally: every factor except the center is the `Q`
//! of a QR, and the center tensor holds the projected product. The result `Y`
//! before the final SVD therefore satisfies `||AX - Y||^2 = ||AX||^2 - ||Y||^2`
//! and `||Y||` is the norm of the center tensor. Neither needs probes, so the
//! check also sees what the stopping test misses.

use std::fmt::Debug;
use std::hash::Hash;

use anyhow::Result;
use tensor4all_core::{IndexLike, TensorLike};

use super::product_norm::Layers;
use super::src_probe::SrcOps;
use super::TreeTN;
use crate::error::{SrcErrorAboveLimit, TreeTNOperationError};

/// Smallest accepted [`SrcErrorCheck::max_relative_error`]: `sqrt(f64::EPSILON)`,
/// about 1.5e-8.
const MIN_RELATIVE_ERROR: f64 = 1.490_116_119_384_765_6e-8;

/// Multiple of the scalar type's machine epsilon for the squared relative loss
/// that counts as roundoff in the two norms: `16 * f64::EPSILON` (about `6e-8`
/// relative error) in double precision and `16 * f32::EPSILON` (about `1.4e-3`
/// relative error) in single precision.
const ROUNDOFF_EPSILONS: f64 = 16.0;

fn roundoff_allowance(single_precision: bool) -> f64 {
    let epsilon = if single_precision {
        f64::from(f32::EPSILON)
    } else {
        f64::EPSILON
    };
    ROUNDOFF_EPSILONS * epsilon
}

/// Check the error of an SRC result from its norm, and fail when it is above a
/// limit.
///
/// SRC projects orthogonally, so its result `Y`, before the final SVD
/// truncation, satisfies `||AX - Y||^2 = ||AX||^2 - ||Y||^2`, where `AX` is the
/// exact product of the two networks. The check compares
/// `||AX - Y|| / ||AX||` with [`Self::max_relative_error`]. It uses no random
/// probes, so it also finds the failures that the stopping test of
/// [`SrcOptions::rtol`](super::SrcOptions::rtol) misses.
///
/// Set it with [`SrcOptions::with_error_check`](super::SrcOptions::with_error_check).
/// It applies to fixed and adaptive rank. An error caused by a small bond cap
/// counts like any other. A result above the limit is not returned: the
/// contraction fails with
/// [`TreeTNOperationError::SrcErrorAboveLimit`](crate::TreeTNOperationError::SrcErrorAboveLimit).
/// SRC does not retry; the caller can, with another seed, a larger `min_rank`
/// or a larger rank.
///
/// # Cost
/// [`SrcImageNorm::Given`] costs one norm of the center tensor.
/// [`SrcImageNorm::Computed`] adds one contraction of the whole network, which
/// can cost more than SRC itself.
///
/// # Limits
/// - Relative errors below about 6e-8 in double precision (about 1.4e-3 when
///   [`SrcImageNorm::Computed`] contracts in single precision) cannot be told
///   from rounding in the two norms and count as zero.
/// - The error of the final SVD truncation is not included.
/// - The check covers one contraction. Over several steps the errors do not
///   simply add up.
///
/// # The error of an accepted result
/// Without a final SVD (the default), the result is canonical at its center,
/// so `result.norm()` is cheap and the caller gets the error as
/// `sqrt(max(0, ||AX||^2 - ||Y||^2))`.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_treetn::contraction::{contract, ContractionOptions, SrcErrorCheck, SrcOptions};
/// use tensor4all_treetn::{TreeTN, TreeTNOperationError};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// // The state 4|00> + 3|11> and an identity operator, which keeps the norm 5.
/// let [s0, s1, t0, t1, bond] = [(); 5].map(|_| DynIndex::new_dyn(2));
/// let link = DynIndex::new_dyn(1);
/// let state = TreeTN::<_, usize>::from_tensors(
///     vec![
///         IdxTensor::from_dense(vec![s0.clone(), bond.clone()], vec![4.0, 0.0, 0.0, 3.0])?,
///         IdxTensor::from_dense(vec![bond, s1.clone()], vec![1.0, 0.0, 0.0, 1.0])?,
///     ],
///     vec![0, 1],
/// )?;
/// let identity = TreeTN::<_, usize>::from_tensors(
///     vec![
///         IdxTensor::from_dense(vec![s0, t0, link.clone()], vec![1.0, 0.0, 0.0, 1.0])?,
///         IdxTensor::from_dense(vec![link, s1, t1], vec![1.0, 0.0, 0.0, 1.0])?,
///     ],
///     vec![0, 1],
/// )?;
/// let run = |rank| {
///     let src = SrcOptions::fixed().with_error_check(SrcErrorCheck::given(1.0e-6, 5.0));
///     let options = ContractionOptions::src().with_max_bond_dim(rank).with_src_options(src);
///     contract(&state, &identity, &0, options)
/// };
///
/// // Rank 2 is exact. Rank 1 loses at least the smaller term, 3 of 5.
/// assert!((run(2)?.norm()? - 5.0).abs() < 1.0e-12);
/// let Err(TreeTNOperationError::SrcErrorAboveLimit { payload, .. }) = run(1) else {
///     panic!("rank 1 cannot hold the result");
/// };
/// assert!(payload.relative_error > 0.6 - 1.0e-12);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SrcErrorCheck {
    /// Largest accepted `||AX - Y|| / ||AX||`. Must be finite and at least
    /// `sqrt(f64::EPSILON)`, about 1.5e-8.
    ///
    /// This is a bound for the whole result, while
    /// [`SrcOptions::rtol`](super::SrcOptions::rtol) controls the stopping test
    /// of each site. The errors of the sites add up, so choose a limit well
    /// above `rtol`; 10 times `rtol` is a reasonable start.
    pub max_relative_error: f64,
    /// Where `||AX||` comes from.
    pub image_norm: SrcImageNorm,
}

/// Source of `||AX||`, the norm of the exact product, for [`SrcErrorCheck`].
///
/// # Examples
///
/// ```
/// use tensor4all_treetn::contraction::{SrcErrorCheck, SrcImageNorm};
///
/// assert_eq!(SrcErrorCheck::given(1.0e-3, 2.0).image_norm, SrcImageNorm::Given(2.0));
/// assert_eq!(
///     SrcErrorCheck::computed(1.0e-3).image_norm,
///     SrcImageNorm::Computed { memory_limit: SrcImageNorm::DEFAULT_MEMORY_LIMIT }
/// );
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SrcImageNorm {
    /// `||AX||`, supplied by the caller; finite and non-negative. The check then
    /// costs almost nothing.
    ///
    /// Use this for an operator that keeps the norm, such as a unitary Fourier
    /// transform, where `||AX|| = ||X||`. The check trusts the value: one that is
    /// too large reports an error that is not there, and one that is too small
    /// hides an error. If the operator keeps the norm only approximately, that
    /// deviation limits what the check can resolve. A value so small that `||Y||`
    /// exceeds it by more than the limit allows is rejected with
    /// [`TreeTNOperationError::InvalidConfiguration`](crate::TreeTNOperationError::InvalidConfiguration).
    Given(f64),
    /// Compute `||AX||^2 = <AX, AX>` before the SRC sweep, without forming `AX`.
    ///
    /// This contracts four layers. For bond dimensions `chi_x` and `chi_a` of
    /// the two networks, one environment on a chain holds `chi_x^2 chi_a^2`
    /// entries, and a node with several neighbors needs more.
    Computed {
        /// Largest estimated peak memory of that contraction, in bytes. Above
        /// it nothing is contracted and the call fails with
        /// [`TreeTNOperationError::InvalidConfiguration`](crate::TreeTNOperationError::InvalidConfiguration).
        memory_limit: usize,
    },
}

impl SrcImageNorm {
    /// Default memory limit of [`Self::Computed`]: 4 GiB, as for certified
    /// application.
    pub const DEFAULT_MEMORY_LIMIT: usize = super::certified::DEFAULT_MEMORY_LIMIT;
}

impl SrcErrorCheck {
    /// Check against a norm `||AX||` that the caller knows.
    ///
    /// # Arguments
    /// * `max_relative_error` - See [`Self::max_relative_error`].
    /// * `image_norm` - `||AX||`; see [`SrcImageNorm::Given`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetn::contraction::{SrcErrorCheck, SrcImageNorm};
    ///
    /// let check = SrcErrorCheck::given(1.0e-3, 2.0);
    /// assert_eq!(check.max_relative_error, 1.0e-3);
    /// assert_eq!(check.image_norm, SrcImageNorm::Given(2.0));
    /// ```
    pub fn given(max_relative_error: f64, image_norm: f64) -> Self {
        Self {
            max_relative_error,
            image_norm: SrcImageNorm::Given(image_norm),
        }
    }

    /// Check against `||AX||` computed by one more contraction of the network,
    /// with [`SrcImageNorm::DEFAULT_MEMORY_LIMIT`].
    ///
    /// This can be expensive; see [`SrcImageNorm::Computed`].
    ///
    /// # Arguments
    /// * `max_relative_error` - See [`Self::max_relative_error`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetn::contraction::{SrcErrorCheck, SrcImageNorm};
    ///
    /// let check = SrcErrorCheck::computed(1.0e-3);
    /// assert_eq!(check.max_relative_error, 1.0e-3);
    /// assert!(matches!(check.image_norm, SrcImageNorm::Computed { memory_limit } if memory_limit == 4 << 30));
    /// ```
    pub fn computed(max_relative_error: f64) -> Self {
        Self {
            max_relative_error,
            image_norm: SrcImageNorm::Computed {
                memory_limit: SrcImageNorm::DEFAULT_MEMORY_LIMIT,
            },
        }
    }

    pub(super) fn validate(&self) -> Result<()> {
        let limit = self.max_relative_error;
        if !limit.is_finite() || limit < MIN_RELATIVE_ERROR {
            return Err(invalid(format!(
                "SRC error check: max_relative_error {limit:e} must be finite and at least \
                 {MIN_RELATIVE_ERROR:e}; rounding hides smaller errors"
            )));
        }
        if let SrcImageNorm::Given(norm) = self.image_norm {
            if !norm.is_finite() || norm < 0.0 {
                return Err(invalid(format!(
                    "SRC error check: the given image norm {norm:e} must be finite and non-negative"
                )));
            }
        }
        Ok(())
    }

    /// Fix `||AX||` for the networks `tn_a` and `tn_b`, computing it if asked.
    pub(super) fn resolve<T, V>(
        &self,
        tn_a: &TreeTN<T, V>,
        tn_b: &TreeTN<T, V>,
        ops: &impl SrcOps<T>,
    ) -> Result<ResolvedSrcCheck>
    where
        T: TensorLike,
        <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + Debug + Send + Sync,
        V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
    {
        let (image_norm, single_precision) = match self.image_norm {
            SrcImageNorm::Given(norm) => (norm, false),
            SrcImageNorm::Computed { memory_limit } => {
                computed_image_norm(tn_a, tn_b, memory_limit, ops)?
            }
        };
        Ok(ResolvedSrcCheck {
            limit: self.max_relative_error,
            image_norm,
            given: matches!(self.image_norm, SrcImageNorm::Given(_)),
            single_precision,
        })
    }
}

fn invalid(message: String) -> anyhow::Error {
    TreeTNOperationError::invalid_configuration(anyhow::anyhow!(message)).into()
}

/// Unbiased binary exponent `e` such that `norm * 2^{-e}` lies in `[1.0, 2.0)`.
/// Handles both normal (`-1022..=1023`) and subnormal (`-1074..=-1023`) positive `f64`.
fn binary_exponent(norm: f64) -> i32 {
    debug_assert!(norm > 0.0 && norm.is_finite());
    let biased = ((norm.to_bits() >> 52) & 0x7ff) as i32;
    if biased != 0 {
        biased - 1023
    } else {
        let normalized = norm * pow2_f64(64);
        let norm_biased = ((normalized.to_bits() >> 52) & 0x7ff) as i32;
        (norm_biased - 1023) - 64
    }
}

/// Exact `2^exp` as a normal `f64` for `exp` in `-1022..=1022`.
fn pow2_f64(exp: i32) -> f64 {
    debug_assert!((-1022..=1022).contains(&exp));
    f64::from_bits(((exp + 1023) as u64) << 52)
}

/// Exact IEEE-754 `value * 2^exp` in `f64`, handling arbitrary `i64` exponents
/// without overflowing or underflowing the scale factor itself and without
/// subnormal double-rounding.
fn scale_by_pow2(mut value: f64, mut exp: i64) -> f64 {
    if !value.is_finite() || value == 0.0 || exp == 0 {
        return value;
    }
    const STEP: i64 = 512;
    while exp > 1022 && value.is_finite() {
        value *= pow2_f64(STEP as i32);
        exp -= STEP;
    }
    while exp < -1022 && value != 0.0 {
        value *= pow2_f64(-STEP as i32);
        exp += STEP;
    }
    if !value.is_finite() || value == 0.0 || exp == 0 {
        return value;
    }
    value * pow2_f64(exp as i32)
}

/// Exact IEEE-754 `sqrt(squared * 2^log2_squared_scale)` in `f64` without
/// squaring or overflowing/underflowing intermediate scale factors.
fn sqrt_scaled_pow2(squared: f64, log2_squared_scale: i64) -> f64 {
    if !squared.is_finite() || squared == 0.0 {
        return squared;
    }
    let half = log2_squared_scale.div_euclid(2);
    if log2_squared_scale.rem_euclid(2) == 0 {
        scale_by_pow2(squared.sqrt(), half)
    } else if squared > f64::MAX / 2.0 {
        // `sqrt(squared * 2^{2*half+1}) = sqrt(squared / 2) * 2^{half+1}` avoids
        // overflowing `2.0 * squared`.
        scale_by_pow2((0.5 * squared).sqrt(), half + 1)
    } else {
        scale_by_pow2((2.0 * squared).sqrt(), half)
    }
}

fn scale_tensor<T: TensorLike>(tensor: &T, factor: f64, ops: &impl SrcOps<T>) -> Result<T> {
    let scalar = ops.dense(vec![], vec![factor])?;
    ops.outer(tensor, &scalar)
}

fn scale_tensor_by_pow2<T: TensorLike>(
    tensor: &T,
    mut exp: i32,
    ops: &impl SrcOps<T>,
) -> Result<T> {
    let mut current = tensor.clone();
    while exp > 1022 {
        current = scale_tensor(&current, pow2_f64(1022), ops)?;
        exp -= 1022;
    }
    while exp < -1022 {
        current = scale_tensor(&current, pow2_f64(-1022), ops)?;
        exp += 1022;
    }
    if exp != 0 {
        current = scale_tensor(&current, pow2_f64(exp), ops)?;
    }
    Ok(current)
}

fn is_structured_norm_refusal(error: &anyhow::Error) -> bool {
    let message = error.to_string();
    message.contains("structured") || message.contains("compact") || message.contains("diagonal")
}

/// Rescale `tensor` by an exact power of two when its norm lies outside the
/// safe exponent band `[-SAFE_EXP, SAFE_EXP]`, returning `(scaled, shift)` where
/// `tensor == scaled * 2^{shift}`.
///
/// When `allow_unmeasurable` is set, session refusals for structured/compact
/// input payloads (such as partial-operator identities, whose norm is O(1))
/// leave the operand untouched so structured contraction paths remain intact;
/// NaN and other errors are always propagated.
fn rescale_if_extreme<T: TensorLike>(
    tensor: &T,
    ops: &impl SrcOps<T>,
    allow_unmeasurable: bool,
) -> Result<(Option<T>, i64)> {
    let norm = match ops.norm(tensor) {
        Ok(norm) => norm,
        Err(error) if allow_unmeasurable && is_structured_norm_refusal(&error) => {
            return Ok((None, 0));
        }
        Err(error) => return Err(error),
    };
    if !norm.is_finite() {
        anyhow::bail!("SRC error check: the computed image norm is not finite ({norm})");
    }
    if norm == 0.0 {
        return Ok((None, 0));
    }
    let exp = binary_exponent(norm);
    const SAFE_EXP: i32 = 16;
    if exp > SAFE_EXP {
        // Divide by `2^{exp + 2}` so the rescaled norm lies in `[0.25, 0.5)`.
        let shift = exp + 2;
        Ok((
            Some(scale_tensor_by_pow2(tensor, -shift, ops)?),
            i64::from(shift),
        ))
    } else if exp < -SAFE_EXP {
        // Divide by `2^{exp + 1}` (multiply by `2^{-(exp + 1)}`) so the rescaled
        // norm lies in `[0.5, 1.0)`.
        let shift = exp + 1;
        Ok((
            Some(scale_tensor_by_pow2(tensor, -shift, ops)?),
            i64::from(shift),
        ))
    } else {
        Ok((None, 0))
    }
}

fn computed_image_norm<T, V>(
    tn_a: &TreeTN<T, V>,
    tn_b: &TreeTN<T, V>,
    memory_limit: usize,
    ops: &impl SrcOps<T>,
) -> Result<(f64, bool)>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let layers = Layers::new(tn_b, tn_a)?;
    let order = layers.order(tn_a)?;
    let peak = layers.estimated_peak(&order)?;
    if peak > memory_limit as u128 {
        return Err(invalid(format!(
            "SRC error check: computing the image norm needs an estimated {peak} bytes, above the \
             memory limit of {memory_limit}; raise the limit or supply the norm with \
             SrcImageNorm::Given"
        )));
    }

    // `Layers::contract` performs `N - 1` child-environment absorptions and `3N`
    // local contractions on a tree of `N` nodes, so `4N - 1` pairwise steps in
    // total. Rescaling extreme operands before every pairwise contraction (and
    // any extreme intermediate after it) prevents overflow and underflow on
    // both earlier pairs and the final scalar contraction, while leaving
    // structured session payloads untouched.
    let total_steps = 4 * order.post_order.len() - 1;
    let mut step = 0usize;
    let mut log2_squared_scale: i64 = 0;
    let mut single_precision = false;
    let squared = layers.contract(&order, |lhs, rhs, conj| {
        step += 1;
        single_precision |= lhs.is_single_precision() && rhs.is_single_precision();
        let (lhs_scaled, lhs_shift) = rescale_if_extreme(lhs, ops, true)?;
        let (rhs_scaled, rhs_shift) = rescale_if_extreme(rhs, ops, true)?;
        log2_squared_scale += lhs_shift + rhs_shift;
        let lhs_ref = lhs_scaled.as_ref().unwrap_or(lhs);
        let rhs_ref = rhs_scaled.as_ref().unwrap_or(rhs);
        let mut product = if conj {
            ops.pair_conj(lhs_ref, rhs_ref)?
        } else {
            ops.pair(lhs_ref, rhs_ref)?
        };
        single_precision |= product.is_single_precision();
        if step < total_steps {
            let (prod_scaled, prod_shift) = rescale_if_extreme(&product, ops, false)?;
            if let Some(scaled) = prod_scaled {
                product = scaled;
                log2_squared_scale += prod_shift;
            }
        }
        Ok(product)
    })?;
    // `<AX, AX>` is a non-negative scalar, so its magnitude is its value. The
    // norm also reads it back from every device.
    let squared_norm = ops.norm(&squared)?;
    if !squared_norm.is_finite() {
        anyhow::bail!("SRC error check: the computed image norm is not finite ({squared_norm})");
    }
    let norm = sqrt_scaled_pow2(squared_norm, log2_squared_scale);
    if !norm.is_finite() {
        anyhow::bail!("SRC error check: the computed image norm is not finite ({norm})");
    }
    Ok((norm, single_precision))
}

/// An [`SrcErrorCheck`] whose `||AX||` is known.
#[derive(Debug)]
pub(super) struct ResolvedSrcCheck {
    limit: f64,
    image_norm: f64,
    given: bool,
    single_precision: bool,
}

impl ResolvedSrcCheck {
    /// Check the result whose center tensor is `center`.
    ///
    /// INVARIANT: every other factor is an isometry towards the center, so the
    /// norm of `center` is the norm of the result.
    pub(super) fn verify<T: TensorLike>(&self, center: &T, ops: &impl SrcOps<T>) -> Result<()> {
        self.verify_norm(ops.norm(center)?)
    }

    fn verify_norm(&self, result_norm: f64) -> Result<()> {
        let Self {
            limit,
            image_norm,
            given,
            single_precision,
        } = *self;
        if !result_norm.is_finite() {
            anyhow::bail!("SRC error check: the norm of the result is not finite ({result_norm})");
        }
        if image_norm == 0.0 && result_norm == 0.0 {
            return Ok(());
        }
        // The squared relative error `1 - (||Y|| / ||AX||)^2`, factored to keep
        // the digits of a small difference. A zero image norm gives -inf.
        let ratio = result_norm / image_norm;
        let lost = (1.0 - ratio) * (1.0 + ratio);
        // Roundoff in the two norms: `Given` compares two `f64` norms so it
        // always keeps the double-precision floor; `Computed` tracks whether
        // the four-layer contraction ran in single precision.
        let roundoff = roundoff_allowance(!given && single_precision);
        let lost = if lost.abs() <= roundoff { 0.0 } else { lost };
        // Compare the root: `limit * limit` can overflow to infinity.
        if (-lost).max(0.0).sqrt() > limit {
            // A projection cannot increase the norm, so the image norm is wrong.
            if given {
                return Err(invalid(format!(
                    "SRC error check: the given image norm {image_norm:e} is smaller than the norm \
                     {result_norm:e} of the result; supply the norm of the exact product"
                )));
            }
            anyhow::bail!(
                "SRC error check: rounding makes the computed image norm {image_norm:e} smaller \
                 than the norm {result_norm:e} of the result, so the limit {limit:e} cannot be \
                 checked"
            );
        }
        let relative_error = lost.max(0.0).sqrt();
        if relative_error > limit {
            return Err(TreeTNOperationError::from(SrcErrorAboveLimit {
                relative_error,
                limit,
                image_norm,
                result_norm,
            })
            .into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
