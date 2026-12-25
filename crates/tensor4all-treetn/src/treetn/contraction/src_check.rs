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
use super::src_sum::Cancellation;
use super::{SrcOptions, TreeTN};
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
/// - The roundoff allowance on the squared relative loss
///   `|1 - (||Y|| / ||AX||)^2|` follows the contraction's scalar precision:
///   `16 * f64::EPSILON` in double precision (about 6e-8 relative error, also
///   used unconditionally by [`SrcImageNorm::Given`]) and `16 * f32::EPSILON`
///   when [`SrcImageNorm::Computed`] contracts in single precision (about
///   1.4e-3 relative error). Smaller losses cannot be told from rounding in
///   the two norms and count as zero.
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
    /// This is one bound over all sites together, while
    /// [`SrcOptions::rtol`](super::SrcOptions::rtol) controls the stopping test
    /// of each site. The errors of the sites add up, so choose a limit well
    /// above `rtol`; 10 times `rtol` is a reasonable start. Squared relative
    /// losses within the precision-dependent roundoff allowance
    /// (`16 * f64::EPSILON` in double precision or for [`SrcImageNorm::Given`];
    /// `16 * f32::EPSILON` when [`SrcImageNorm::Computed`] contracts in single
    /// precision) count as zero, so limits below the corresponding relative
    /// error floor (~6e-8 or ~1.4e-3) cannot reject roundoff-level differences.
    ///
    /// The check runs on the SRC result before the final SVD truncation, so
    /// this does not bound the error that the final SVD adds to the returned
    /// network.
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
    ///
    /// Because both compared norms are `f64`, this variant always uses the
    /// double-precision squared-loss roundoff allowance (`16 * f64::EPSILON`,
    /// about 6e-8 relative error).
    Given(f64),
    /// Compute `||AX||^2 = <AX, AX>` before the SRC sweep, without forming `AX`.
    ///
    /// The entries are rescaled by exact powers of two where a product would
    /// overflow or underflow. The call fails when the real and imaginary parts
    /// of two tensors to be contracted span too wide a range for that, even if
    /// the products that would underflow are negligible.
    ///
    /// The squared-loss roundoff allowance follows the contraction's scalar
    /// precision: `16 * f64::EPSILON` (about 6e-8 relative error) in double
    /// precision, and `16 * f32::EPSILON` (about 1.4e-3 relative error) when
    /// this contraction runs in single precision.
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

    /// Fix `||AX||` for the sum of the products of `states` with `tn_b`,
    /// computing it if asked. Only a single product can be computed.
    pub(super) fn resolve<T, V>(
        &self,
        states: &[&TreeTN<T, V>],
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
                let [state] = states else {
                    return Err(invalid(
                        "SRC error check: the image norm of a sum of products cannot be computed; \
                         supply it with SrcImageNorm::Given"
                            .to_string(),
                    ));
                };
                computed_image_norm(state, tn_b, memory_limit, ops)?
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

/// `tensor * 2^exp`, in steps whose factor is representable in the storage
/// precision of `tensor`.
fn scale_tensor_by_pow2<T: TensorLike>(
    tensor: &T,
    mut exp: i32,
    ops: &impl SrcOps<T>,
) -> Result<T> {
    let step = Precision::of(tensor.is_single_precision()).normal.1;
    let mut current = tensor.clone();
    while exp != 0 {
        let part = exp.clamp(-step, step);
        current = scale_tensor(&current, pow2_f64(part), ops)?;
        exp -= part;
    }
    Ok(current)
}

/// Binary exponent ranges of one storage precision.
#[derive(Debug, Clone, Copy)]
struct Precision {
    /// Exponents of the smallest and largest finite normal numbers.
    normal: (i32, i32),
    /// The range preferred for pairwise products, with room below for the
    /// digits left after cancellation and above for later rounding.
    preferred: (i32, i32),
}

impl Precision {
    fn of(single: bool) -> Self {
        if single {
            Self {
                normal: (-126, 127),
                preferred: (-100, 120),
            }
        } else {
            Self {
                normal: (-1022, 1022),
                preferred: (-960, 1000),
            }
        }
    }
}

/// `floor(log2)` of the smallest and largest nonzero absolute value among the
/// real and imaginary parts of `tensor`, or `None` for a zero tensor. Reads the
/// stored payload, so diagonal and other compact operands are measured like
/// dense ones.
///
/// The parts, not the moduli: a complex product is formed from products of
/// parts, and a part far below its modulus would otherwise underflow unseen.
fn exponent_range<T: TensorLike>(tensor: &T, ops: &impl SrcOps<T>) -> Result<Option<(i32, i32)>> {
    let (largest, smallest) = ops.component_range(tensor)?;
    if !largest.is_finite() {
        anyhow::bail!("SRC error check: the computed image norm is not finite");
    }
    if largest == 0.0 {
        return Ok(None);
    }
    let smallest = smallest
        .ok_or_else(|| anyhow::anyhow!("SRC error check: a nonzero tensor has no nonzero entry"))?;
    Ok(Some((binary_exponent(smallest), binary_exponent(largest))))
}

/// Power-of-two shifts `(a, b)` that make every product of a part of
/// `lhs * 2^a` and a part of `rhs * 2^b` a finite normal number, while every
/// nonzero part of both operands stays exactly representable. The operands are
/// given by the exponent ranges of their parts. `headroom` bounds the growth
/// of a sum of such products. The total shift is the one nearest zero, so
/// operands that are already safe are left alone. `None` when no shifts satisfy
/// these conditions.
fn pair_shifts(
    lhs: (i32, i32),
    lhs_precision: Precision,
    rhs: (i32, i32),
    rhs_precision: Precision,
    headroom: i32,
    product: Precision,
) -> Option<(i32, i32)> {
    // Shifts that keep one operand exact: entries must not leave the normal
    // range downwards, or the finite range upwards.
    let exact = |(min, max): (i32, i32), precision: Precision| {
        (
            (precision.normal.0 - min).min(0),
            (precision.normal.1 - max).max(0),
        )
    };
    let (a_low, a_high) = exact(lhs, lhs_precision);
    let (b_low, b_high) = exact(rhs, rhs_precision);
    let total = |(floor, ceiling): (i32, i32)| {
        let low = (floor - (lhs.0 + rhs.0)).max(a_low + b_low);
        // A product of two mantissas in `[1, 2)` is below 4.
        let high = (ceiling - (lhs.1 + rhs.1 + 1 + headroom)).min(a_high + b_high);
        (low <= high).then(|| 0.clamp(low, high))
    };
    let shift = total(product.preferred).or_else(|| total(product.normal))?;
    let a = shift.clamp(a_low.max(shift - b_high), a_high.min(shift - b_low));
    Some((a, shift - a))
}

fn unrepresentable_range() -> anyhow::Error {
    anyhow::anyhow!(
        "SRC error check: the image norm cannot be computed, because the real and imaginary \
         parts of two tensors span too wide a range to contract without overflow or loss; supply the norm \
         with SrcImageNorm::Given"
    )
}

/// Dimension of the legs that `lhs` and `rhs` contract.
fn contracted_dim<T: TensorLike>(lhs: &T, rhs: &T) -> u128 {
    let rhs_indices = rhs.external_indices();
    lhs.external_indices()
        .iter()
        .filter(|index| rhs_indices.iter().any(|other| index.is_contractable(other)))
        .fold(1_u128, |size, index| {
            size.saturating_mul(index.dim() as u128)
        })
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

    // Before each pairwise contraction the operands are shifted by exact powers
    // of two, only as far as needed for the products to stay finite and normal.
    // The shifts are undone on the final square root.
    let mut log2_squared_scale: i64 = 0;
    let mut single_precision = false;
    let squared = layers.contract(&order, |lhs, rhs, conj| {
        let lhs_single = lhs.is_single_precision();
        let rhs_single = rhs.is_single_precision();
        let mut scaled = (None, None);
        if let (Some(lhs_range), Some(rhs_range)) =
            (exponent_range(lhs, ops)?, exponent_range(rhs, ops)?)
        {
            // Two real products per complex one, over the contracted legs.
            let headroom = (u128::BITS - contracted_dim(lhs, rhs).leading_zeros()) as i32 + 1;
            let (lhs_shift, rhs_shift) = pair_shifts(
                lhs_range,
                Precision::of(lhs_single),
                rhs_range,
                Precision::of(rhs_single),
                headroom,
                Precision::of(lhs_single && rhs_single),
            )
            .ok_or_else(unrepresentable_range)?;
            // Exact: `pair_shifts` keeps every part of both operands normal
            // when it shifts downwards.
            let shifted = |tensor, shift| {
                (shift != 0)
                    .then(|| scale_tensor_by_pow2(tensor, shift, ops))
                    .transpose()
            };
            scaled = (shifted(lhs, lhs_shift)?, shifted(rhs, rhs_shift)?);
            log2_squared_scale -= i64::from(lhs_shift) + i64::from(rhs_shift);
        }
        let lhs_ref = scaled.0.as_ref().unwrap_or(lhs);
        let rhs_ref = scaled.1.as_ref().unwrap_or(rhs);
        // Track the precision of the pair actually executed: rescaling a dense
        // f32 operand with an f64 power-of-two factor promotes it to f64, so
        // the contraction runs in f64 rather than f32.
        let pair_single = lhs_ref.is_single_precision() && rhs_ref.is_single_precision();
        let product = if conj {
            ops.pair_conj(lhs_ref, rhs_ref)?
        } else {
            ops.pair(lhs_ref, rhs_ref)?
        };
        single_precision |= pair_single || product.is_single_precision();
        Ok(product)
    })?;
    // `<AX, AX>` is a non-negative scalar, so its largest part is its value. It
    // is read directly: a Frobenius norm would square it again, which underflows
    // on CUDA. The read also brings it back from every device.
    let squared_norm = ops.component_range(&squared)?.0;
    if !squared_norm.is_finite() {
        anyhow::bail!("SRC error check: the computed image norm is not finite ({squared_norm})");
    }
    let norm = sqrt_scaled_pow2(squared_norm, log2_squared_scale);
    if !norm.is_finite() {
        anyhow::bail!("SRC error check: the computed image norm is not finite ({norm})");
    }
    if squared_norm > 0.0 && norm == 0.0 {
        anyhow::bail!(
            "SRC error check: the computed image norm underflows to zero in f64 \
             (scaled squared norm {squared_norm:e}, scale 2^{log2_squared_scale}); \
             rescale the inputs or supply the norm with SrcImageNorm::Given"
        );
    }
    Ok((norm, single_precision))
}

/// Check the `center` tensor, which has the norm of the result: refuse a sum
/// that is lost in rounding, then run the optional error check.
///
/// Fixed-rank mode has no tolerance, so there only the optional check applies.
pub(super) fn verify_center<T: TensorLike>(
    center: &T,
    cancellation: &Cancellation,
    src_options: &SrcOptions,
    check: Option<&ResolvedSrcCheck>,
    ops: &impl SrcOps<T>,
) -> Result<()> {
    if let (true, Some(rtol)) = (cancellation.is_sum(), src_options.rtol) {
        cancellation.verify(ops.norm(center)?, src_options.atol, rtol)?;
    }
    match check {
        Some(check) => check.verify(center, cancellation, ops),
        None => Ok(()),
    }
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
    pub(super) fn verify<T: TensorLike>(
        &self,
        center: &T,
        cancellation: &Cancellation,
        ops: &impl SrcOps<T>,
    ) -> Result<()> {
        let result_norm = ops.norm(center)?;
        // Terms that cancel leave a rounding error relative to their own norms.
        // The norm of a sum is given, so its check runs in double precision.
        let cancellation = cancellation.factor();
        let roundoff = roundoff_allowance(false) * cancellation;
        if cancellation > 1.0 && self.limit * self.limit < roundoff {
            return Err(invalid(format!(
                "SRC error check: the terms of the sum cancel, so relative errors below {:e} \
                 cannot be told from rounding; the limit {:e} is too small",
                roundoff.sqrt(),
                self.limit
            )));
        }
        self.verify_norm(result_norm, cancellation)
    }

    /// Check the norm of the result. `cancellation` is how much larger than the
    /// result the terms of a sum are; it is 1 for a single product.
    fn verify_norm(&self, result_norm: f64, cancellation: f64) -> Result<()> {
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
        let roundoff = roundoff_allowance(!given && single_precision) * cancellation;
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
