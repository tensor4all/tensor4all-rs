//! Sequential projection on a canonical tensor train follows Ferris and Vidal,
//! [Perfect sampling with unitary tensor networks](https://arxiv.org/abs/1201.3974), Sec. IV A.
//! The first-site canonical center also follows the convention of
//! [`ITensorMPS.sample`](https://docs.itensor.org/ITensorMPS/stable/MPSandMPO.html#ITensorMPS.sample-Tuple%7BMPS%7D).

use std::fmt;

use anyhow::anyhow;
use tensor4all_core::{ColMajorArray, DynIndex, IdxTensor, Scalar};
use tensor4all_tensorbackend::{explicit::Session, StorageScalar};

use crate::{TreeTN, TreeTNOperationError};

/// A configuration drawn from the squared amplitudes of a tensor train.
/// Use [`BornSampler`] to obtain samples and their normalized probabilities.
///
/// # Examples
///
/// ```
/// use tensor4all_treetn::BornSample;
///
/// let draw = BornSample { indices: vec![0, 1], log_probability: -2.0_f64.ln() };
/// assert_eq!(draw.indices, [0, 1]);
/// assert_eq!(draw.log_probability.exp(), 0.5);
/// ```
#[derive(Debug)]
pub struct BornSample {
    /// Zero-based physical indices, in chain order from node zero onward.
    pub indices: Vec<usize>,
    /// Natural logarithm of the normalized joint probability of `indices`.
    pub log_probability: f64,
}

/// A prepared CPU sampler for the normalized squared amplitudes of a tensor train.
/// Preparation owns a canonical snapshot of the chain, reusable across batches.
///
/// # Examples
///
/// ```
/// use rand::SeedableRng;
/// use rand_chacha::ChaCha8Rng;
/// use tensor4all_core::ColMajorArray;
/// use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
/// use tensor4all_treetn::{BornSampler, TreeTN};
///
/// let core = ColMajorArray::new(vec![0.0_f64, 2.0], vec![1, 2, 1])?;
/// let (chain, sites) = TreeTN::from_chain_cores(vec![core])?;
/// let mut cpu = CpuBackend::with_threads(1)?;
/// let sampler = BornSampler::<f64>::prepare(&chain, &sites, &mut Session::new(cpu.engine_mut()))?;
/// let mut rng = ChaCha8Rng::seed_from_u64(3);
/// let draws = sampler.sample_batched(2, &mut rng)?;
/// assert_eq!(draws.len(), 2);
/// assert!(draws.iter().all(|draw| draw.indices == [1] && draw.log_probability == 0.0));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct BornSampler<T> {
    cores: Vec<ColMajorArray<T>>,
    bond_free_log_probabilities: Vec<Option<Vec<f64>>>,
    max_bond: usize,
    max_site: usize,
    max_candidates: usize,
}

impl<T> fmt::Debug for BornSampler<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BornSampler")
            .field("site_count", &self.cores.len())
            .field("max_bond", &self.max_bond)
            .field("max_site", &self.max_site)
            .finish_non_exhaustive()
    }
}

impl<T: Scalar + StorageScalar> BornSampler<T> {
    /// Prepare a tensor-train snapshot by canonicalizing it toward node zero.
    ///
    /// `chain` must be nonempty and have one physical index per node, with nodes
    /// named `0..n`. Supply those exact indices in `site_indices` in node order.
    /// The chain must support dense, untracked host readout with scalar type `T`.
    /// `session` provides the CPU engine for canonicalization. The returned
    /// sampler owns its cores and can draw after the session is released.
    ///
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError::InvalidConfiguration`] for an empty,
    /// nonfinite or zero-norm state, or if scratch dimensions overflow. Chain
    /// layout, host readout, and backend errors propagate from their operations.
    /// A finite chain can exceed the QR numerical range of its scalar type.
    /// Preparation attempts to rescale the chain. If even a lossless bond
    /// rescaling cannot bring a saturated slice into range, preparation reports
    /// the affected core and bond direction. Rebalance the input before retrying.
    ///
    /// # Examples
    ///
    /// ```
    /// use rand::SeedableRng;
    /// use rand_chacha::ChaCha8Rng;
    /// use tensor4all_core::ColMajorArray;
    /// use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
    /// use tensor4all_treetn::BornSampler;
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let core = ColMajorArray::new(vec![5.0_f64, 0.0], vec![1, 2, 1])?;
    /// let (chain, sites) = TreeTN::from_chain_cores(vec![core])?;
    /// let mut cpu = CpuBackend::with_threads(1)?;
    /// let sampler = BornSampler::<f64>::prepare(&chain, &sites, &mut Session::new(cpu.engine_mut()))?;
    /// let samples = sampler.sample_batched(1, &mut ChaCha8Rng::seed_from_u64(7))?;
    /// assert_eq!(samples[0].indices, [0]);
    /// assert_eq!(samples[0].log_probability, 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn prepare(
        chain: &TreeTN<IdxTensor, usize>,
        site_indices: &[DynIndex],
        session: &mut Session<'_>,
    ) -> Result<Self, TreeTNOperationError> {
        let mut cores = chain.chain_cores::<T>(site_indices)?;
        if cores.is_empty() {
            return Err(TreeTNOperationError::invalid_configuration(anyhow!(
                "Born sampling requires a nonempty chain"
            )));
        }
        let site_count = cores.len();
        let mut bond_free_log_probabilities = Vec::new();
        for position in (0..site_count).rev() {
            let (preceding, remaining) = cores.split_at_mut(position);
            let core = &mut remaining[0];
            let (scale, smallest_local_entry) = input_core_range(core).ok_or_else(|| {
                TreeTNOperationError::invalid_configuration(anyhow!(
                    "Born sampler input core {position} has a nonfinite component"
                ))
            })?;
            if scale == 0.0 {
                return Err(TreeTNOperationError::invalid_configuration(anyhow!(
                    "Born sampler input core {position} is zero"
                )));
            }
            // The local norm is at most sqrt(2 * len) times the largest
            // component. Use the original vector if normalization could
            // put a nonzero entry into the native subnormal range.
            if smallest_local_entry.is_some_and(|smallest| {
                smallest / scale < T::min_positive() * (2.0 * core.data().len() as f64).sqrt()
            }) {
                if bond_free_log_probabilities.is_empty() {
                    bond_free_log_probabilities =
                        reserve(site_count, "bond-free site log probabilities")?;
                    bond_free_log_probabilities.resize_with(site_count, || None);
                }
                let logs = unscaled_local_log_probabilities(core)
                    .map_err(|error| error.with_context(format!("Born sampler site {position}")))?;
                bond_free_log_probabilities[position] = Some(logs);
            }
            let rescaled = rescale_input_core(core, scale);
            if let Some(left) = preceding.last_mut() {
                // Keep headroom for the local QR norm and its updates when a
                // compensating small entry limits common rescaling.
                let headroom = T::min_positive().recip() / (2.0 * core.data().len() as f64).sqrt();
                if rescaled > headroom {
                    balance_incoming_bond(left, core, position, headroom)?;
                }
            }
        }

        let (snapshot, sites) = TreeTN::from_chain_cores(cores)?;
        let canonical = snapshot.canonicalize_with_scaled_qr_transfer_on_session(
            [0],
            session,
            rescale_qr_transfer::<T>,
        )?;
        let cores = canonical.chain_cores::<T>(&sites)?;
        let mut max_bond = 1;
        let mut max_site = 0;
        let mut max_candidates = 0;
        for (position, core) in cores.iter().enumerate() {
            let scale = max_component(core.data().iter()).ok_or_else(|| {
                TreeTNOperationError::invalid_configuration(anyhow!(
                    "Born sampler canonical core {position} has a nonfinite component"
                ))
            })?;
            if position == 0 && scale == 0.0 {
                return Err(TreeTNOperationError::invalid_configuration(anyhow!(
                    "Born sampler chain has zero norm"
                )));
            }
            // chain_cores established the three axes and checked the core size.
            let (left, site, right) = (core.shape()[0], core.shape()[1], core.shape()[2]);
            let candidates = site.checked_mul(right).ok_or_else(|| {
                TreeTNOperationError::invalid_configuration(anyhow!(
                    "Born sampler candidate dimensions overflow at site {position}"
                ))
            })?;
            max_bond = max_bond.max(left).max(right);
            max_site = max_site.max(site);
            max_candidates = max_candidates.max(candidates);
        }
        Ok(Self {
            cores,
            bond_free_log_probabilities,
            max_bond,
            max_site,
            max_candidates,
        })
    }

    /// Draw `count` independent configurations using the caller's `rng`.
    ///
    /// Each result contains zero-based indices in chain order and the natural
    /// logarithm of its normalized joint probability. Results are in draw
    /// order. A count of zero returns an empty vector and leaves `rng` untouched.
    /// Output buffers are reserved before the first draw.
    ///
    /// The contractions use `T` and the categorical weights use `f64`.
    /// Rounding during canonicalization and contraction can affect probabilities.
    /// For bond-free sites where canonicalization can produce subnormal values,
    /// the reported local log probability uses the original site amplitudes.
    /// Branch weights below floating-point or RNG resolution may be unreachable.
    ///
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError::InvalidConfiguration`] if the output size
    /// overflows, a reservation fails, or a conditional has nonfinite values or
    /// no positive weight in working precision.
    ///
    /// # Examples
    ///
    /// ```
    /// use rand::SeedableRng;
    /// use rand_chacha::ChaCha8Rng;
    /// use tensor4all_core::ColMajorArray;
    /// use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
    /// use tensor4all_treetn::{BornSampler, TreeTN};
    ///
    /// let core = ColMajorArray::new(vec![3.0_f64, 4.0], vec![1, 2, 1])?;
    /// let (chain, sites) = TreeTN::from_chain_cores(vec![core])?;
    /// let mut cpu = CpuBackend::with_threads(1)?;
    /// let sampler = BornSampler::<f64>::prepare(&chain, &sites, &mut Session::new(cpu.engine_mut()))?;
    /// let draws = sampler.sample_batched(8, &mut ChaCha8Rng::seed_from_u64(11))?;
    /// assert_eq!(draws.len(), 8);
    /// for draw in draws {
    ///     let probability = [9.0_f64 / 25.0, 16.0 / 25.0][draw.indices[0]];
    ///     assert!((draw.log_probability - probability.ln()).abs() < 1e-12);
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn sample_batched<R: rand::Rng + ?Sized>(
        &self,
        count: usize,
        rng: &mut R,
    ) -> Result<Vec<BornSample>, TreeTNOperationError> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let site_count = self.cores.len();
        count
            .checked_mul(site_count)
            .and_then(|indices| indices.checked_mul(size_of::<usize>()))
            .ok_or_else(|| {
                TreeTNOperationError::invalid_configuration(anyhow!(
                    "Born sampler output dimensions overflow"
                ))
            })?;

        let mut draws = reserve(count, "samples")?;
        let mut prefix = reserve(self.max_bond, "prefix")?;
        prefix.resize(self.max_bond, T::zero());
        let mut candidates = reserve(self.max_candidates, "candidates")?;
        candidates.resize(self.max_candidates, T::zero());
        let mut weights = reserve(self.max_site, "conditional weights")?;
        weights.resize(self.max_site, CandidateWeight::default());
        for _ in 0..count {
            draws.push(BornSample {
                indices: reserve(site_count, "sample indices")?,
                log_probability: 0.0,
            });
        }

        for draw in &mut draws {
            prefix[0] = T::one();
            for (position, core) in self.cores.iter().enumerate() {
                let (left, site, right) = (core.shape()[0], core.shape()[1], core.shape()[2]);
                let candidates = &mut candidates[..site * right];
                let weights = &mut weights[..site];
                let (max_log, total) =
                    conditional_weights(core, &prefix[..left], candidates, weights).map_err(
                        |error| error.with_context(format!("Born sampler site {position}")),
                    )?;
                let selected = select_positive(
                    weights.iter().map(|weight| weight.scaled),
                    rng.random::<f64>() * total,
                )
                .ok_or_else(|| {
                    TreeTNOperationError::invalid_configuration(anyhow!(
                        "Born sampler site {position} has no selectable candidate"
                    ))
                })?;
                let weight = weights[selected];
                draw.indices.push(selected);
                draw.log_probability += self
                    .bond_free_log_probability(position, selected)
                    .unwrap_or_else(|| weight.log_weight - max_log - total.ln());
                normalize_prefix(
                    &mut prefix[..right],
                    &candidates[selected * right..(selected + 1) * right],
                    weight,
                );
            }
        }
        Ok(draws)
    }

    fn bond_free_log_probability(&self, position: usize, selected: usize) -> Option<f64> {
        let logs = self.bond_free_log_probabilities.get(position)?.as_ref()?;
        Some(logs[selected])
    }
}

fn reserve<T>(count: usize, buffer: &str) -> Result<Vec<T>, TreeTNOperationError> {
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|error| {
        TreeTNOperationError::invalid_configuration(
            anyhow::Error::new(error).context(format!("reserve Born sampler {buffer}")),
        )
    })?;
    Ok(values)
}

fn input_core_range<T: StorageScalar>(core: &ColMajorArray<T>) -> Option<(f64, Option<f64>)> {
    if core.shape()[0] != 1 || core.shape()[2] != 1 {
        return max_component(core.data().iter()).map(|scale| (scale, None));
    }
    // Each entry of a bond-free site is one amplitude up to a common scalar.
    // Track the smallest nonzero amplitude alongside the maximum in one pass.
    let (largest, smallest) =
        core.data()
            .iter()
            .try_fold((0.0_f64, f64::INFINITY), |(largest, smallest), &entry| {
                let component = entry_max_component(entry)?;
                let smallest = if component > 0.0 {
                    smallest.min(component)
                } else {
                    smallest
                };
                Some((largest.max(component), smallest))
            })?;
    Some((largest, Some(smallest)))
}

fn unscaled_local_log_probabilities<T: Scalar + StorageScalar>(
    core: &ColMajorArray<T>,
) -> Result<Vec<f64>, TreeTNOperationError> {
    let count = core.shape()[1];
    let mut candidates = reserve(count, "local candidates")?;
    candidates.resize(count, T::zero());
    let mut weights = reserve(count, "local conditional weights")?;
    weights.resize(count, CandidateWeight::default());
    // At a bond-free site the scalar incoming phase cancels from the weights.
    let (max_log, total) = conditional_weights(core, &[T::one()], &mut candidates, &mut weights)?;
    let log_total = total.ln();
    let mut logs = reserve(count, "local log probabilities")?;
    logs.extend(
        weights
            .into_iter()
            .map(|weight| weight.log_weight - max_log - log_total),
    );
    Ok(logs)
}

fn rescale_input_core<T: Scalar + StorageScalar>(core: &mut ColMajorArray<T>, scale: f64) -> f64 {
    // Leave headroom for norms of complex vectors and for the QR products.
    // Scalar factors cancel from the normalized squared amplitudes.
    let small = T::min_positive().sqrt().sqrt();
    let large = 1.0 / (small * (core.data().len() as f64).sqrt());
    if (small..=large).contains(&scale) {
        return scale;
    }
    let mut divisor = bounded_divisor(core.data().iter(), scale);
    if divisor == 1.0 && core.shape()[0] == 1 && core.shape()[2] == 1 {
        // This local vector has no bond direction for adjacent cores to amplify.
        // Components lost by this division have weights below RNG resolution.
        divisor = scale;
    }
    if divisor != 1.0 {
        for value in core.data_mut() {
            *value = value.div_real(divisor);
        }
    }
    scale / divisor
}

fn balance_incoming_bond<T: Scalar + StorageScalar>(
    left: &mut ColMajorArray<T>,
    right: &mut ColMajorArray<T>,
    position: usize,
    headroom: f64,
) -> Result<(), TreeTNOperationError> {
    let bond = right.shape()[0];
    let slice_len = left.data().len() / bond;
    for channel in 0..bond {
        // The shared bond strides through the right core's first axis and
        // selects a contiguous slice along the left core's last axis.
        let right_slice = right.data()[channel..].iter().step_by(bond);
        let Some(scale) = max_component(right_slice.clone()) else {
            continue;
        };
        if scale <= headroom {
            continue;
        }
        // Leave room to round down to a power of two and still reach headroom.
        let divisor = bounded_divisor(right_slice.clone(), 2.0 * (scale / headroom));
        let left_slice = &mut left.data_mut()[channel * slice_len..(channel + 1) * slice_len];
        let inverse = divisor.recip();
        if scale / divisor > headroom
            || !can_shift_exactly(right_slice.clone(), divisor)
            || !can_shift_exactly(left_slice.iter(), inverse)
        {
            // Compare a scaled column norm before QR. The headroom above is
            // an optimization trigger. Reject here only when the column
            // norm itself exceeds the native real maximum.
            let native_max = (2.0 - T::epsilon()) * (2.0 / T::min_positive());
            if relative_squared_norm(right_slice, scale).sqrt() > native_max / scale {
                return Err(TreeTNOperationError::invalid_configuration(anyhow!(
                    "Born sampler QR numerical range exceeded at core {position}, bond direction {channel}: the input slice cannot be rescaled losslessly into range. Rebalance the input bond before retrying"
                )));
            }
            continue;
        }
        // The divisors cancel in the bond contraction, including when one
        // side carries a significant subnormal component.
        for value in left_slice {
            *value = value.div_real(inverse);
        }
        for value in right.data_mut()[channel..].iter_mut().step_by(bond) {
            *value = value.div_real(divisor);
        }
    }
    Ok(())
}

fn can_shift_exactly<'a, T: Scalar + StorageScalar>(
    values: impl Iterator<Item = &'a T>,
    divisor: f64,
) -> bool {
    let inverse = divisor.recip();
    values.copied().all(|value| {
        let scaled = value.div_real(divisor);
        let (real, imag) = scaled.widened_parts();
        real.is_finite() && imag.is_finite() && scaled.div_real(inverse) == value
    })
}

fn rescale_qr_transfer<T: Scalar + StorageScalar>(
    transfer: IdxTensor,
) -> anyhow::Result<IdxTensor> {
    let scaled = transfer.with_dense_host_slice::<T, _>(|data| {
        let scale = max_component(data.iter()).ok_or_else(|| {
            TreeTNOperationError::invalid_configuration(anyhow!(
                "Born sampler QR numerical range exceeded: the transfer has a nonfinite component. Rebalance the input bond before retrying"
            ))
        })?;
        if scale == 0.0 {
            return Err(TreeTNOperationError::invalid_configuration(anyhow!(
                "Born sampler chain has zero norm"
            )));
        }
        // Only the non-isometric factor carries the accumulated common scale.
        // Bounding it before absorption keeps long QR sweeps in range.
        if (0.5..=2.0).contains(&scale) {
            return Ok(None);
        }
        let divisor = bounded_divisor(data.iter(), scale);
        Ok((divisor != 1.0).then(|| data.iter().map(|&value| value.div_real(divisor)).collect()))
    })??;
    match scaled {
        Some(values) => Ok(IdxTensor::from_dense_compact(
            transfer.indices().to_vec(),
            values,
        )?),
        None => Ok(transfer),
    }
}

fn bounded_divisor<'a, T: Scalar + StorageScalar>(
    values: impl Iterator<Item = &'a T>,
    scale: f64,
) -> f64 {
    if scale <= 1.0 {
        return scale;
    }
    // A small component can cancel a large gauge on the neighboring core.
    // First cap the divisor so it keeps all normal components in range. An
    // existing subnormal reduces the divisor to one and preserves its bits.
    let minimum = T::min_positive();
    let bound = values
        .flat_map(|&value| {
            let (real, imag) = value.widened_parts();
            [real.abs(), imag.abs()]
        })
        .filter(|&component| component > 0.0)
        .fold(minimum * scale, f64::min);
    let divisor = (bound / minimum).max(1.0);
    // Round down to an exactly representable power of two. Here divisor is
    // finite and at least one, so clearing its fraction leaves its exponent.
    f64::from_bits(divisor.to_bits() & f64::INFINITY.to_bits())
}

fn max_component<'a, T: StorageScalar>(mut values: impl Iterator<Item = &'a T>) -> Option<f64> {
    values.try_fold(0.0_f64, |largest, &value| {
        Some(largest.max(entry_max_component(value)?))
    })
}

fn entry_max_component<T: StorageScalar>(value: T) -> Option<f64> {
    let (real, imag) = value.widened_parts();
    (real.is_finite() && imag.is_finite()).then_some(real.abs().max(imag.abs()))
}

fn relative_squared_norm<'a, T: StorageScalar>(
    values: impl IntoIterator<Item = &'a T>,
    scale: f64,
) -> f64 {
    values
        .into_iter()
        .map(|&value| {
            let (real, imag) = value.widened_parts();
            let real = real / scale;
            let imag = imag / scale;
            real * real + imag * imag
        })
        .sum()
}

#[derive(Clone, Copy, Default)]
struct CandidateWeight {
    scale: f64,
    relative_sq: f64,
    log_weight: f64,
    scaled: f64,
}

fn conditional_weights<T: Scalar + StorageScalar>(
    core: &ColMajorArray<T>,
    prefix: &[T],
    candidates: &mut [T],
    weights: &mut [CandidateWeight],
) -> Result<(f64, f64), TreeTNOperationError> {
    let (left, site, right) = (core.shape()[0], core.shape()[1], core.shape()[2]);
    let mut max_log = f64::NEG_INFINITY;
    for (physical, (candidate, weight)) in candidates
        .chunks_exact_mut(right)
        .zip(weights.iter_mut())
        .enumerate()
    {
        // The left bond is contiguous in each column-major core slice. In the
        // scratch buffer, each candidate is contiguous along the right bond.
        for (r, value) in candidate.iter_mut().enumerate() {
            let start = left * (physical + site * r);
            let data = &core.data()[start..start + left];
            *value = prefix
                .iter()
                .zip(data)
                .fold(T::zero(), |sum, (&prefix, &entry)| sum + prefix * entry);
        }
        let scale = max_component(candidate.iter()).ok_or_else(|| {
            TreeTNOperationError::invalid_configuration(anyhow!(
                "candidate {physical} has a nonfinite component"
            ))
        })?;
        if scale == 0.0 {
            *weight = CandidateWeight {
                log_weight: f64::NEG_INFINITY,
                ..CandidateWeight::default()
            };
            continue;
        }
        let relative_sq = relative_squared_norm(candidate.iter(), scale);
        let log_weight = 2.0 * scale.ln() + relative_sq.ln();
        if !log_weight.is_finite() {
            return Err(TreeTNOperationError::invalid_configuration(anyhow!(
                "candidate {physical} has a nonfinite log weight"
            )));
        }
        *weight = CandidateWeight {
            scale,
            relative_sq,
            log_weight,
            scaled: 0.0,
        };
        max_log = max_log.max(log_weight);
    }
    if !max_log.is_finite() {
        return Err(TreeTNOperationError::invalid_configuration(anyhow!(
            "conditional distribution has no positive candidates"
        )));
    }
    let mut total = 0.0;
    for weight in weights {
        weight.scaled = (weight.log_weight - max_log).exp();
        total += weight.scaled;
    }
    if !total.is_finite() || total <= 0.0 {
        return Err(TreeTNOperationError::invalid_configuration(anyhow!(
            "conditional distribution does not have finite positive mass"
        )));
    }
    Ok((max_log, total))
}

fn select_positive(weights: impl IntoIterator<Item = f64>, target: f64) -> Option<usize> {
    let mut cumulative = 0.0;
    let mut last = None;
    for (index, weight) in weights.into_iter().enumerate() {
        if weight <= 0.0 {
            continue;
        }
        cumulative += weight;
        if target < cumulative {
            return Some(index);
        }
        last = Some(index);
    }
    // Floating-point rounding can put the target at the upper endpoint.
    last
}

fn normalize_prefix<T: Scalar>(prefix: &mut [T], candidate: &[T], weight: CandidateWeight) {
    let norm = weight.relative_sq.sqrt();
    for (value, &entry) in prefix.iter_mut().zip(candidate) {
        *value = entry.div_real(weight.scale).div_real(norm);
    }
}

#[cfg(test)]
mod tests;
