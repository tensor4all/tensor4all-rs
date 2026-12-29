//! Random probe generation and column-major probe batches for SRC.
//!
//! Provenance: the Khatri--Rao construction and the `A * Omega` sketch are
//! derived from Algorithm 1 and Section 2.2 of Camaño--Epperly--Tropp,
//! [arXiv:2504.06475](https://arxiv.org/abs/2504.06475), especially the
//! `Omega^(1) odot ... odot Omega^(n)` definition. The incremental column and
//! environment conventions were cross-checked against
//! `chriscamano/RandomMPOMPS/code/tensornetwork/contraction.py`,
//! `random_contraction` (lines 82--353) and `random_contraction_inc`
//! (lines 357--593). The separate A/B probe partition is required by
//! tensor4all-rs issue #563 comment 5396107820. The paper uses Gaussian probe
//! vectors; scaling each one to a fixed length (#1870), batch retention,
//! deterministic seeding, and error handling are repository choices; the audit
//! marks unsupported choices `[AI-Supplied]`.

use anyhow::{Context, Result};
use petgraph::unionfind::UnionFind;
use rand::Rng;
#[cfg(test)]
use rand::SeedableRng;
#[cfg(test)]
use rand_chacha::ChaCha8Rng;
use rustc_hash::{FxHashMap, FxHashSet};
use std::hash::Hash;
use tensor4all_core::{IndexLike, TensorLike};
#[cfg(test)]
use tensor4all_tensorbackend::ExecutionContext;

mod execution;
pub(super) use execution::{ContextSrcOps, SrcCenterOps, SrcOps};

use super::src_sum::{Cancellation, SketchBatch, SumNorms};
use super::{SrcOptions, TreeTN};
use crate::algorithm::CanonicalForm;

/// Reusable random probe columns indexed by physical tensor legs.
///
/// One probe is the product over the indices of one vector per index. Each
/// vector has a uniformly random direction and the fixed length `sqrt(dim)`, so
/// its second moment is the identity, as for a standard Gaussian vector. The
/// length is fixed because the lengths of Gaussian vectors multiply: the size of
/// the product then varies over many orders of magnitude on a long network, and
/// most probes hardly see a localized part of the function (#1870).
///
/// For each index, coefficients are stored as a column-major `dim × width`
/// matrix. Extending the bank advances one persistent RNG and appends columns,
/// so an adaptive run observes exactly the same prefix as a fixed-width run
/// with the same seed and index order.
pub(super) struct ProbeBank<I, R> {
    indices: Vec<I>,
    coefficients: FxHashMap<I, Vec<f64>>,
    rng: R,
    width: usize,
}

#[cfg(test)]
impl<I> ProbeBank<I, ChaCha8Rng>
where
    I: IndexLike,
{
    #[cfg(test)]
    pub(super) fn from_seed(indices: Vec<I>, width: usize, seed: u64) -> Result<Self> {
        Self::new(indices, width, ChaCha8Rng::seed_from_u64(seed))
    }
}

impl<I, R> ProbeBank<I, R>
where
    I: IndexLike,
    R: Rng,
{
    /// Construct a bank with `width` random columns from `rng`.
    pub(super) fn new(indices: Vec<I>, width: usize, rng: R) -> Result<Self> {
        if width == 0 {
            anyhow::bail!("SRC probe bank width must be at least 1");
        }
        let mut seen = FxHashSet::with_capacity_and_hasher(indices.len(), Default::default());
        let mut coefficients =
            FxHashMap::with_capacity_and_hasher(indices.len(), Default::default());
        for index in &indices {
            if index.dim() == 0 {
                anyhow::bail!("SRC probe index {:?} has zero dimension", index);
            }
            if !seen.insert(index.clone()) {
                anyhow::bail!("SRC probe index {:?} occurs more than once", index);
            }
            let capacity = index
                .dim()
                .checked_mul(width)
                .ok_or_else(|| anyhow::anyhow!("SRC probe bank size overflow"))?;
            coefficients.insert(index.clone(), Vec::with_capacity(capacity));
        }

        let mut bank = Self {
            indices,
            coefficients,
            rng,
            width: 0,
        };
        bank.extend_to(width)?;
        Ok(bank)
    }
}

impl<I, R> ProbeBank<I, R>
where
    I: IndexLike,
{
    /// Return the number of columns currently stored in the bank.
    pub(super) fn width(&self) -> usize {
        self.width
    }

    /// Return the column-major coefficient matrix for one physical index.
    pub(super) fn coefficients(&self, index: &I) -> Option<&[f64]> {
        self.coefficients.get(index).map(Vec::as_slice)
    }

    /// Return the probe vector of one column for an index.
    pub(super) fn column(&self, index: &I, column: usize) -> Result<&[f64]> {
        if column >= self.width {
            anyhow::bail!(
                "SRC probe column {} is outside width {}",
                column,
                self.width
            );
        }
        let values = self
            .coefficients
            .get(index)
            .ok_or_else(|| anyhow::anyhow!("SRC probe index is missing from bank"))?;
        let start = column
            .checked_mul(index.dim())
            .ok_or_else(|| anyhow::anyhow!("SRC probe column offset overflow"))?;
        let end = start
            .checked_add(index.dim())
            .ok_or_else(|| anyhow::anyhow!("SRC probe column end overflow"))?;
        values
            .get(start..end)
            .ok_or_else(|| anyhow::anyhow!("SRC probe column storage is inconsistent"))
    }
}

impl<I, R> ProbeBank<I, R>
where
    I: IndexLike,
    R: Rng,
{
    /// Append random columns until the bank reaches `target_width`.
    pub(super) fn extend_to(&mut self, target_width: usize) -> Result<()> {
        if target_width <= self.width {
            return Ok(());
        }

        for _ in self.width..target_width {
            for index in &self.indices {
                let values = self
                    .coefficients
                    .get_mut(index)
                    .ok_or_else(|| anyhow::anyhow!("SRC probe index is missing from bank"))?;
                let start = values.len();
                values.extend((0..index.dim()).map(|_| standard_normal(&mut self.rng)));
                scale_to_probe_length(&mut values[start..]);
            }
        }
        self.width = target_width;
        Ok(())
    }
}

/// Scale one probe vector to the length `sqrt(dim)`, keeping its direction.
///
/// A one-dimensional vector becomes `+1` or `-1`. A zero vector has no
/// direction and becomes the all-ones vector, which has the same length.
fn scale_to_probe_length(vector: &mut [f64]) {
    let norm = vector.iter().map(|value| value * value).sum::<f64>().sqrt();
    if norm == 0.0 {
        vector.fill(1.0);
        return;
    }
    let scale = (vector.len() as f64).sqrt() / norm;
    vector.iter_mut().for_each(|value| *value *= scale);
}

fn standard_normal<R: Rng + ?Sized>(rng: &mut R) -> f64 {
    let u1 = rng.random::<f64>().max(f64::MIN_POSITIVE);
    let u2 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

fn single_probe<T, R>(index: &T::Index, probes: &ProbeBank<T::Index, R>, column: usize) -> Result<T>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq,
{
    let data = probes.column(index, column)?.to_vec();
    T::from_dense(vec![index.clone()], data)
        .map_err(|error| anyhow::anyhow!("contract_src: probe construction failed: {error}"))
}

#[cfg(test)]
pub(super) fn probe_batch_tensors<T, R>(
    outputs: &[T::Index],
    probes: &ProbeBank<T::Index, R>,
    first_column: usize,
    width: usize,
    batch: &T::Index,
    context: &ExecutionContext,
) -> Result<Vec<T>>
where
    T: TensorLike,
    R: Rng,
{
    probe_batch_tensors_using(
        outputs,
        probes,
        first_column,
        width,
        batch,
        &ContextSrcOps(context),
    )
}

/// Build one probe batch with the supplied numerical operations.
fn single_probe_batch<T, R>(
    index: &T::Index,
    probes: &ProbeBank<T::Index, R>,
    first_column: usize,
    width: usize,
    batch: &T::Index,
    ops: &dyn SrcOps<T>,
) -> Result<T>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq,
{
    let capacity = index
        .dim()
        .checked_mul(width)
        .ok_or_else(|| anyhow::anyhow!("contract_src: probe batch size overflow"))?;
    let end_column = first_column
        .checked_add(width)
        .ok_or_else(|| anyhow::anyhow!("contract_src: probe batch column range overflow"))?;
    let mut data = Vec::with_capacity(capacity);
    for column in first_column..end_column {
        data.extend_from_slice(probes.column(index, column)?);
    }
    ops.dense(vec![index.clone(), batch.clone()], data)
        .map_err(|error| anyhow::anyhow!("contract_src: probe batch construction failed: {error}"))
}

/// Build probe batches in the storage selected by `ops`.
pub(super) fn probe_batch_tensors_using<T, R>(
    outputs: &[T::Index],
    probes: &ProbeBank<T::Index, R>,
    first_column: usize,
    width: usize,
    batch: &T::Index,
    ops: &dyn SrcOps<T>,
) -> Result<Vec<T>>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq,
{
    if width == 0 || batch.dim() != width {
        anyhow::bail!(
            "contract_src: probe batch dimension {} does not match width {}",
            batch.dim(),
            width
        );
    }
    outputs
        .iter()
        .map(|index| single_probe_batch::<T, R>(index, probes, first_column, width, batch, ops))
        .collect()
}

/// Return the checked product of a list of index dimensions.
pub(super) fn product_dim<I: IndexLike>(indices: &[I]) -> Result<usize> {
    indices.iter().try_fold(1usize, |size, index| {
        size.checked_mul(index.dim())
            .ok_or_else(|| anyhow::anyhow!("contract_src: output dimension overflow"))
    })
}

/// Contract two local operands with one independent probe per surviving leg.
///
/// Keeping the probes as separate one-index tensors is the factorized
/// MPO--MPO path from the paper: the shared physical leg is contracted between
/// the operands without first constructing a fused `d^2` local product.
pub(super) fn probed_site_pair<T, R>(
    tensor_a: &T,
    tensor_b: &T,
    outputs: &[T::Index],
    probes: &ProbeBank<T::Index, R>,
    column: usize,
) -> Result<T>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq,
{
    let probe_tensors = outputs
        .iter()
        .map(|index| single_probe::<T, R>(index, probes, column))
        .collect::<Result<Vec<_>>>()?;
    let (a_probes, b_probes) = partition_probes(tensor_a, tensor_b, outputs, &probe_tensors)?;
    let probed_a = contract_operand_with_probes(tensor_a, &a_probes)?;
    let probed_b = contract_operand_with_probes(tensor_b, &b_probes)?;
    crate::treetn::contract_or_outer_product(&probed_a, &probed_b).map_err(|error| {
        anyhow::anyhow!("contract_src: factorized probe contraction failed: {error}")
    })
}

/// Context-scoped batched probed site pair.
// INVARIANT: this test helper forwards the same probe window and retained batch axis.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(super) fn probed_site_pair_batch_range<T, R>(
    tensor_a: &T,
    tensor_b: &T,
    outputs: &[T::Index],
    probes: &ProbeBank<T::Index, R>,
    first_column: usize,
    width: usize,
    batch: &T::Index,
    context: &ExecutionContext,
) -> Result<T>
where
    T: TensorLike,
    R: Rng,
{
    probed_site_pair_batch_range_using(
        tensor_a,
        tensor_b,
        outputs,
        probes,
        first_column,
        width,
        batch,
        &ContextSrcOps(context),
    )
}

// INVARIANT: the probe window and retained batch axis are passed unchanged.
#[allow(clippy::too_many_arguments)]
pub(super) fn probed_site_pair_batch_range_using<T, R>(
    tensor_a: &T,
    tensor_b: &T,
    outputs: &[T::Index],
    probes: &ProbeBank<T::Index, R>,
    first_column: usize,
    width: usize,
    batch: &T::Index,
    ops: &dyn SrcOps<T>,
) -> Result<T>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq,
{
    if width == 0 || batch.dim() != width {
        anyhow::bail!(
            "contract_src: probe batch dimension {} does not match width {}",
            batch.dim(),
            width
        );
    }
    if outputs.is_empty() {
        let local = ops.pair(tensor_a, tensor_b).map_err(|error| {
            anyhow::anyhow!("contract_src: scalar local pair contraction failed: {error}")
        })?;
        let batch_values = ops.ones(std::slice::from_ref(batch)).map_err(|error| {
            anyhow::anyhow!("contract_src: scalar probe batch construction failed: {error}")
        })?;
        return ops.outer(&local, &batch_values).map_err(|error| {
            anyhow::anyhow!("contract_src: scalar probe batch broadcast failed: {error}")
        });
    }
    let probe_tensors =
        probe_batch_tensors_using(outputs, probes, first_column, width, batch, ops)?;
    let (a_probes, b_probes) = partition_probes(tensor_a, tensor_b, outputs, &probe_tensors)?;
    let probed_a = contract_operand_batched(tensor_a, &a_probes, batch, ops)?;
    let probed_b = contract_operand_batched(tensor_b, &b_probes, batch, ops)?;
    contract_retaining_using(&[&probed_a, &probed_b], batch, ops)
}

/// Contract a left environment into an MPO-MPO site pair before joining the
/// two local operands.
// INVARIANT: this is the unbatched counterpart of
// `contract_prefix_with_probed_site_pair_batch_range`; the ordering mirrors
// the reference `env @ psi[j]` then `H[j] @ ...` contractions and avoids
// materializing both local virtual bonds before the left environment reduces
// them.
pub(super) fn contract_prefix_with_site_pair<T>(prefix: &T, tensor_a: &T, tensor_b: &T) -> Result<T>
where
    T: TensorLike,
{
    let after_a = T::contract(&[prefix, tensor_a])
        .map_err(|error| anyhow::anyhow!("contract_src: prefix-A contraction failed: {error}"))?;
    T::contract(&[&after_a, tensor_b])
        .map_err(|error| anyhow::anyhow!("contract_src: prefix-B contraction failed: {error}"))
}

/// Contract an unbatched left environment into a probed MPO-MPO site pair.
// INVARIANT: this is the single-column counterpart of
// `contract_prefix_with_probed_site_pair_batch_range`. It follows the same
// environment-first ordering while retaining the independent probe vectors
// on the local output legs.
pub(super) fn contract_prefix_with_probed_site_pair<T, R>(
    prefix: &T,
    tensor_a: &T,
    tensor_b: &T,
    outputs: &[T::Index],
    probes: &ProbeBank<T::Index, R>,
    column: usize,
) -> Result<T>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq,
{
    let probe_tensors = outputs
        .iter()
        .map(|index| single_probe::<T, R>(index, probes, column))
        .collect::<Result<Vec<_>>>()?;
    let (a_probes, b_probes) = partition_probes(tensor_a, tensor_b, outputs, &probe_tensors)?;
    let mut result = T::contract(&[prefix, tensor_a])
        .map_err(|error| anyhow::anyhow!("contract_src: prefix-A contraction failed: {error}"))?;
    result = contract_operand_with_probes(&result, &a_probes)?;
    result = T::contract(&[&result, tensor_b])
        .map_err(|error| anyhow::anyhow!("contract_src: prefix-B contraction failed: {error}"))?;
    contract_operand_with_probes(&result, &b_probes)
}

/// Context-scoped batched probed prefix contraction.
// INVARIANT: this test helper forwards the same probe window and retained batch axis.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(super) fn contract_prefix_with_probed_site_pair_batch_range<T, R>(
    prefix: &T,
    tensor_a: &T,
    tensor_b: &T,
    outputs: &[T::Index],
    probes: &ProbeBank<T::Index, R>,
    first_column: usize,
    width: usize,
    batch: &T::Index,
    context: &ExecutionContext,
) -> Result<T>
where
    T: TensorLike,
    R: Rng,
{
    contract_prefix_with_probed_site_pair_batch_range_using(
        prefix,
        tensor_a,
        tensor_b,
        outputs,
        probes,
        first_column,
        width,
        batch,
        &ContextSrcOps(context),
    )
}

// INVARIANT: the probe window and retained batch axis are passed unchanged.
#[allow(clippy::too_many_arguments)]
pub(super) fn contract_prefix_with_probed_site_pair_batch_range_using<T, R>(
    prefix: &T,
    tensor_a: &T,
    tensor_b: &T,
    outputs: &[T::Index],
    probes: &ProbeBank<T::Index, R>,
    first_column: usize,
    width: usize,
    batch: &T::Index,
    ops: &dyn SrcOps<T>,
) -> Result<T>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq,
{
    if width == 0 || batch.dim() != width {
        anyhow::bail!(
            "contract_src: probe batch dimension {} does not match width {}",
            batch.dim(),
            width
        );
    }
    let probe_tensors =
        probe_batch_tensors_using(outputs, probes, first_column, width, batch, ops)?;
    let (a_probes, b_probes) = partition_probes(tensor_a, tensor_b, outputs, &probe_tensors)?;

    let mut a_factors = Vec::with_capacity(a_probes.len() + 2);
    a_factors.push(tensor_a);
    a_factors.push(prefix);
    a_factors.extend(a_probes.iter().copied());
    let result = contract_retaining_using(&a_factors, batch, ops)
        .map_err(|error| anyhow::anyhow!("contract_src: prefix-A contraction failed: {error}"))?;

    let mut b_factors = Vec::with_capacity(b_probes.len() + 2);
    b_factors.push(tensor_b);
    b_factors.push(&result);
    b_factors.extend(b_probes.iter().copied());
    contract_retaining_using(&b_factors, batch, ops)
        .map_err(|error| anyhow::anyhow!("contract_src: prefix-B contraction failed: {error}"))
}

/// Width of the segment that a growing cache appends at column `start` to serve
/// a request that ends at `requested_end`.
///
/// Only the first segment may be narrower than `batch_size`; the others stay on
/// the rank-increment grid.
pub(super) fn next_segment_width(start: usize, batch_size: usize, requested_end: usize) -> usize {
    if start == 0 {
        batch_size.min(requested_end)
    } else {
        batch_size
    }
}

/// Number of columns a cache of `cached` columns holds after it has served
/// `[start, start + width)` in the segments of [`next_segment_width`].
pub(super) fn width_after_request(
    cached: usize,
    batch_size: usize,
    start: usize,
    width: usize,
) -> Result<usize> {
    let requested_end = start
        .checked_add(width)
        .ok_or_else(|| anyhow::anyhow!("contract_src: requested probe range overflows"))?;
    let mut total = cached;
    while total < requested_end {
        total = total
            .checked_add(next_segment_width(total, batch_size, requested_end))
            .ok_or_else(|| anyhow::anyhow!("contract_src: cached probe range overflows"))?;
    }
    Ok(total)
}

/// Return columns `[start, start + width)` of a batch that is cached as
/// consecutive `segments`, each a tensor with its own batch index.
///
/// A range that is exactly one segment is returned as it is. Otherwise each
/// segment the range cuts gives its columns in one `index_select`, and one
/// `concatenate` joins the pieces, so a column is copied a bounded number of
/// times whatever the width of its segment (#1883). The batch axis stays where
/// the segments have it.
pub(super) fn batch_range_from_segments<'a, T>(
    segments: impl IntoIterator<Item = (&'a T, &'a T::Index)>,
    start: usize,
    width: usize,
    ops: &dyn SrcOps<T>,
) -> Result<(T, T::Index)>
where
    T: TensorLike + 'a,
    T::Index: IndexLike + 'a,
{
    let end = start
        .checked_add(width)
        .ok_or_else(|| anyhow::anyhow!("probe range overflows"))?;
    let mut pieces = Vec::new();
    let mut found = 0;
    let mut segment_start = 0usize;
    for (tensor, batch) in segments {
        let segment_end = segment_start
            .checked_add(batch.dim())
            .ok_or_else(|| anyhow::anyhow!("cached segment range overflows"))?;
        let columns = segment_start.max(start)..segment_end.min(end);
        if !columns.is_empty() {
            found += columns.len();
            pieces.push(if columns.len() == batch.dim() {
                (tensor.clone(), batch.clone())
            } else {
                let positions = columns
                    .map(|column| column - segment_start)
                    .collect::<Vec<_>>();
                let target = T::Index::new_link(positions.len())?;
                let piece = ops.index_select(tensor, batch, target.clone(), &positions)?;
                (piece, target)
            });
        }
        segment_start = segment_end;
    }
    anyhow::ensure!(
        width > 0 && found == width,
        "cached segments hold {found} of the {width} requested columns"
    );
    if pieces.len() > 1 {
        let tensors = pieces.iter().map(|(tensor, _)| tensor).collect::<Vec<_>>();
        let sources = pieces
            .iter()
            .map(|(_, batch)| batch.clone())
            .collect::<Vec<_>>();
        let batch = T::Index::new_link(width)?;
        return Ok((ops.concatenate(&tensors, &sources, batch.clone())?, batch));
    }
    pieces
        .pop()
        .ok_or_else(|| anyhow::anyhow!("cached segments hold no requested column"))
}

/// Partition local probes by the MPO operand carrying their external index.
///
/// This explicit partition is important for MPO--MPO SRC. It makes the
/// factorized contraction order visible: each probe is contracted into its own
/// operand before the two operands are contracted along their shared physical
/// and virtual legs.
fn partition_probes<'a, T>(
    tensor_a: &T,
    tensor_b: &T,
    outputs: &[T::Index],
    probes: &'a [T],
) -> Result<(Vec<&'a T>, Vec<&'a T>)>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq,
{
    if outputs.len() != probes.len() {
        anyhow::bail!(
            "contract_src: {} local outputs but {} local probes",
            outputs.len(),
            probes.len()
        );
    }
    let a_indices = tensor_a.external_indices();
    let b_indices = tensor_b.external_indices();
    let mut a_probes = Vec::new();
    let mut b_probes = Vec::new();
    for (index, probe) in outputs.iter().zip(probes) {
        let in_a = a_indices.iter().any(|candidate| candidate == index);
        let in_b = b_indices.iter().any(|candidate| candidate == index);
        match (in_a, in_b) {
            (true, false) => a_probes.push(probe),
            (false, true) => b_probes.push(probe),
            (false, false) => anyhow::bail!(
                "contract_src: local output index {:?} is absent from both MPO operands",
                index
            ),
            (true, true) => anyhow::bail!(
                "contract_src: local output index {:?} is shared by both MPO operands",
                index
            ),
        }
    }
    Ok((a_probes, b_probes))
}

/// Contract one MPO operand with its unbatched probes.
fn contract_operand_with_probes<T>(operand: &T, probes: &[&T]) -> Result<T>
where
    T: TensorLike,
{
    if probes.is_empty() {
        return Ok(operand.clone());
    }
    let mut factors = Vec::with_capacity(probes.len() + 1);
    factors.push(operand);
    factors.extend(probes.iter().copied());
    T::contract(&factors)
        .map_err(|error| anyhow::anyhow!("contract_src: operand probe contraction failed: {error}"))
}

fn contract_operand_batched<T: TensorLike>(
    operand: &T,
    probes: &[&T],
    batch: &T::Index,
    ops: &dyn SrcOps<T>,
) -> Result<T> {
    let mut result = operand.clone();
    for probe in probes {
        result = contract_retaining_using(&[&result, *probe], batch, ops)?;
    }
    Ok(result)
}

/// Contract two local operands with additional tensor-network factors.
///
/// With no additional factor the pair itself may be an intentional
/// disconnected product: a site-free node's two local operands carry only
/// distinct bond indices and share nothing, so the explicit outer product of
/// [`contract_or_outer_product`](crate::treetn::contract_or_outer_product) is
/// used. An environment or projection may touch only one operand; independent
/// components are joined explicitly after each connected contraction.
pub(super) fn contract_site_pair<T: TensorLike>(
    tensor_a: &T,
    tensor_b: &T,
    extra: &[&T],
) -> Result<T> {
    contract_site_pair_using(tensor_a, tensor_b, extra, &execution::GlobalSrcOps)
}

pub(super) fn contract_site_pair_using<T>(
    tensor_a: &T,
    tensor_b: &T,
    extra: &[&T],
    ops: &dyn SrcOps<T>,
) -> Result<T>
where
    T: TensorLike,
{
    if extra.is_empty() {
        return ops.pair(tensor_a, tensor_b).map_err(|error| {
            anyhow::anyhow!("contract_src: local pair contraction failed: {error}")
        });
    }
    let mut factors = Vec::with_capacity(2 + extra.len());
    factors.push(tensor_a);
    factors.push(tensor_b);
    factors.extend(extra.iter().copied());
    contract_components_using(&factors, None, ops)
        .map_err(|error| anyhow::anyhow!("contract_src: local pair contraction failed: {error}"))
}

/// Contract local SRC factors, explicitly joining independent components.
///
/// A one-sided output leaf can leave the other operand disconnected from the
/// probes or projection. Split by contractable legs and the optional retained
/// batch leg, contract each component, then take their outer product. All
/// factors carrying `batch` belong to one component, so their columns are
/// matched elementwise, never cross-multiplied. Component planning scans local
/// index metadata; tensor arithmetic stays in the owning backend.
#[cfg(test)]
pub(super) fn contract_components<T: TensorLike>(
    tensors: &[&T],
    batch: Option<&T::Index>,
) -> Result<T> {
    contract_components_using(tensors, batch, &execution::GlobalSrcOps)
}

pub(super) fn contract_components_using<T>(
    tensors: &[&T],
    batch: Option<&T::Index>,
    ops: &dyn SrcOps<T>,
) -> Result<T>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq,
{
    if tensors.is_empty() {
        anyhow::bail!("contract_src: local contraction has no factors");
    }
    let mut components = UnionFind::new(tensors.len());
    let mut first_factor = FxHashMap::<T::Index, usize>::default();
    for (position, tensor) in tensors.iter().enumerate() {
        for index in tensor.external_indices() {
            let conjugate = index.conj();
            if index.is_contractable(&conjugate) {
                if let Some(&other) = first_factor.get(&conjugate) {
                    components.union(position, other);
                }
            }
            if batch == Some(&index) {
                if let Some(&other) = first_factor.get(&index) {
                    components.union(position, other);
                }
            }
            first_factor.entry(index).or_insert(position);
        }
    }
    let initial_component = if let Some(batch) = batch {
        let batch_factor = first_factor.get(batch).copied().ok_or_else(|| {
            anyhow::anyhow!("contract_src: batched contraction has no batch index")
        })?;
        components.find(batch_factor)
    } else {
        components.find(0)
    };
    let mut groups = vec![Vec::new(); tensors.len()];
    for (position, tensor) in tensors.iter().enumerate() {
        groups[components.find(position)].push(*tensor);
    }
    let retained = batch.map(std::slice::from_ref).unwrap_or(&[]);
    let mut result = ops
        .retaining(&groups[initial_component], retained)
        .context("contract_src: component contraction failed")?;
    for (component, factors) in groups.into_iter().enumerate() {
        if component == initial_component || factors.is_empty() {
            continue;
        }
        let contracted = ops
            .contract(&factors)
            .context("contract_src: component contraction failed")?;
        result = ops
            .outer(&result, &contracted)
            .context("contract_src: component outer product failed")?;
    }
    Ok(result)
}

/// Largest number of column blocks in one projection.
///
/// Joining the blocks needs the result twice, so blocks whose workspace is
/// already smaller than the result do not lower the peak further.
const MAX_PROJECTION_BLOCKS: usize = 8;

/// Elements of the result below which a projection is not divided further.
const MIN_PROJECTION_BLOCK_ELEMENTS: usize = 1 << 20;

/// Number of column blocks for a projection onto `columns` columns whose
/// result has `elements` elements.
fn projection_blocks(elements: usize, columns: usize) -> usize {
    (elements / MIN_PROJECTION_BLOCK_ELEMENTS)
        .clamp(1, MAX_PROJECTION_BLOCKS)
        .min(columns.max(1))
}

/// Project the local factors `sources` of every term on the shared `factor`,
/// whose columns are labelled by `cap`.
///
/// The projection is linear in the columns of `factor`. A large one is computed
/// for one block of columns at a time, so that neither its workspace nor the
/// conjugated copy of `factor` exists for all columns at once (#1917).
pub(super) fn project_terms_using<T: TensorLike>(
    sources: &[Vec<&T>],
    factor: &T,
    cap: &T::Index,
    ops: &dyn SrcOps<T>,
) -> Result<Vec<T>> {
    let mut elements = 0;
    for source in sources {
        elements = elements.max(projection_elements(source, factor)?);
    }
    let blocks = projection_blocks(elements, cap.dim());
    project_in_blocks(sources, factor, cap, blocks, ops)
}

/// Number of elements of the product of `source` and `factor`: the indices that
/// occur in one of the tensors only survive.
fn projection_elements<T: TensorLike>(source: &[&T], factor: &T) -> Result<usize> {
    let mut counts = FxHashMap::<T::Index, usize>::default();
    for index in factor.external_indices() {
        *counts.entry(index).or_default() += 1;
    }
    for index in source.iter().flat_map(|tensor| tensor.external_indices()) {
        *counts.entry(index).or_default() += 1;
    }
    counts
        .into_iter()
        .filter(|(_, count)| *count == 1)
        .try_fold(1usize, |size, (index, _)| size.checked_mul(index.dim()))
        .ok_or_else(|| anyhow::anyhow!("contract_src: projection size overflow"))
}

fn project_in_blocks<T: TensorLike>(
    sources: &[Vec<&T>],
    factor: &T,
    cap: &T::Index,
    blocks: usize,
    ops: &dyn SrcOps<T>,
) -> Result<Vec<T>> {
    let project = |source: &[&T], columns: &T| {
        let mut factors = source.to_vec();
        // After the two local operands, before the environments.
        factors.insert(source.len().min(2), columns);
        contract_components_using(&factors, None, ops)
    };
    if blocks <= 1 {
        let columns = ops.conjugate(factor)?;
        return sources
            .iter()
            .map(|source| project(source, &columns))
            .collect();
    }
    let mut block_caps = Vec::with_capacity(blocks);
    let mut parts = vec![Vec::with_capacity(blocks); sources.len()];
    let width = cap.dim().div_ceil(blocks);
    for start in (0..cap.dim()).step_by(width) {
        let positions = (start..cap.dim().min(start + width)).collect::<Vec<_>>();
        let block_cap = T::Index::new_link(positions.len())?;
        let columns = ops.index_select(factor, cap, block_cap.clone(), &positions)?;
        let columns = ops.conjugate(&columns)?;
        for (source, parts) in sources.iter().zip(&mut parts) {
            parts.push(project(source, &columns)?);
        }
        block_caps.push(block_cap.conj());
    }
    parts
        .into_iter()
        .map(|parts| {
            let parts = parts.iter().collect::<Vec<_>>();
            ops.concatenate(&parts, &block_caps, cap.conj())
        })
        .collect()
}

/// Contract SRC factors while retaining the batch index as the final axis.
#[cfg(test)]
pub(super) fn contract_retaining<T: TensorLike>(tensors: &[&T], batch: &T::Index) -> Result<T> {
    contract_retaining_using(tensors, batch, &execution::GlobalSrcOps)
}

pub(super) fn contract_retaining_using<T>(
    tensors: &[&T],
    batch: &T::Index,
    ops: &dyn SrcOps<T>,
) -> Result<T>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq,
{
    let result = contract_components_using(tensors, Some(batch), ops)?;
    let indices = result.external_indices();
    if indices.last() == Some(batch) {
        return Ok(result);
    }
    let mut trailing = indices
        .into_iter()
        .filter(|index| index != batch)
        .collect::<Vec<_>>();
    trailing.push(batch.clone());
    ops.permute(&result, &trailing)
        .map_err(|error| anyhow::anyhow!("contract_src: batch-axis permutation failed: {error}"))
}

/// Contract corresponding tensors at every named site once.
pub(super) fn site_operands<'a, T, V>(
    tn_a: &'a TreeTN<T, V>,
    tn_b: &'a TreeTN<T, V>,
    node: &V,
) -> Result<(&'a T, &'a T)>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    let node_a = tn_a
        .node_index(node)
        .ok_or_else(|| anyhow::anyhow!("contract_src: node is missing in A"))?;
    let node_b = tn_b
        .node_index(node)
        .ok_or_else(|| anyhow::anyhow!("contract_src: node is missing in B"))?;
    let tensor_a = tn_a
        .tensor(node_a)
        .ok_or_else(|| anyhow::anyhow!("contract_src: tensor is missing in A"))?;
    let tensor_b = tn_b
        .tensor(node_b)
        .ok_or_else(|| anyhow::anyhow!("contract_src: tensor is missing in B"))?;
    Ok((tensor_a, tensor_b))
}

pub(super) fn local_site_pairs<'a, T, V>(
    tn_a: &'a TreeTN<T, V>,
    tn_b: &'a TreeTN<T, V>,
    nodes: &[V],
) -> Result<Vec<(&'a T, &'a T)>>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    nodes
        .iter()
        .map(|node| site_operands(tn_a, tn_b, node))
        .collect()
}

/// Return the physical output indices of one local product tensor.
pub(super) fn local_output_indices<T, V>(
    tn_a: &TreeTN<T, V>,
    tn_b: &TreeTN<T, V>,
    node: &V,
) -> Result<Vec<T::Index>>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq,
    <T::Index as IndexLike>::Id: Ord,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let mut bonds = FxHashSet::default();
    for neighbor in tn_a.site_index_network().neighbors(node) {
        let edge = tn_a
            .edge_between(node, &neighbor)
            .ok_or_else(|| anyhow::anyhow!("contract_src: A edge is missing"))?;
        let bond = tn_a
            .bond_index(edge)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("contract_src: A bond is missing"))?;
        bonds.insert(bond);
    }
    for neighbor in tn_b.site_index_network().neighbors(node) {
        let edge = tn_b
            .edge_between(node, &neighbor)
            .ok_or_else(|| anyhow::anyhow!("contract_src: B edge is missing"))?;
        let bond = tn_b
            .bond_index(edge)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("contract_src: B bond is missing"))?;
        bonds.insert(bond);
    }
    let (tensor_a, tensor_b) = site_operands(tn_a, tn_b, node)?;
    // Order comes from each tensor's own `external_indices()` (fixed at
    // construction), not from `HashSet`/`sort_indices_deterministic`
    // iteration order: same-dimension legs are common, and
    // `sort_indices_deterministic` tie-breaks those by `Index::id()`, which
    // is drawn from a per-process, unseeded RNG (`generate_id()` in
    // tensor4all-core). That made this function's output order -- and thus
    // which physical leg `ProbeBank` assigns which random sketch column to
    // -- non-deterministic across process runs despite a fixed SRC seed. See
    // docs/worklogs/2026-08-30-src-probe-order-nondeterminism.md. `HashSet`s
    // below are only used for O(1) `contains` probes.
    let a_indices = tensor_a.external_indices();
    let b_indices = tensor_b.external_indices();
    let a_external: FxHashSet<_> = a_indices
        .iter()
        .filter(|index| !bonds.contains(*index))
        .cloned()
        .collect();
    let b_external: FxHashSet<_> = b_indices
        .iter()
        .filter(|index| !bonds.contains(*index))
        .cloned()
        .collect();
    let outputs = a_indices
        .into_iter()
        .filter(|index| a_external.contains(index) && !b_external.contains(index))
        .chain(
            b_indices
                .into_iter()
                .filter(|index| b_external.contains(index) && !a_external.contains(index)),
        )
        .collect::<Vec<_>>();
    Ok(outputs)
}

/// Select the fixed-width probe count used by the chain/tree schedule.
pub(super) fn fixed_probe_width(
    target_rank: usize,
    largest_output_dim: usize,
    final_svd: bool,
) -> usize {
    let requested = if final_svd {
        target_rank
            .saturating_mul(3)
            .div_ceil(2)
            .max(target_rank.saturating_add(10))
    } else {
        target_rank
    };
    requested.min(largest_output_dim)
}

/// Select the maximum sketch width for one local row space.
pub(super) fn maximum_site_width(
    target_rank: usize,
    row_dimension: usize,
    cut_dimension: usize,
    src_options: &SrcOptions,
) -> usize {
    if let Some(max_rank) = src_options.max_rank {
        max_rank.min(row_dimension).min(cut_dimension)
    } else {
        fixed_probe_width(target_rank, row_dimension, src_options.final_svd).min(cut_dimension)
    }
}

/// Return the initial adaptive probe width for a local sketch.
pub(super) fn initial_width(maximum_width: usize, src_options: &SrcOptions) -> usize {
    src_options.min_rank.min(maximum_width).max(1)
}

/// Batches in a row without a new direction after which an edge stops.
const IDLE_BATCHES: usize = 2;

/// Grow an adaptive sketch in batches using the supplied SRC operations.
///
/// `make_batch` must produce tensors accepted by `ops`, which factorizes the
/// growing sketch and estimates its error. `cancellation` collects the norms of
/// the terms and stops an edge at the rounding error of a sum that cancels.
///
/// The factorization drops a probe column if its remainder is rounding of that
/// column. This does not mean that the range is exhausted, because other probes
/// can see more (#1968). An edge stops when
///
/// - the estimate, which includes the dropped columns, meets the tolerance;
/// - the sketch has `maximum_width` columns, which is at most the number of rows; or
/// - [`IDLE_BATCHES`] batches in a row add no direction: the probes then show
///   nothing outside the basis in double precision.
///
/// An exactly zero sketch of a sum has no range. It gets one arbitrary unit
/// vector, so that the network stays connected; the sum there is zero.
// INVARIANT: all arguments describe one edge; the two callers name them.
#[allow(clippy::too_many_arguments)]
pub(super) fn factorize_probe_batches_using<T, F>(
    left_indices: &[T::Index],
    initial_width: usize,
    maximum_width: usize,
    src_options: &SrcOptions,
    label: &str,
    mut make_batch: F,
    cancellation: &mut Cancellation,
    ops: &dyn SrcOps<T>,
) -> Result<(T, T::Index)>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq,
    F: FnMut(usize, usize) -> Result<SketchBatch<T>>,
{
    if maximum_width == 0 {
        anyhow::bail!("contract_src: {label} has no usable probe columns");
    }
    let mut width = initial_width.min(maximum_width).max(1);
    let mut previous_width = 0;
    let mut previous = None;
    let rows = product_dim(left_indices)?;
    let mut sketch_norms = SumNorms::default();
    let mut previous_rank = 0;
    let mut idle_batches = 0;
    loop {
        let (batch_tensor, batch_index, batch_norms) =
            make_batch(previous_width, width - previous_width)?;
        sketch_norms = sketch_norms.joined(batch_norms);
        let (side, norms) = (rows.max(width), sketch_norms.per_column(width));
        let mut factorized = ops
            .factorize_batch(previous.take(), &batch_tensor, &batch_index, left_indices)
            .map_err(|error| anyhow::anyhow!("contract_src: {label} QR failed: {error}"))?;
        let rank = factorized.rank;
        idle_batches = if rank > previous_rank {
            0
        } else {
            idle_batches + 1
        };
        previous_rank = rank;
        let exhausted = rank == 0 || width == maximum_width || idle_batches == IDLE_BATCHES;
        let stop = if src_options.rtol.is_none() || exhausted {
            true
        } else {
            match ops.estimate(&mut factorized) {
                Ok(estimate) => {
                    cancellation.sketch_is_rounding(side, norms, estimate.error)
                        || estimate.error
                            <= src_options.atol + src_options.rtol.unwrap_or(0.0) * estimate.norm
                }
                Err(error) => {
                    return Err(anyhow::anyhow!(
                        "contract_src: {label} adaptive estimator unavailable: {error}"
                    ));
                }
            }
        };
        if !stop {
            previous_width = width;
            previous = Some(factorized);
            width = width
                .saturating_add(src_options.rank_increment)
                .min(maximum_width);
            continue;
        }
        cancellation.record(side, norms);
        if factorized.rank == 0 && cancellation.is_sum() {
            return unit_vector(left_indices, ops);
        }
        let factorized = ops
            .finish_batch(factorized, left_indices)
            .map_err(|error| anyhow::anyhow!("contract_src: {label} QR failed: {error}"))?;
        return Ok((factorized.left, factorized.bond_index));
    }
}

/// The first unit vector over `rows` with a cap index of dimension one.
fn unit_vector<T: TensorLike>(rows: &[T::Index], ops: &dyn SrcOps<T>) -> Result<(T, T::Index)> {
    let cap = T::Index::new_link(1)?;
    let mut data = vec![0.0; product_dim(rows)?];
    if let Some(first) = data.first_mut() {
        *first = 1.0;
    }
    let mut indices = rows.to_vec();
    indices.push(cap.clone());
    Ok((ops.dense(indices, data)?, cap))
}

/// Connect two result tensors through their single shared SRC cap index.
pub(super) fn connect_result_edge<T, V>(
    result: &mut TreeTN<T, V>,
    left: &V,
    right: &V,
) -> Result<()>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    let left_node = result
        .node_index(left)
        .ok_or_else(|| anyhow::anyhow!("contract_src: result left node is missing"))?;
    let right_node = result
        .node_index(right)
        .ok_or_else(|| anyhow::anyhow!("contract_src: result right node is missing"))?;
    let left_tensor = result
        .tensor(left_node)
        .ok_or_else(|| anyhow::anyhow!("contract_src: result left tensor is missing"))?;
    let right_tensor = result
        .tensor(right_node)
        .ok_or_else(|| anyhow::anyhow!("contract_src: result right tensor is missing"))?;
    let common = tensor4all_core::index_ops::common_inds::<T::Index>(
        &left_tensor.external_indices(),
        &right_tensor.external_indices(),
    );
    let bond = common
        .first()
        .ok_or_else(|| anyhow::anyhow!("contract_src: result edge has no connecting bond"))?;
    result.connect_internal(left_node, bond, right_node, bond)?;
    Ok(())
}

/// Record the canonical metadata for factors already produced by SRC QR.
///
/// SRC constructs every non-center factor as the isometric (`Q`) side of a QR
/// factorization directed towards `center`. Re-running the generic TreeTN
/// canonicalization sweep would factor the same tensors again, so this helper
/// only records that orientation. Each `(child, parent)` edge in `edges` is
/// recorded as pointing from `child` towards `parent`.
pub(super) fn mark_result_canonical<T, V>(
    result: &mut TreeTN<T, V>,
    center: &V,
    edges: &[(V, V)],
) -> Result<()>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    result
        .set_canonical_region([center.clone()])
        .map_err(|error| anyhow::anyhow!("contract_src: set canonical center failed: {error}"))?;
    for (child, parent) in edges {
        let edge = result
            .edge_between(child, parent)
            .ok_or_else(|| anyhow::anyhow!("contract_src: result canonical edge is missing"))?;
        result
            .set_edge_ortho_towards(edge, Some(parent.clone()))
            .map_err(|error| {
                anyhow::anyhow!("contract_src: set canonical edge direction failed: {error}")
            })?;
    }
    result.canonical_form = Some(CanonicalForm::Unitary);
    Ok(())
}

#[cfg(test)]
mod tests;
