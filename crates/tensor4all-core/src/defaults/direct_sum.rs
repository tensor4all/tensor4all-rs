//! Direct sum operations for tensors.
//!
//! This module provides functionality to compute the direct sum of tensors
//! along specified index pairs. The direct sum concatenates tensor data along
//! the paired indices, creating new indices with combined dimensions.
//! [`direct_sum`] combines two tensors; [`direct_sum_many`] combines any
//! number in one pass.
//!
//! Operands of different dense scalar types are promoted to their common type
//! before the block copy, with the same lattice the eager arithmetic uses:
//! `f32 -> f64`, `f32 -> Complex32`, `f64 -> Complex64` and
//! `Complex32 -> Complex64`.
//!
//! Host block copies are published in the first operand's owning runtime.
//! This existing host-copy path does not record derivatives of the direct sum.
//!
//! This module works with concrete types (`DynIndex`, `IdxTensor`) only.

use crate::defaults::DynIndex;
use crate::defaults::IdxTensorError;
use crate::index_like::IndexLike;
use crate::tensor::IdxTensor;
use anyhow::Result;
use num_traits::Zero;
use tensor4all_tensorbackend::TensorElement;

/// Compute the direct sum of two tensors along specified index pairs.
///
/// For tensors A and B with indices to be summed specified as pairs,
/// creates a new tensor C where each paired index has dimension = dim_A + dim_B.
/// Non-paired indices must match exactly between A and B.
///
/// # Arguments
///
/// * `a` - First tensor
/// * `b` - Second tensor
/// * `pairs` - Pairs of (a_index, b_index) to be summed. Each pair creates
///
///   a new index in the result with dimension = dim(a_index) + dim(b_index).
///
/// # Returns
///
/// A tuple of:
/// - The direct sum tensor
/// - The new indices created for the summed dimensions (one per pair)
///
/// # Errors
///
/// Returns [`IdxTensorError::ShapeMismatch`] when a non-paired index of either
/// operand is not a non-paired index of the other one (an index present on one
/// side only, or matching only in id but not in prime level or tags), and
/// [`IdxTensorError::Operation`] when `pairs` is empty, when a paired index is
/// missing or a common index differs in dimension, when a payload is not one
/// of `f32`, `f64`, `Complex32` or `Complex64`, or when the backend
/// construction fails. Operands of different dense types among those four are
/// promoted to their common type (`f32 + f64 -> f64`, `f32 + Complex32 ->
/// Complex32`, `f64 + Complex64 -> Complex64`, `f64 + Complex32 -> Complex64`);
/// the result has that promoted type.
///
/// # Example
///
/// ```
/// use tensor4all_core::{direct_sum, DynIndex, IdxTensor};
///
/// # fn main() -> anyhow::Result<()> {
/// let j = DynIndex::new_dyn(2);
/// let k = DynIndex::new_dyn(3);
///
/// let a = IdxTensor::from_dense(vec![j.clone()], vec![1.0, 2.0])?;
/// let b = IdxTensor::from_dense(vec![k.clone()], vec![3.0, 4.0, 5.0])?;
/// let (result, new_indices) = direct_sum(&a, &b, &[(j.clone(), k.clone())])?;
///
/// assert_eq!(new_indices.len(), 1);
/// assert_eq!(result.to_vec::<f64>()?, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
/// # Ok(())
/// # }
/// ```
pub fn direct_sum(
    a: &IdxTensor,
    b: &IdxTensor,
    pairs: &[(DynIndex, DynIndex)],
) -> std::result::Result<(IdxTensor, Vec<DynIndex>), IdxTensorError> {
    let Some(kind) = DenseKind::promoted(&[a, b]) else {
        return Err(IdxTensorError::Operation {
            operation: "direct_sum",
            source: std::sync::Arc::new(std::io::Error::other(
                "direct_sum supports only f32, f64, Complex32 and Complex64 dense payloads",
            )),
        });
    };
    if pairs.is_empty() {
        return Err(IdxTensorError::from(anyhow::anyhow!(
            "direct_sum requires at least one index pair"
        )));
    }
    direct_sum_dispatch(kind, &[a, b], Groups::Pairs(pairs))
}

/// Compute the direct sum of two dense host tensors on a caller-held explicit session.
///
/// The runtime-free counterpart of [`direct_sum`]: both operands are published
/// as compact host storage on `session`, then combined by the shared host
/// block-copy kernel without entering the process-global context or any eager
/// runtime. Operands of differing floating dtypes among `f32`, `f64`,
/// `Complex32`, and `Complex64` are promoted to their common type.
///
/// # Errors
///
/// Returns [`IdxTensorError::ShapeMismatch`] when non-paired indices do not
/// match between `a` and `b`, and [`IdxTensorError::Operation`] when `pairs` is
/// empty, when either operand is refused by session admission (tracked,
/// device-resident, diagonal/structured, non-floating dtype, or deferred
/// storage error), when a paired index is missing, when a common index differs
/// in dimension, or when result publication fails.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{direct_sum_on_session, DynIndex, IdxTensor};
/// use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
///
/// let j = DynIndex::new_dyn(2);
/// let k = DynIndex::new_dyn(3);
/// let a = IdxTensor::from_dense(vec![j.clone()], vec![1.0_f64, 2.0])?;
/// let b = IdxTensor::from_dense(vec![k.clone()], vec![3.0_f64, 4.0, 5.0])?;
/// let mut backend = CpuBackend::with_threads(1)?;
/// let mut session = Session::new(backend.engine_mut());
/// let (result, new_indices) = direct_sum_on_session(&mut session, &a, &b, &[(j, k)])?;
/// assert_eq!(new_indices.len(), 1);
/// assert_eq!(result.dense_host_values::<f64>()?, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn direct_sum_on_session(
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    a: &IdxTensor,
    b: &IdxTensor,
    pairs: &[(DynIndex, DynIndex)],
) -> std::result::Result<(IdxTensor, Vec<DynIndex>), IdxTensorError> {
    const OP: &str = "direct_sum_on_session";
    if pairs.is_empty() {
        return Err(IdxTensorError::operation(
            OP,
            anyhow::anyhow!("direct_sum requires at least one index pair"),
        ));
    }
    let a_compact = crate::defaults::contract_session::compact_on_session(OP, session, a)?;
    let b_compact = crate::defaults::contract_session::compact_on_session(OP, session, b)?;
    direct_sum(&a_compact, &b_compact, pairs)
}

/// Compute the direct sum of any number of tensors in one pass.
///
/// Each entry of `groups` lists one index per operand, in operand order, and
/// becomes one new index whose dimension is the sum of the group's
/// dimensions. Operand `i` occupies its own diagonal block, after the blocks
/// of operands `0..i`, and every other entry is zero. The indices of an
/// operand that belong to no group (its common indices) must be the same
/// set, with the same dimensions, for every operand. With two operands this
/// is [`direct_sum`] with `pairs[g] = (groups[g][0], groups[g][1])`.
///
/// Every result element is written once. A chain of binary [`direct_sum`]
/// calls copies the growing partial result at every step instead.
///
/// # Arguments
///
/// * `operands` - The tensors to combine; at least one. Each payload must be
///   `f32`, `f64`, `Complex32` or `Complex64`; differing types among those are
///   promoted to their common type as in [`direct_sum`].
/// * `groups` - The grouped indices; at least one group, each with exactly
///   `operands.len()` entries, entry `i` an index of operand `i`. An index of
///   an operand may appear in at most one group.
///
/// # Returns
///
/// A tuple of the direct-sum tensor and the new indices (one per group, in
/// `groups` order). The result's indices are `operands[0]`'s common indices in
/// its order, followed by the new indices; the payload is column-major.
///
/// # Errors
///
/// Returns [`IdxTensorError::ShapeMismatch`] when a common index of one
/// operand is not a common index of another one (an index present on one side
/// only, or matching only in id but not in prime level or tags), and
/// [`IdxTensorError::Operation`] when `operands` or `groups` is empty, when a
/// group does not have one index per operand, when a grouped index is missing
/// from its operand or appears in two groups, when a common index differs in
/// dimension, when a payload is not `f32`, `f64`, `Complex32` or `Complex64`,
/// when an operand tracks gradients, or when the backend construction fails.
///
/// # Example
///
/// ```
/// use tensor4all_core::{direct_sum_many, DynIndex, IdxTensor, IndexLike};
///
/// # fn main() -> anyhow::Result<()> {
/// let site = DynIndex::new_dyn(2);
/// let (b0, b1, b2) = (DynIndex::new_dyn(1), DynIndex::new_dyn(2), DynIndex::new_dyn(1));
///
/// let t0 = IdxTensor::from_dense(vec![site.clone(), b0.clone()], vec![1.0, 2.0])?;
/// let t1 = IdxTensor::from_dense(vec![site.clone(), b1.clone()], vec![3.0, 4.0, 5.0, 6.0])?;
/// let t2 = IdxTensor::from_dense(vec![b2.clone(), site.clone()], vec![7.0, 8.0])?;
/// let (result, new_indices) = direct_sum_many(&[&t0, &t1, &t2], &[vec![b0, b1, b2]])?;
///
/// // The common `site` index comes first, then the new bond of dimension 1 + 2 + 1.
/// assert_eq!(result.indices(), &[site, new_indices[0].clone()]);
/// assert_eq!(new_indices[0].dim(), 4);
/// assert_eq!(result.to_vec::<f64>()?, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
/// # Ok(())
/// # }
/// ```
pub fn direct_sum_many(
    operands: &[&IdxTensor],
    groups: &[Vec<DynIndex>],
) -> std::result::Result<(IdxTensor, Vec<DynIndex>), IdxTensorError> {
    if operands.is_empty() {
        return Err(IdxTensorError::from(anyhow::anyhow!(
            "direct_sum requires at least one operand"
        )));
    }
    let Some(kind) = DenseKind::promoted(operands) else {
        return Err(IdxTensorError::from(anyhow::anyhow!(
            "direct_sum supports only f32, f64, Complex32 and Complex64 dense payloads"
        )));
    };
    if groups.is_empty() {
        return Err(IdxTensorError::from(anyhow::anyhow!(
            "direct_sum requires at least one index group"
        )));
    }
    direct_sum_dispatch(kind, operands, Groups::Lists(groups))
}

/// Compute the direct sum of any number of tensors in one pass on a
/// caller-owned explicit [`Session`](tensor4all_tensorbackend::explicit::Session).
///
/// Identical to [`direct_sum_many`] except that each operand is compacted onto
/// host storage through `session` first so no call enters the process-global
/// execution backend.
///
/// # Arguments
///
/// * `session` - Caller-owned explicit execution session.
/// * `operands` - The tensors to combine; at least one.
/// * `groups` - The grouped indices; at least one group, each with one index
///   per operand in operand order.
///
/// # Returns
///
/// A tuple of the direct-sum tensor and the new indices (one per group, in
/// `groups` order).
///
/// # Errors
///
/// Returns [`IdxTensorError::ShapeMismatch`] or [`IdxTensorError::Operation`]
/// for the same validation and backend conditions as [`direct_sum_many`], or
/// [`IdxTensorError::Operation`] when compacting an operand on `session` fails.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{direct_sum_many_on_session, DynIndex, IdxTensor, IndexLike};
/// use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
///
/// let site = DynIndex::new_dyn(2);
/// let (b0, b1, b2) = (DynIndex::new_dyn(1), DynIndex::new_dyn(2), DynIndex::new_dyn(1));
/// let t0 = IdxTensor::from_dense(vec![site.clone(), b0.clone()], vec![1.0_f64, 2.0])?;
/// let t1 = IdxTensor::from_dense(vec![site.clone(), b1.clone()], vec![3.0_f64, 4.0, 5.0, 6.0])?;
/// let t2 = IdxTensor::from_dense(vec![b2.clone(), site.clone()], vec![7.0_f64, 8.0])?;
/// let mut backend = CpuBackend::with_threads(1)?;
/// let mut session = Session::new(backend.engine_mut());
/// let (result, new_indices) =
///     direct_sum_many_on_session(&mut session, &[&t0, &t1, &t2], &[vec![b0, b1, b2]])?;
/// assert_eq!(new_indices[0].dim(), 4);
/// assert_eq!(
///     result.dense_host_values::<f64>()?,
///     vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
/// );
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn direct_sum_many_on_session(
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    operands: &[&IdxTensor],
    groups: &[Vec<DynIndex>],
) -> std::result::Result<(IdxTensor, Vec<DynIndex>), IdxTensorError> {
    const OP: &str = "direct_sum_many_on_session";
    if operands.is_empty() {
        return Err(IdxTensorError::operation(
            OP,
            anyhow::anyhow!("direct_sum requires at least one operand"),
        ));
    }
    if groups.is_empty() {
        return Err(IdxTensorError::operation(
            OP,
            anyhow::anyhow!("direct_sum requires at least one index group"),
        ));
    }
    let mut compacted = Vec::with_capacity(operands.len());
    for operand in operands {
        compacted.push(crate::defaults::contract_session::compact_on_session(
            OP, session, operand,
        )?);
    }
    let compact_refs: Vec<&IdxTensor> = compacted.iter().collect();
    direct_sum_many(&compact_refs, groups)
}

/// The dense scalar types `direct_sum` supports.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DenseKind {
    F32,
    F64,
    C32,
    C64,
}

impl DenseKind {
    fn of(tensor: &IdxTensor) -> Option<Self> {
        if tensor.is_f64() {
            Some(Self::F64)
        } else if tensor.is_c64() {
            Some(Self::C64)
        } else if tensor.is_f32() {
            Some(Self::F32)
        } else if tensor.is_c32() {
            Some(Self::C32)
        } else {
            None
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::C32 => "Complex32",
            Self::C64 => "Complex64",
        }
    }

    fn index(self) -> usize {
        match self {
            Self::F32 => 0,
            Self::C32 => 1,
            Self::F64 => 2,
            Self::C64 => 3,
        }
    }

    /// The type two operands promote to, the same lattice the eager
    /// arithmetic uses: `f32 -> f64`, `f32 -> Complex32`, `f64 -> Complex64`
    /// and `Complex32 -> Complex64`.
    fn promote(self, other: Self) -> Self {
        const LATTICE: [[DenseKind; 4]; 4] = [
            [
                DenseKind::F32,
                DenseKind::C32,
                DenseKind::F64,
                DenseKind::C64,
            ],
            [
                DenseKind::C32,
                DenseKind::C32,
                DenseKind::C64,
                DenseKind::C64,
            ],
            [
                DenseKind::F64,
                DenseKind::C64,
                DenseKind::F64,
                DenseKind::C64,
            ],
            [
                DenseKind::C64,
                DenseKind::C64,
                DenseKind::C64,
                DenseKind::C64,
            ],
        ];
        LATTICE[self.index()][other.index()]
    }

    /// The common type of every operand, or `None` when one of them is not a
    /// supported dense type. `operands` is non-empty.
    fn promoted(operands: &[&IdxTensor]) -> Option<Self> {
        operands
            .iter()
            .try_fold(Self::of(operands[0])?, |kind, operand| {
                Some(kind.promote(Self::of(operand)?))
            })
    }
}

/// The promoted form of `operand`, or `None` when it already has `target`.
///
/// Promotion is applied before the block copy, so each operand is read once in
/// its own type and every copied value is exact in the target type. An operand
/// that already holds `target` is borrowed in place; no payload is cloned.
fn promoted_operand(operand: &IdxTensor, target: DenseKind) -> Result<Option<IdxTensor>> {
    use num_complex::{Complex32, Complex64};

    let source = DenseKind::of(operand).ok_or_else(|| {
        anyhow::anyhow!("direct_sum supports only f32, f64, Complex32 and Complex64 dense payloads")
    })?;
    if source == target {
        return Ok(None);
    }
    let indices = operand.indices().to_vec();
    let promoted = match (source, target) {
        (DenseKind::F32, DenseKind::F64) => IdxTensor::from_dense_like(
            operand,
            indices,
            operand.with_dense_slice::<f32, _>(|values| {
                values
                    .iter()
                    .map(|&value| value as f64)
                    .collect::<Vec<f64>>()
            })?,
        )?,
        (DenseKind::F32, DenseKind::C32) => IdxTensor::from_dense_like(
            operand,
            indices,
            operand.with_dense_slice::<f32, _>(|values| {
                values
                    .iter()
                    .map(|&value| Complex32::new(value, 0.0))
                    .collect::<Vec<Complex32>>()
            })?,
        )?,
        (DenseKind::F32, DenseKind::C64) => IdxTensor::from_dense_like(
            operand,
            indices,
            operand.with_dense_slice::<f32, _>(|values| {
                values
                    .iter()
                    .map(|&value| Complex64::new(value as f64, 0.0))
                    .collect::<Vec<Complex64>>()
            })?,
        )?,
        (DenseKind::F64, DenseKind::C64) => IdxTensor::from_dense_like(
            operand,
            indices,
            operand.with_dense_slice::<f64, _>(|values| {
                values
                    .iter()
                    .map(|&value| Complex64::new(value, 0.0))
                    .collect::<Vec<Complex64>>()
            })?,
        )?,
        (DenseKind::C32, DenseKind::C64) => IdxTensor::from_dense_like(
            operand,
            indices,
            operand.with_dense_slice::<Complex32, _>(|values| {
                values
                    .iter()
                    .map(|&value| Complex64::new(value.re as f64, value.im as f64))
                    .collect::<Vec<Complex64>>()
            })?,
        )?,
        (source, target) => {
            return Err(anyhow::anyhow!(
                "direct_sum cannot promote {} to {}",
                source.name(),
                target.name()
            ));
        }
    };
    Ok(Some(promoted))
}

/// Run the typed kernel for operands that share the dense type `kind`, with
/// non-empty `operands` and `groups`.
fn direct_sum_dispatch(
    kind: DenseKind,
    operands: &[&IdxTensor],
    groups: Groups<'_>,
) -> std::result::Result<(IdxTensor, Vec<DynIndex>), IdxTensorError> {
    if operands.iter().any(|operand| operand.tracks_grad()) {
        return Err(IdxTensorError::from(anyhow::anyhow!(
            "direct_sum does not support tracked tensors until an AD-preserving block path is available"
        )));
    }
    // Promote before the copy, and only the operands that need it: the common
    // same-type call borrows every operand and allocates nothing extra.
    let promoted = operands
        .iter()
        .map(|operand| promoted_operand(operand, kind))
        .collect::<Result<Vec<_>>>()?;
    let operands: Vec<&IdxTensor> = operands
        .iter()
        .zip(&promoted)
        .map(|(operand, promoted)| promoted.as_ref().unwrap_or(operand))
        .collect();
    match kind {
        DenseKind::F32 => direct_sum_typed::<f32>(&operands, groups),
        DenseKind::F64 => direct_sum_typed::<f64>(&operands, groups),
        DenseKind::C32 => direct_sum_typed::<num_complex::Complex32>(&operands, groups),
        DenseKind::C64 => direct_sum_typed::<num_complex::Complex64>(&operands, groups),
    }
    .map_err(IdxTensorError::from)
}

/// "first", "second", ... for operand `i` in error messages.
fn ordinal(i: usize) -> String {
    match i {
        0 => "first".to_string(),
        1 => "second".to_string(),
        2 => "third".to_string(),
        _ => format!("{}-th", i + 1),
    }
}

/// The grouped indices of a direct sum, read in place: the binary path's
/// pairs or the N-ary path's lists, without converting one into the other.
#[derive(Clone, Copy)]
enum Groups<'a> {
    Pairs(&'a [(DynIndex, DynIndex)]),
    Lists(&'a [Vec<DynIndex>]),
}

impl<'a> Groups<'a> {
    fn len(self) -> usize {
        match self {
            Groups::Pairs(pairs) => pairs.len(),
            Groups::Lists(lists) => lists.len(),
        }
    }

    /// Number of indices listed in group `g`.
    fn width(self, g: usize) -> usize {
        match self {
            Groups::Pairs(_) => 2,
            Groups::Lists(lists) => lists[g].len(),
        }
    }

    /// Operand `i`'s index of group `g`; `i < self.width(g)`.
    fn index(self, g: usize, i: usize) -> &'a DynIndex {
        match self {
            Groups::Pairs(pairs) if i == 0 => &pairs[g].0,
            Groups::Pairs(pairs) => &pairs[g].1,
            Groups::Lists(lists) => &lists[g][i],
        }
    }
}

/// Setup data for direct sum computation.
struct DirectSumSetup {
    /// Per operand: its dims, computed once.
    operand_dims: Vec<Vec<usize>>,
    /// Per operand: the position, in the operand's own index order, of each
    /// result axis (common indices, then the operand's index of each group).
    operand_axes: Vec<Vec<usize>>,
    /// Per operand: its own column-major strides.
    operand_strides: Vec<Vec<usize>>,
    result_indices: Vec<DynIndex>,
    result_dims: Vec<usize>,
    result_total: usize,
    new_indices: Vec<DynIndex>,
    n_common: usize,
}

fn setup_direct_sum(operands: &[&IdxTensor], groups: Groups<'_>) -> Result<DirectSumSetup> {
    use rustc_hash::{FxHashMap, FxHashSet};

    let n = operands.len();
    let operand_dims: Vec<Vec<usize>> = operands.iter().map(|operand| operand.dims()).collect();
    // Build maps from full index metadata to positions. Same-id indices that
    // differ by prime level or tags are distinct axes.
    let index_maps: Vec<FxHashMap<&DynIndex, usize>> = operands
        .iter()
        .map(|operand| {
            operand
                .indices
                .iter()
                .enumerate()
                .map(|(i, idx)| (idx, i))
                .collect()
        })
        .collect();

    // Build the set of grouped indices of every operand.
    let mut grouped: Vec<FxHashSet<&DynIndex>> = vec![FxHashSet::default(); n];
    for g in 0..groups.len() {
        if groups.width(g) != n {
            return Err(anyhow::anyhow!(
                "index group {g} has {} entries, expected one per operand ({n})",
                groups.width(g)
            ));
        }
        for (i, operand_grouped) in grouped.iter_mut().enumerate() {
            let idx = groups.index(g, i);
            if !index_maps[i].contains_key(idx) {
                return Err(anyhow::anyhow!(
                    "Index not found in {} tensor (direct_sum)",
                    ordinal(i)
                ));
            }
            if !operand_grouped.insert(idx) {
                return Err(anyhow::anyhow!(
                    "index {idx:?} of the {} tensor appears in two groups (direct_sum)",
                    ordinal(i)
                ));
            }
        }
    }

    // Identify common (non-grouped) indices. Every non-grouped index of an
    // operand must be a non-grouped index of every other one: an index left on
    // one side only has no axis in the result, so accepting it would silently
    // read that operand at coordinate 0 (tensor4all/tensor4all-rs#1018).
    // Iterate over the first operand's indices (Vec) to preserve
    // deterministic order, using the other maps only for lookups.
    let unpaired_mismatch = |i: usize, idx: &DynIndex| {
        let other = if n == 2 {
            "the other operand"
        } else {
            "every other operand"
        };
        anyhow::Error::new(IdxTensorError::ShapeMismatch {
            operation: "direct_sum",
            expected: format!(
                "every non-paired index of the {} operand to be a non-paired index of {other}",
                ordinal(i)
            ),
            actual: format!("{idx:?} has no non-paired counterpart"),
        })
    };
    let first = operands[0];
    let first_dims = &operand_dims[0];
    let mut operand_axes: Vec<Vec<usize>> = Vec::with_capacity(n);
    operand_axes.push(
        (0..first.indices.len())
            .filter(|&pos| !grouped[0].contains(&first.indices[pos]))
            .collect(),
    );
    let n_common = operand_axes[0].len();
    for (i, operand) in operands.iter().enumerate().skip(1) {
        let dims = &operand_dims[i];
        let mut axes = Vec::with_capacity(operand.indices.len());
        for &first_pos in &operand_axes[0][..n_common] {
            let idx = &first.indices[first_pos];
            let pos = match index_maps[i].get(idx) {
                Some(&pos) if !grouped[i].contains(idx) => pos,
                _ => return Err(unpaired_mismatch(0, idx)),
            };
            if first_dims[first_pos] != dims[pos] {
                return Err(anyhow::anyhow!(
                    "Dimension mismatch for common index: {} vs {}",
                    first_dims[first_pos],
                    dims[pos]
                ));
            }
            axes.push(pos);
        }
        if let Some(idx) = operand.indices.iter().find(|&idx| {
            !grouped[i].contains(idx)
                && !(index_maps[0].contains_key(idx) && !grouped[0].contains(idx))
        }) {
            return Err(unpaired_mismatch(i, idx));
        }
        operand_axes.push(axes);
    }
    for (i, axes) in operand_axes.iter_mut().enumerate() {
        axes.extend((0..groups.len()).map(|g| index_maps[i][groups.index(g, i)]));
    }

    // Create new indices for grouped dimensions.
    let mut new_indices: Vec<DynIndex> = Vec::with_capacity(groups.len());
    for g in 0..groups.len() {
        let new_dim = (0..n).try_fold(0usize, |acc, i| {
            acc.checked_add(operand_dims[i][operand_axes[i][n_common + g]])
                .ok_or_else(|| anyhow::anyhow!("direct_sum index dimension overflowed usize"))
        })?;
        let new_index = DynIndex::new_link(new_dim)
            .map_err(|e| anyhow::anyhow!("Failed to create index: {:?}", e))?;
        new_indices.push(new_index);
    }

    // Common indices first, then the new indices; the new indices preserve
    // the full index identity semantics (id + plev + tags).
    let result_rank = n_common + new_indices.len();
    let mut result_indices: Vec<DynIndex> = Vec::with_capacity(result_rank);
    let mut result_dims: Vec<usize> = Vec::with_capacity(result_rank);
    for &pos in &operand_axes[0][..n_common] {
        result_indices.push(first.indices[pos].clone());
        result_dims.push(first_dims[pos]);
    }
    for new_idx in &new_indices {
        result_indices.push(new_idx.clone());
        result_dims.push(new_idx.dim());
    }

    let result_total = checked_product(&result_dims, "direct_sum result")?;
    let operand_strides = operand_dims
        .iter()
        .map(|dims| checked_strides(dims, "direct_sum operand"))
        .collect::<Result<Vec<_>>>()?;

    Ok(DirectSumSetup {
        operand_dims,
        operand_axes,
        operand_strides,
        result_indices,
        result_dims,
        result_total,
        new_indices,
        n_common,
    })
}

fn checked_product(dims: &[usize], name: &str) -> Result<usize> {
    dims.iter().try_fold(1usize, |acc, &dim| {
        acc.checked_mul(dim)
            .ok_or_else(|| anyhow::anyhow!("{name} shape product overflowed usize"))
    })
}

fn checked_strides(dims: &[usize], name: &str) -> Result<Vec<usize>> {
    let mut strides = vec![1usize; dims.len()];
    for i in 1..dims.len() {
        strides[i] = strides[i - 1]
            .checked_mul(dims[i - 1])
            .ok_or_else(|| anyhow::anyhow!("{name} stride overflowed usize"))?;
    }
    Ok(strides)
}

fn direct_sum_typed<T: TensorElement + Zero>(
    operands: &[&IdxTensor],
    groups: Groups<'_>,
) -> Result<(IdxTensor, Vec<DynIndex>)> {
    let setup = setup_direct_sum(operands, groups)?;
    let result_strides = checked_strides(&setup.result_dims, "direct_sum result")?;
    // INVARIANT: the zero fill is semantic: every entry outside the diagonal
    // blocks is zero.
    let mut result_data: Vec<T> = vec![T::zero(); setup.result_total];
    let mut cursor = vec![0usize; setup.result_dims.len()];

    // Operand `i` starts, along every new axis, after the blocks of operands
    // `0..i`.
    let mut offsets = vec![0usize; groups.len()];
    for (i, operand) in operands.iter().enumerate() {
        let dims = &setup.operand_dims[i];
        let axes = &setup.operand_axes[i];
        let layout = BlockLayout {
            dims: axes.iter().map(|&axis| dims[axis]).collect(),
            src_strides: axes
                .iter()
                .map(|&axis| setup.operand_strides[i][axis])
                .collect(),
            dst_strides: &result_strides,
            dst_start: offsets
                .iter()
                .zip(&result_strides[setup.n_common..])
                .map(|(offset, stride)| offset * stride)
                .sum(),
        };
        operand.with_dense_slice::<T, _>(|values| {
            copy_block(values, &mut result_data, &layout, &mut cursor)
        })?;
        for (offset, &axis) in offsets.iter_mut().zip(&axes[setup.n_common..]) {
            *offset += dims[axis];
        }
    }

    let result = IdxTensor::from_dense_like(operands[0], setup.result_indices, result_data)?;
    Ok((result, setup.new_indices))
}

/// Where one operand's block goes: its extents in result axis order, the
/// operand's own (column-major) stride of each result axis, the result's
/// strides, and the result offset of the block's first element.
struct BlockLayout<'a> {
    dims: Vec<usize>,
    src_strides: Vec<usize>,
    dst_strides: &'a [usize],
    dst_start: usize,
}

/// Copy one operand, read in its own layout, into its diagonal block of the
/// result.
///
/// The leading result axes along which both layouts are contiguous are merged
/// into one run moved with `copy_from_slice`. When not even the first axis is
/// contiguous in the operand, the inner loop walks that axis with its operand
/// stride. An odometer steps the remaining axes once per run, not once per
/// element, so no multi-index is decoded per element.
fn copy_block<T: Copy>(
    values: &[T],
    result: &mut [T],
    layout: &BlockLayout<'_>,
    cursor: &mut [usize],
) {
    let rank = layout.dims.len();
    let mut merged = 0;
    let mut run = 1usize;
    while merged < rank && layout.src_strides[merged] == run && layout.dst_strides[merged] == run {
        run *= layout.dims[merged];
        merged += 1;
    }
    // With no merged axis, axis 0 is walked element by element (its result
    // stride is 1, its operand stride `src_strides[0]`).
    let (inner_len, inner_stride, first_outer) = if merged == 0 {
        (layout.dims[0], layout.src_strides[0], 1)
    } else {
        (run, 1, merged)
    };
    cursor.fill(0);
    let mut src = 0usize;
    let mut dst = layout.dst_start;
    // INVARIANT: `cursor[a] < dims[a]` on every axis, so `src` stays inside the
    // operand's `prod(dims)` elements and `dst` inside the operand's block,
    // which `setup_direct_sum` sized to lie inside the result. `rank >= 1`
    // (at least one pair) and `inner_len > 0`, because an `IdxTensor` has no
    // zero dimension (`checked_total_size` rejects one at construction).
    loop {
        if inner_stride == 1 {
            result[dst..dst + inner_len].copy_from_slice(&values[src..src + inner_len]);
        } else {
            for (k, slot) in result[dst..dst + inner_len].iter_mut().enumerate() {
                *slot = values[src + k * inner_stride];
            }
        }
        let mut axis = first_outer;
        loop {
            if axis == rank {
                return;
            }
            cursor[axis] += 1;
            src += layout.src_strides[axis];
            dst += layout.dst_strides[axis];
            if cursor[axis] < layout.dims[axis] {
                break;
            }
            src -= layout.src_strides[axis] * layout.dims[axis];
            dst -= layout.dst_strides[axis] * layout.dims[axis];
            cursor[axis] = 0;
            axis += 1;
        }
    }
}

#[cfg(test)]
mod tests;
