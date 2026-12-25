//! Multi-tensor contraction with optimal contraction order.
//!
//! This module provides functions to contract multiple tensors efficiently
//! using einsum optimization via the tensorbackend
//! (tenferro-backed implementation).
//!
//! This module works with concrete types (`DynIndex`, `IdxTensor`) only.
//!
//! # Main Functions
//!
//! - [`contract`]: Contracts one connected tensor network
//! - [`contract_with_options`]: Contracts one connected tensor network with retained indices
//! - [`PreparedContraction`]: Reuses N-ary or retained-call labels for compatible repeated calls
//!
//! # Structured Tensor Handling
//!
//! Diagonal and structured tensors contract through their compact payload and
//! equality metadata. Logical dense materialization is reserved for APIs that
//! explicitly request dense values; contraction itself preserves compact
//! representation whenever the result remains structured.

use rustc_hash::{FxHashMap, FxHashSet};
use std::borrow::Cow;
use std::cell::RefCell;
use std::cmp::Reverse;
use std::time::{Duration, Instant};

#[cfg(feature = "tenferro-cuda")]
use super::eager_session::{with_eager_session, EngineRoute};
use anyhow::Result;
use petgraph::algo::connected_components;
use petgraph::prelude::*;
use tenferro::TensorValue;
#[cfg(feature = "tenferro-cuda")]
use tenferro_einsum::{EagerEinsumOps, EinsumSubscripts};
use tensor4all_tensorbackend::NativeTensorReadInput;

use crate::implicit_route::einsum_native_tensor_reads;

#[cfg(test)]
use crate::defaults::DynId;
use crate::defaults::IdxTensorError;
use crate::defaults::{DynIndex, IdxTensor};

use crate::index_like::IndexLike;
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
struct ContractOperandSignature {
    dims: Vec<usize>,
    ids: Vec<usize>,
    is_diag: bool,
}

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
struct ContractSignature {
    operands: Vec<ContractOperandSignature>,
    output_ids: Vec<usize>,
    output_dims: Vec<usize>,
}

#[derive(Debug, Default, Clone)]
struct ContractProfileEntry {
    calls: usize,
    total_time: Duration,
}

thread_local! {
    static CONTRACT_PROFILE_STATE: RefCell<FxHashMap<ContractSignature, ContractProfileEntry>> =
        RefCell::new(FxHashMap::default());
}

fn contract_profile_enabled() -> bool {
    crate::diagnostics::core_diagnostics().contract_profile
}

fn record_contract_profile(signature: ContractSignature, elapsed: Duration) {
    if !contract_profile_enabled() {
        return;
    }
    CONTRACT_PROFILE_STATE.with(|state| {
        let mut state = state.borrow_mut();
        let entry = state.entry(signature).or_default();
        entry.calls += 1;
        entry.total_time += elapsed;
    });
}

/// Reset the aggregated multi-tensor contraction profile.
pub fn reset_contract_profile() {
    CONTRACT_PROFILE_STATE.with(|state| state.borrow_mut().clear());
}

/// Print and clear the aggregated multi-tensor contraction profile.
pub fn print_and_reset_contract_profile() {
    if !contract_profile_enabled() {
        return;
    }
    CONTRACT_PROFILE_STATE.with(|state| {
        let mut entries: Vec<_> = state
            .borrow()
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        state.borrow_mut().clear();
        entries.sort_by_key(|(_, entry)| Reverse(entry.total_time));

        eprintln!("=== contract Profile ===");
        for (idx, (signature, entry)) in entries.into_iter().take(20).enumerate() {
            let operands = signature
                .operands
                .iter()
                .map(|operand| {
                    format!(
                        "dims={:?} ids={:?}{}",
                        operand.dims,
                        operand.ids,
                        if operand.is_diag { " diag" } else { "" }
                    )
                })
                .collect::<Vec<_>>()
                .join(" ; ");
            eprintln!(
                "#{idx:02} calls={} total={:.3}s per_call={:.3}us output_dims={:?} output_ids={:?}",
                entry.calls,
                entry.total_time.as_secs_f64(),
                entry.total_time.as_secs_f64() * 1e6 / entry.calls as f64,
                signature.output_dims,
                signature.output_ids,
            );
            eprintln!("     {operands}");
        }
    });
}

// ============================================================================
// Public API
// ============================================================================

/// Options for multi-tensor contraction.
///
/// Use this to choose which shared indices should be retained in the output
/// instead of summed over.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{ContractionOptions, DynIndex};
///
/// let batch = DynIndex::new_dyn(2);
/// let retain = [batch.clone()];
/// let options = ContractionOptions::new().with_retain_indices(&retain);
///
/// assert_eq!(options.retain_indices, &[batch]);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct ContractionOptions<'a> {
    /// Indices that should remain in the result even if they appear more than once.
    pub retain_indices: &'a [DynIndex],
}

impl<'a> ContractionOptions<'a> {
    /// Create contraction options with no retained indices.
    pub fn new() -> Self {
        Self {
            retain_indices: &[],
        }
    }

    /// Set the indices that should be retained in the output.
    pub fn with_retain_indices(mut self, retain_indices: &'a [DynIndex]) -> Self {
        self.retain_indices = retain_indices;
        self
    }
}

impl Default for ContractionOptions<'_> {
    fn default() -> Self {
        Self::new()
    }
}

/// A caller-owned plan for repeated contractions with fixed index metadata.
///
/// Prepare this once when repeated operands keep the same ordered indices,
/// dimensions, and axis classes but their values, dtypes, or gradient state may
/// change. Planning reuse applies to N-ary or retained-index execution. A binary
/// call without retained indices preserves the faster pairwise path and does not
/// consume the stored N-ary labels; use [`contract_pair`] directly for that case.
/// Fresh index identities require a fresh plan.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{ContractionOptions, DynIndex, IdxTensor, PreparedContraction};
///
/// let i = DynIndex::new_dyn(2);
/// let j = DynIndex::new_dyn(2);
/// let k = DynIndex::new_dyn(2);
/// let a = IdxTensor::from_dense(vec![i.clone(), k.clone()], vec![1.0, 2.0, 3.0, 4.0])?;
/// let b = IdxTensor::from_dense(vec![k, j.clone()], vec![5.0, 6.0, 7.0, 8.0])?;
/// let c = IdxTensor::from_dense(vec![j], vec![1.0, 2.0])?;
/// let plan = PreparedContraction::new(&[&a, &b, &c], ContractionOptions::new())?;
/// let result = plan.execute(&[&a, &b, &c])?;
/// assert_eq!(result.indices(), &[i]);
/// assert_eq!(result.to_vec::<f64>()?, vec![85.0, 126.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone)]
pub struct PreparedContraction {
    expected_indices: Vec<Vec<DynIndex>>,
    expected_dims: Vec<Vec<usize>>,
    expected_axis_classes: Vec<Vec<usize>>,
    plan: ContractionPlan,
    retain_indices: Vec<DynIndex>,
}

impl std::fmt::Debug for PreparedContraction {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PreparedContraction")
            .field("operand_count", &self.expected_indices.len())
            .field("result_rank", &self.plan.result_indices.len())
            .field("has_retained_indices", &!self.retain_indices.is_empty())
            .finish_non_exhaustive()
    }
}

impl PreparedContraction {
    /// Prepare index matching, label assignment, and result ordering.
    ///
    /// # Arguments
    ///
    /// * `tensors` - Representative operands whose ordered index metadata defines
    ///   the execution contract.
    /// * `options` - Retained indices to preserve in every execution result.
    ///
    /// # Returns
    ///
    /// An immutable caller-owned plan reusable with compatible operands.
    ///
    /// # Errors
    ///
    /// Returns [`IdxTensorError`] when no operands are supplied, retained indices
    /// are absent, the index relationships do not form the requested connected
    /// network, a shared label has inconsistent dimensions, or the result would
    /// contain duplicate output indices.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{ContractionOptions, DynIndex, IdxTensor, PreparedContraction};
    ///
    /// let left = DynIndex::new_dyn(2);
    /// let right = DynIndex::new_dyn(2);
    /// let a = IdxTensor::from_dense(vec![left.clone()], vec![1.0, 2.0])?;
    /// let b = IdxTensor::from_dense(
    ///     vec![left, right.clone()],
    ///     vec![3.0, 0.0, 0.0, 4.0],
    /// )?;
    /// let c = IdxTensor::from_dense(vec![right], vec![5.0, 6.0])?;
    /// let plan = PreparedContraction::new(&[&a, &b, &c], ContractionOptions::new())?;
    /// assert_eq!(plan.execute(&[&a, &b, &c])?.to_vec::<f64>()?, vec![63.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(
        tensors: &[&IdxTensor],
        options: ContractionOptions<'_>,
    ) -> std::result::Result<Self, IdxTensorError> {
        Self::new_impl(tensors, options).map_err(IdxTensorError::from)
    }

    fn new_impl(tensors: &[&IdxTensor], options: ContractionOptions<'_>) -> Result<Self> {
        if tensors.is_empty() {
            return Err(anyhow::anyhow!("No tensors to contract"));
        }
        validate_retained_indices_exist(tensors, options.retain_indices)?;
        if tensors.len() > 1 {
            let components =
                find_tensor_connected_components_with_retained(tensors, options.retain_indices);
            if components.len() > 1 {
                return Err(anyhow::anyhow!(
                    "Disconnected tensor network: {} components found",
                    components.len()
                ));
            }
        }
        let plan = build_contraction_plan(tensors, options)?;
        Ok(Self {
            expected_indices: tensors
                .iter()
                .map(|tensor| tensor.indices().to_vec())
                .collect(),
            expected_dims: tensors.iter().map(|tensor| tensor.dims()).collect(),
            expected_axis_classes: tensors
                .iter()
                .map(|tensor| tensor.axis_classes().to_vec())
                .collect(),
            plan,
            retain_indices: options.retain_indices.to_vec(),
        })
    }

    /// Execute this plan with compatible operands.
    ///
    /// Operand values, dtypes, and gradient state may differ from preparation;
    /// ordered full indices, dimensions, and axis classes must match exactly.
    ///
    /// # Returns
    ///
    /// The contracted tensor in the result-index order fixed at preparation.
    ///
    /// # Errors
    ///
    /// Returns [`IdxTensorError::ShapeMismatch`] before backend execution when
    /// operand count, indices, dimensions, or axis classes differ. Storage,
    /// dtype-promotion, AD, or backend execution failures retain their ordinary
    /// [`IdxTensorError`] diagnostics.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{ContractionOptions, DynIndex, IdxTensor, PreparedContraction};
    ///
    /// let left = DynIndex::new_dyn(2);
    /// let right = DynIndex::new_dyn(2);
    /// let a = IdxTensor::from_dense(vec![left.clone()], vec![1.0, 2.0])?;
    /// let b = IdxTensor::from_dense(
    ///     vec![left, right.clone()],
    ///     vec![3.0, 0.0, 0.0, 4.0],
    /// )?;
    /// let c = IdxTensor::from_dense(vec![right.clone()], vec![5.0, 6.0])?;
    /// let plan = PreparedContraction::new(&[&a, &b, &c], ContractionOptions::new())?;
    /// let updated = IdxTensor::from_dense(vec![right], vec![1.0, 1.0])?;
    /// assert_eq!(plan.execute(&[&a, &b, &updated])?.to_vec::<f64>()?, vec![11.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn execute(
        &self,
        tensors: &[&IdxTensor],
    ) -> std::result::Result<IdxTensor, IdxTensorError> {
        self.validate_operands(tensors)?;
        self.execute_impl(tensors).map_err(IdxTensorError::from)
    }

    fn validate_operands(&self, tensors: &[&IdxTensor]) -> std::result::Result<(), IdxTensorError> {
        if tensors.len() != self.expected_indices.len() {
            return Err(IdxTensorError::ShapeMismatch {
                operation: "prepared contraction",
                expected: format!("{} operands", self.expected_indices.len()),
                actual: format!("{} operands", tensors.len()),
            });
        }
        for (operand, tensor) in tensors.iter().enumerate() {
            let dims = tensor.dims();
            if dims != self.expected_dims[operand] {
                return Err(IdxTensorError::ShapeMismatch {
                    operation: "prepared contraction",
                    expected: format!(
                        "operand {operand} dimensions {:?}",
                        self.expected_dims[operand]
                    ),
                    actual: format!("operand {operand} dimensions {dims:?}"),
                });
            }
            if tensor.indices() != self.expected_indices[operand] {
                return Err(IdxTensorError::ShapeMismatch {
                    operation: "prepared contraction",
                    expected: format!(
                        "operand {operand} indices {:?}",
                        self.expected_indices[operand]
                    ),
                    actual: format!("operand {operand} indices {:?}", tensor.indices()),
                });
            }
            if tensor.axis_classes() != self.expected_axis_classes[operand] {
                return Err(IdxTensorError::ShapeMismatch {
                    operation: "prepared contraction",
                    expected: format!(
                        "operand {operand} axis classes {:?}",
                        self.expected_axis_classes[operand]
                    ),
                    actual: format!("operand {operand} axis classes {:?}", tensor.axis_classes()),
                });
            }
        }
        Ok(())
    }

    fn execute_impl(&self, tensors: &[&IdxTensor]) -> Result<IdxTensor> {
        dispatch_contraction(
            tensors,
            ContractionOptions::new().with_retain_indices(&self.retain_indices),
            Some(&self.plan),
        )
    }
}

/// Options for pairwise tensor contraction.
///
/// The conjugation flags are semantically equivalent to contracting
/// `lhs.conj()` or `rhs.conj()`, but allow implementations to pass conjugation
/// to the backend without materializing a conjugated tensor.
///
/// # Examples
///
/// ```
/// use num_complex::Complex64;
/// use tensor4all_core::{
///     contract_pair, contract_pair_with_operand_options, DynIndex,
///     PairwiseContractionOptions, IdxTensor,
/// };
///
/// let i = DynIndex::new_dyn(2);
/// let lhs = IdxTensor::from_dense(
///     vec![i.clone()],
///     vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)],
/// ).unwrap();
/// let rhs = IdxTensor::from_dense(
///     vec![i],
///     vec![Complex64::new(2.0, 0.5), Complex64::new(-1.0, 4.0)],
/// ).unwrap();
///
/// let options = PairwiseContractionOptions::new().with_lhs_conj(true);
/// let flagged = contract_pair_with_operand_options(&lhs, &rhs, options).unwrap();
/// let materialized = contract_pair(&lhs.conj(), &rhs).unwrap();
///
/// assert!((flagged.sum().unwrap() - materialized.sum().unwrap()).abs() < 1e-12);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PairwiseContractionOptions {
    /// Whether to conjugate the left operand before contraction.
    pub lhs_conj: bool,
    /// Whether to conjugate the right operand before contraction.
    pub rhs_conj: bool,
}

impl PairwiseContractionOptions {
    /// Create pairwise contraction options with no operand conjugation.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::PairwiseContractionOptions;
    ///
    /// let options = PairwiseContractionOptions::new();
    /// assert!(!options.lhs_conj);
    /// assert!(!options.rhs_conj);
    /// ```
    pub fn new() -> Self {
        Self::default()
    }

    /// Set whether the left operand is conjugated during contraction.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::PairwiseContractionOptions;
    ///
    /// let options = PairwiseContractionOptions::new().with_lhs_conj(true);
    /// assert!(options.lhs_conj);
    /// assert!(!options.rhs_conj);
    /// ```
    pub fn with_lhs_conj(mut self, lhs_conj: bool) -> Self {
        self.lhs_conj = lhs_conj;
        self
    }

    /// Set whether the right operand is conjugated during contraction.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::PairwiseContractionOptions;
    ///
    /// let options = PairwiseContractionOptions::new().with_rhs_conj(true);
    /// assert!(!options.lhs_conj);
    /// assert!(options.rhs_conj);
    /// ```
    pub fn with_rhs_conj(mut self, rhs_conj: bool) -> Self {
        self.rhs_conj = rhs_conj;
        self
    }

    pub(crate) fn has_conj(self) -> bool {
        self.lhs_conj || self.rhs_conj
    }
}

/// Contract a connected tensor network with the default semantics.
///
/// This is the normal public entry point for N-ary tensor contraction. It
/// contracts all common contractable indices and requires the input tensors to
/// form one connected tensor graph. Disconnected inputs are rejected so missing
/// links do not silently become outer products.
///
/// Use explicit [`outer_product`] calls when an outer product of disconnected
/// components is intentional.
/// # Errors
///
/// Returns [`IdxTensorError::Operation`] when the network is disconnected,
/// when indices do not match, or when the backend contraction fails.
///
pub fn contract(tensors: &[&IdxTensor]) -> std::result::Result<IdxTensor, IdxTensorError> {
    contract_with_options(tensors, ContractionOptions::new())
}

/// Contract a connected tensor network with advanced options.
/// # Errors
///
/// Returns [`IdxTensorError::Operation`] when the network is disconnected,
/// when indices do not match, or when the backend contraction fails.
///
pub fn contract_with_options(
    tensors: &[&IdxTensor],
    options: ContractionOptions<'_>,
) -> std::result::Result<IdxTensor, IdxTensorError> {
    contract_with_options_impl(tensors, options).map_err(IdxTensorError::from)
}

/// Contract two tensors with the default pairwise semantics.
///
/// This is the concrete `IdxTensor` entry point for binary contraction. It
/// contracts all common indices and preserves the pairwise structured fast
/// paths used by [`crate::TensorContractionLike::contract_pair`].
/// # Errors
///
/// Returns [`IdxTensorError::Operation`] when the pair has incompatible
/// indices or when the backend contraction fails.
///
pub fn contract_pair(
    lhs: &IdxTensor,
    rhs: &IdxTensor,
) -> std::result::Result<IdxTensor, IdxTensorError> {
    lhs.try_contract_pairwise_default_with_options(rhs, PairwiseContractionOptions::new())
        .map_err(IdxTensorError::from)
}

/// Contract two tensors with operand-level conjugation options.
///
/// This has the same index semantics as [`contract_pair`], with optional
/// conjugation applied to either operand before matching and contracting common
/// indices. Implementations may pass conjugation to the backend to avoid
/// materializing conjugated payloads.
///
/// # Errors
///
/// Returns [`IdxTensorError::Operation`] when the pair has incompatible
/// indices or when the backend contraction fails.
///
/// # Examples
///
/// ```
/// use num_complex::Complex64;
/// use tensor4all_core::{
///     contract_pair, contract_pair_with_operand_options, DynIndex,
///     PairwiseContractionOptions, IdxTensor,
/// };
///
/// let i = DynIndex::new_dyn(2);
/// let lhs = IdxTensor::from_dense(
///     vec![i.clone()],
///     vec![Complex64::new(1.0, 1.0), Complex64::new(0.0, 2.0)],
/// ).unwrap();
/// let rhs = IdxTensor::from_dense(
///     vec![i],
///     vec![Complex64::new(2.0, 0.0), Complex64::new(3.0, -1.0)],
/// ).unwrap();
///
/// let flagged = contract_pair_with_operand_options(
///     &lhs,
///     &rhs,
///     PairwiseContractionOptions::new().with_lhs_conj(true),
/// ).unwrap();
/// let materialized = contract_pair(&lhs.conj(), &rhs).unwrap();
///
/// assert!((flagged.sum().unwrap() - materialized.sum().unwrap()).abs() < 1e-12);
/// ```
pub fn contract_pair_with_operand_options(
    lhs: &IdxTensor,
    rhs: &IdxTensor,
    options: PairwiseContractionOptions,
) -> std::result::Result<IdxTensor, IdxTensorError> {
    lhs.try_contract_pairwise_default_with_options(rhs, options)
        .map_err(IdxTensorError::from)
}

/// Contract two tensors with explicit contraction options.
/// # Errors
///
/// Returns [`IdxTensorError::Operation`] when the pair has incompatible
/// indices or when the backend contraction fails.
///
pub fn contract_pair_with_options(
    lhs: &IdxTensor,
    rhs: &IdxTensor,
    options: ContractionOptions<'_>,
) -> std::result::Result<IdxTensor, IdxTensorError> {
    contract_with_options(&[lhs, rhs], options)
}

/// Contract two tensors along explicitly specified index pairs.
/// # Errors
///
/// Returns [`IdxTensorError::Operation`] when the contracted indices do not
/// match or when the backend contraction fails.
///
pub fn tensordot(
    lhs: &IdxTensor,
    rhs: &IdxTensor,
    pairs: &[(DynIndex, DynIndex)],
) -> std::result::Result<IdxTensor, IdxTensorError> {
    lhs.try_tensordot_pairwise_explicit(rhs, pairs)
        .map_err(IdxTensorError::from)
}

/// Compute the outer product of two tensors.
///
/// This is an explicit tensor product, not a dense-only operation. Compact
/// structured storage is preserved when the operand layouts allow it. The
/// result carries the indices of `lhs` followed by those of `rhs`, and operands
/// of different dtypes are promoted to their common dtype.
///
/// A result of up to 512 KiB from two dense, contiguous host tensors without
/// gradient tracking is computed on the calling thread. Any other product runs
/// on the engine that the operands' runtime shares between threads, so such
/// calls from several threads wait for each other. A caller that holds a
/// session of its own can use
/// [`contract_pair_on_session`](crate::contract_pair_on_session), which returns
/// the outer product when the operands share no index.
///
/// # Errors
///
/// Returns [`IdxTensorError::Operation`] when the two tensors share a
/// contractable index or when the backend construction fails.
///
/// Returns [`IdxTensorError::EngineEntry`] when the product needs the engine and
/// cannot enter it, because the calling thread already holds it or because the
/// context that owns the operands is gone. A result of up to 512 KiB as
/// described above does not need the engine and succeeds in both cases, so code
/// that works for small tensors can fail with this error once they grow.
///
/// # Examples
///
/// ```
/// use num_complex::Complex64;
/// use tensor4all_core::{outer_product, DynIndex, IdxTensor};
///
/// let (i, j) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
/// let a = IdxTensor::from_dense(vec![i.clone()], vec![1.0_f64, 2.0])?;
/// let b = IdxTensor::from_dense(
///     vec![j.clone()],
///     vec![Complex64::new(3.0, 0.0), Complex64::new(0.0, 1.0)],
/// )?;
/// let product = outer_product(&a, &b)?;
/// assert_eq!(product.indices(), &[i, j]);
/// assert_eq!(
///     product.to_vec::<Complex64>()?,
///     vec![
///         Complex64::new(3.0, 0.0),
///         Complex64::new(6.0, 0.0),
///         Complex64::new(0.0, 1.0),
///         Complex64::new(0.0, 2.0),
///     ]
/// );
/// assert!(outer_product(&a, &a).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn outer_product(
    lhs: &IdxTensor,
    rhs: &IdxTensor,
) -> std::result::Result<IdxTensor, IdxTensorError> {
    lhs.try_outer_product_pairwise(rhs)
        .map_err(IdxTensorError::from)
}

fn contract_with_options_impl(
    tensors: &[&IdxTensor],
    options: ContractionOptions<'_>,
) -> Result<IdxTensor> {
    if tensors.is_empty() {
        return Err(anyhow::anyhow!("No tensors to contract"));
    }
    validate_retained_indices_exist(tensors, options.retain_indices)?;
    if tensors.len() > 1 {
        let components =
            find_tensor_connected_components_with_retained(tensors, options.retain_indices);
        if components.len() > 1 {
            return Err(anyhow::anyhow!(
                "Disconnected tensor network: {} components found",
                components.len()
            ));
        }
    }
    dispatch_contraction(tensors, options, None)
}

/// Select the same execution route for ordinary and caller-prepared operands.
///
/// Validation precedes this helper. Planning stays lazy so the ordinary binary
/// fast path does not allocate N-ary labels it never consumes.
fn dispatch_contraction(
    tensors: &[&IdxTensor],
    options: ContractionOptions<'_>,
    prepared: Option<&ContractionPlan>,
) -> Result<IdxTensor> {
    if tensors.len() == 1 {
        return Ok((*tensors[0]).clone());
    }
    if tensors.len() == 2 && options.retain_indices.is_empty() {
        return tensors[0].try_contract_pairwise_default_with_options(
            tensors[1],
            PairwiseContractionOptions::new(),
        );
    }
    let plan = match prepared {
        Some(plan) => Cow::Borrowed(plan),
        None => Cow::Owned(build_contraction_plan(tensors, options)?),
    };
    execute_planned_contraction(tensors, plan)
}

/// Select compact payload or dense execution for an already planned network.
fn execute_planned_contraction(
    tensors: &[&IdxTensor],
    plan: Cow<'_, ContractionPlan>,
) -> Result<IdxTensor> {
    let has_structured_storage = tensors.iter().any(|tensor| {
        !tensor
            .axis_classes()
            .iter()
            .copied()
            .eq(0..tensor.indices().len())
    });
    if has_structured_storage || tensors.iter().any(|tensor| tensor.tracks_grad()) {
        let plan = plan.into_owned();
        return IdxTensor::contract_structured_payloads_nary(
            tensors,
            plan.result_indices,
            plan.input_ids,
            plan.output_ids,
        );
    }
    execute_dense_contraction_plan(tensors, &plan)
}

// ============================================================================
// Union-Find for Diag axis grouping
// ============================================================================

/// Union-Find data structure for grouping axis IDs.
///
/// Used to merge diagonal axes from Diag tensors so that they share
/// the same representative ID when passed to einsum.
#[derive(Debug, Clone)]
#[cfg(test)]
pub(crate) struct AxisUnionFind {
    /// Maps each ID to its parent. If parent[id] == id, it's a root.
    parent: FxHashMap<DynId, DynId>,
    /// Rank for union by rank optimization.
    rank: FxHashMap<DynId, usize>,
}

#[cfg(test)]
impl AxisUnionFind {
    /// Create a new empty union-find structure.
    pub fn new() -> Self {
        Self {
            parent: FxHashMap::default(),
            rank: FxHashMap::default(),
        }
    }

    /// Add an ID to the structure (as its own set).
    pub fn make_set(&mut self, id: DynId) {
        use std::collections::hash_map::Entry;
        if let Entry::Vacant(e) = self.parent.entry(id) {
            e.insert(id);
            self.rank.insert(id, 0);
        }
    }

    /// Find the representative (root) of the set containing `id`.
    /// Uses path compression for efficiency.
    pub fn find(&mut self, id: DynId) -> DynId {
        self.make_set(id);
        if self.parent[&id] != id {
            let root = self.find(self.parent[&id]);
            self.parent.insert(id, root);
        }
        self.parent[&id]
    }

    /// Union the sets containing `a` and `b`.
    /// Uses union by rank for efficiency.
    pub fn union(&mut self, a: DynId, b: DynId) {
        let root_a = self.find(a);
        let root_b = self.find(b);

        if root_a == root_b {
            return;
        }

        let rank_a = self.rank[&root_a];
        let rank_b = self.rank[&root_b];

        if rank_a < rank_b {
            self.parent.insert(root_a, root_b);
        } else if rank_a > rank_b {
            self.parent.insert(root_b, root_a);
        } else {
            self.parent.insert(root_b, root_a);
            if let Some(rank) = self.rank.get_mut(&root_a) {
                *rank += 1;
            }
        }
    }

    /// Remap an ID to its representative.
    pub fn remap(&mut self, id: DynId) -> DynId {
        self.find(id)
    }

    /// Remap a slice of IDs to their representatives.
    pub fn remap_ids(&mut self, ids: &[DynId]) -> Vec<DynId> {
        ids.iter().map(|id| self.find(*id)).collect()
    }
}

#[cfg(test)]
impl Default for AxisUnionFind {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Axis helper builders
// ============================================================================

/// Remap tensor indices using the union-find structure.
///
/// Returns a vector of remapped IDs for each tensor, suitable for passing
/// to einsum. The original tensors are not modified.
#[cfg(test)]
pub(crate) fn remap_tensor_ids(tensors: &[&IdxTensor], uf: &mut AxisUnionFind) -> Vec<Vec<DynId>> {
    tensors
        .iter()
        .map(|t| t.indices.iter().map(|idx| uf.find(*idx.id())).collect())
        .collect()
}

/// Remap output IDs using the union-find structure.
#[cfg(test)]
pub(crate) fn remap_output_ids(output: &[DynIndex], uf: &mut AxisUnionFind) -> Vec<DynId> {
    output.iter().map(|idx| uf.find(*idx.id())).collect()
}

/// Collect dimension sizes for remapped IDs.
///
/// For unified IDs (from Diag tensors), all axes must have the same dimension,
/// so we just take the first occurrence.
#[cfg(test)]
pub(crate) fn collect_sizes(
    tensors: &[&IdxTensor],
    uf: &mut AxisUnionFind,
) -> FxHashMap<DynId, usize> {
    let mut sizes = FxHashMap::default();

    for tensor in tensors {
        let dims = tensor.dims();
        for (idx, &dim) in tensor.indices.iter().zip(dims.iter()) {
            let rep = uf.find(*idx.id());
            sizes.entry(rep).or_insert(dim);
        }
    }

    sizes
}

// ============================================================================
// Contraction implementation
// ============================================================================

/// Run dense operands, collecting metadata only when profiling is enabled.
fn execute_dense_contraction_plan(
    tensors: &[&IdxTensor],
    plan: &ContractionPlan,
) -> Result<IdxTensor> {
    let profile_signature = contract_profile_enabled().then(|| ContractSignature {
        operands: tensors
            .iter()
            .enumerate()
            .map(|(tensor_idx, tensor)| ContractOperandSignature {
                dims: tensor.dims().to_vec(),
                ids: plan.input_ids[tensor_idx].clone(),
                is_diag: tensor.is_diag(),
            })
            .collect(),
        output_ids: plan.output_ids.clone(),
        output_dims: plan.result_indices.iter().map(IndexLike::dim).collect(),
    });
    let profile_started = contract_profile_enabled().then(Instant::now);

    let result = execute_dense_contraction_payload(tensors, plan)?;
    if let (Some(signature), Some(started)) = (profile_signature, profile_started) {
        record_contract_profile(signature, started.elapsed());
    }
    Ok(result)
}

/// Contract a resident structured/diagonal pair through the eager plan path.
///
/// Pairwise fast paths borrow native host payloads, which device-resident
/// operands cannot provide. This builds the same 2-tensor plan the N-ary
/// executor uses (diagonal-aware) and runs it in the operands' owning
/// runtime. Conjugation flags materialize first via resident eager ops.
#[cfg(feature = "tenferro-cuda")]
pub(crate) fn contract_pair_via_plan(
    lhs: &IdxTensor,
    rhs: &IdxTensor,
    options: PairwiseContractionOptions,
) -> Result<IdxTensor> {
    let lhs_owned;
    let rhs_owned;
    let (lhs, rhs) = match (options.lhs_conj, options.rhs_conj) {
        (false, false) => (lhs, rhs),
        (true, false) => {
            lhs_owned = lhs.conj();
            (&lhs_owned, rhs)
        }
        (false, true) => {
            rhs_owned = rhs.conj();
            (lhs, &rhs_owned)
        }
        (true, true) => {
            lhs_owned = lhs.conj();
            rhs_owned = rhs.conj();
            (&lhs_owned, &rhs_owned)
        }
    };
    let tensors = [lhs, rhs];
    let plan = build_contraction_plan(&tensors, ContractionOptions::new())?;
    // This boundary is specifically for resident pairs: it bypasses host
    // compact-payload adaptation and enters the owning-runtime path below.
    execute_dense_contraction_payload(&tensors, &plan)
}

fn execute_dense_contraction_payload(
    tensors: &[&IdxTensor],
    plan: &ContractionPlan,
) -> Result<IdxTensor> {
    // Device-resident operands cannot enter the native host session below;
    // run them through the owning-runtime eager einsum path (the same
    // dispatch the tracked path uses). Host operands keep the native path
    // unchanged. Mixed host/device sets keep failing loudly in the native
    // path instead of silently migrating.
    #[cfg(feature = "tenferro-cuda")]
    if !tensors.is_empty() && tensors.iter().all(|tensor| tensor.is_cuda_resident()) {
        let operands = tensors
            .iter()
            .map(|tensor| tensor.as_inner())
            .collect::<Result<Vec<_>>>()?;
        let subscripts = build_einsum_subscripts_from_usize_ids(&plan.input_ids, &plan.output_ids)?;
        let runtime = operands
            .first()
            .map(|operand| operand.runtime())
            .ok_or_else(|| anyhow::anyhow!("No tensors to contract"))?;
        let result = with_eager_session(runtime, EngineRoute::Legacy, |session| {
            session.einsum(&operands, &subscripts)
        })?;
        return IdxTensor::from_inner_with_axis_classes(
            plan.result_indices.clone(),
            result,
            plan.result_axis_classes.clone(),
        );
    }
    let native_operands = tensors
        .iter()
        .enumerate()
        .map(|(tensor_idx, tensor)| {
            Ok((
                NativeTensorReadInput::Borrowed(tensor.as_inner()?.tensor_read()),
                plan.input_ids[tensor_idx].as_slice(),
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let operand_refs = native_operands
        .iter()
        .map(|(tensor, ids)| (tensor, *ids))
        .collect::<Vec<_>>();
    let result_native = einsum_native_tensor_reads(&operand_refs, &plan.output_ids)?;
    // Wrap the result in the operands' common eager runtime when they share
    // one, so explicit-context tensors stay in their context instead of
    // falling back to the process-global default. Mixed runtimes keep the
    // legacy default wrap; rejecting them is #623 scope, not this seam's.
    let mut common: Option<std::sync::Arc<tenferro_ad::EagerRuntime>> = None;
    let mut mixed = false;
    for tensor in tensors {
        if let Some(runtime) = tensor.eager_runtime() {
            match &common {
                None => common = Some(runtime),
                Some(first) => {
                    if first.id() != runtime.id() {
                        mixed = true;
                    }
                }
            }
        }
    }
    match (common, mixed) {
        (Some(runtime), false) => {
            let inner = tenferro_ad::extension::adopt_untracked_eager_value(
                runtime,
                TensorValue::from_tensor(result_native),
            )?;
            IdxTensor::from_inner_with_axis_classes(
                plan.result_indices.clone(),
                inner,
                plan.result_axis_classes.clone(),
            )
        }
        _ => IdxTensor::from_untracked_native_with_axis_classes(
            plan.result_indices.clone(),
            result_native,
            plan.result_axis_classes.clone(),
        ),
    }
}

#[cfg(feature = "tenferro-cuda")]
fn build_einsum_subscripts_from_usize_ids(
    input_ids: &[Vec<usize>],
    output_ids: &[usize],
) -> Result<EinsumSubscripts> {
    let inputs = input_ids
        .iter()
        .map(|ids| {
            ids.iter()
                .map(|&id| {
                    u32::try_from(id)
                        .map_err(|_| anyhow::anyhow!("einsum label {id} exceeds u32 range"))
                })
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    let output = output_ids
        .iter()
        .map(|&id| {
            u32::try_from(id).map_err(|_| anyhow::anyhow!("einsum label {id} exceeds u32 range"))
        })
        .collect::<Result<Vec<_>>>()?;
    let input_refs = inputs.iter().map(Vec::as_slice).collect::<Vec<_>>();
    Ok(EinsumSubscripts::new(&input_refs, &output))
}

/// A contraction plan with internal labels and result ordering.
#[derive(Debug, Clone)]
pub(crate) struct ContractionPlan {
    pub(crate) input_ids: Vec<Vec<usize>>,
    pub(crate) output_ids: Vec<usize>,
    pub(crate) result_indices: Vec<DynIndex>,
    pub(crate) result_axis_classes: Vec<usize>,
}

/// Plan an N-ary contraction for the explicit-session route.
///
/// Runs the compatibility route's own validation (retained-index existence,
/// connectivity, empty input) and planning, so a session contraction has the
/// same index semantics and refuses the same networks. A single operand needs
/// no plan; the caller returns its clone exactly as the compatibility route
/// does.
pub(crate) fn session_contraction_plan(
    tensors: &[&IdxTensor],
    options: ContractionOptions<'_>,
) -> Result<Option<ContractionPlan>> {
    if tensors.is_empty() {
        return Err(anyhow::anyhow!("No tensors to contract"));
    }
    if tensors.iter().any(|tensor| !tensor.has_unique_indices()) {
        return Err(anyhow::anyhow!(
            "every index of an operand must be distinct; a repeated index cannot be contracted"
        ));
    }
    validate_retained_indices_exist(tensors, options.retain_indices)?;
    if tensors.len() == 1 {
        return Ok(None);
    }
    let components =
        find_tensor_connected_components_with_retained(tensors, options.retain_indices);
    if components.len() > 1 {
        return Err(anyhow::anyhow!(
            "Disconnected tensor network: {} components found",
            components.len()
        ));
    }
    build_contraction_plan(tensors, options).map(Some)
}

const SMALL_RANK_LINEAR_LIMIT: usize = 8;

pub(crate) fn build_contraction_plan(
    tensors: &[&IdxTensor],
    options: ContractionOptions<'_>,
) -> Result<ContractionPlan> {
    if tensors.len() == 2
        && options.retain_indices.is_empty()
        && tensors[0].indices.len() <= SMALL_RANK_LINEAR_LIMIT
        && tensors[1].indices.len() <= SMALL_RANK_LINEAR_LIMIT
    {
        return build_contraction_plan_pair_small(tensors[0], tensors[1]);
    }
    build_contraction_plan_hashed(tensors, options)
}

fn build_contraction_plan_pair_small(lhs: &IdxTensor, rhs: &IdxTensor) -> Result<ContractionPlan> {
    let rank_a = lhs.indices.len();
    let rank_b = rhs.indices.len();
    let mut assigned_a = [usize::MAX; SMALL_RANK_LINEAR_LIMIT];
    let mut assigned_b = [usize::MAX; SMALL_RANK_LINEAR_LIMIT];
    let mut id_orig = [(0usize, 0usize); SMALL_RANK_LINEAR_LIMIT * 2];
    let mut next_id = 0usize;

    for (pi, idx_i) in lhs.indices.iter().enumerate() {
        for (pj, idx_j) in rhs.indices.iter().enumerate() {
            if idx_i.is_contractable(idx_j) {
                match (assigned_a[pi], assigned_b[pj]) {
                    (usize::MAX, usize::MAX) => {
                        let existing = assigned_a[..rank_a]
                            .iter()
                            .enumerate()
                            .find_map(|(k, &id)| {
                                (id != usize::MAX && &lhs.indices[k] == idx_i).then_some(id)
                            })
                            .or_else(|| {
                                assigned_b[..rank_b]
                                    .iter()
                                    .enumerate()
                                    .find_map(|(k, &id)| {
                                        (id != usize::MAX && &rhs.indices[k] == idx_i).then_some(id)
                                    })
                            });
                        let internal_id = if let Some(id) = existing {
                            id
                        } else {
                            let id = next_id;
                            next_id += 1;
                            id_orig[id] = (0, pi);
                            id
                        };
                        assigned_a[pi] = internal_id;
                        assigned_b[pj] = internal_id;
                    }
                    (id, usize::MAX) => {
                        assigned_b[pj] = id;
                    }
                    (usize::MAX, id) => {
                        assigned_a[pi] = id;
                    }
                    (_, _) => {}
                }
            }
        }
    }

    for (pi, slot) in assigned_a[..rank_a].iter_mut().enumerate() {
        if *slot == usize::MAX {
            let id = next_id;
            next_id += 1;
            id_orig[id] = (0, pi);
            *slot = id;
        }
    }
    for (pj, slot) in assigned_b[..rank_b].iter_mut().enumerate() {
        if *slot == usize::MAX {
            let id = next_id;
            next_id += 1;
            id_orig[id] = (1, pj);
            *slot = id;
        }
    }

    let mut counts = [(0usize, 0usize); SMALL_RANK_LINEAR_LIMIT * 2];
    let tensors = [lhs, rhs];
    let assigned_slices = [&assigned_a[..rank_a], &assigned_b[..rank_b]];
    for (tensor, ids) in tensors.iter().zip(assigned_slices.iter()) {
        for (index, &internal_id) in tensor.indices().iter().zip(ids.iter()) {
            let (count, dim) = &mut counts[internal_id];
            if *count == 0 {
                *dim = index.dim();
            } else if *dim != index.dim() {
                return Err(anyhow::anyhow!(
                    "Internal label shape mismatch: label {} has dimensions {} and {}",
                    internal_id,
                    dim,
                    index.dim()
                ));
            }
            *count += 1;
        }
    }

    let mut output_ids = Vec::with_capacity(rank_a + rank_b);
    let mut seen_output = [false; SMALL_RANK_LINEAR_LIMIT * 2];
    for ids in &assigned_slices {
        for &internal_id in *ids {
            if counts[internal_id].0 == 1 && !seen_output[internal_id] {
                seen_output[internal_id] = true;
                output_ids.push(internal_id);
            }
        }
    }

    let result_indices: Vec<DynIndex> = output_ids
        .iter()
        .map(|&internal_id| {
            let (tensor_idx, pos) = id_orig[internal_id];
            tensors[tensor_idx].indices[pos].clone()
        })
        .collect();
    validate_unique_output_indices(&result_indices)?;

    // Compute result_axis_classes using stack arrays (zero HashMap allocations).
    fn find(parent: &mut [usize], value: usize) -> usize {
        if parent[value] != value {
            parent[value] = find(parent, parent[value]);
        }
        parent[value]
    }
    fn union(parent: &mut [usize], lhs: usize, rhs: usize) {
        let lhs_root = find(parent, lhs);
        let rhs_root = find(parent, rhs);
        if lhs_root != rhs_root {
            parent[rhs_root] = lhs_root;
        }
    }

    let payload_rank_a = lhs
        .axis_classes()
        .iter()
        .copied()
        .max()
        .map(|v| v + 1)
        .unwrap_or(0);
    let payload_rank_b = rhs
        .axis_classes()
        .iter()
        .copied()
        .max()
        .map(|v| v + 1)
        .unwrap_or(0);
    let class_offsets = [0usize, payload_rank_a];
    let total_nodes = payload_rank_a + payload_rank_b;
    let mut parent = [0usize; SMALL_RANK_LINEAR_LIMIT * 2];
    for (i, slot) in parent[..total_nodes].iter_mut().enumerate() {
        *slot = i;
    }
    let mut first_node_by_id = [usize::MAX; SMALL_RANK_LINEAR_LIMIT * 2];
    for (tensor_idx, (tensor, ids)) in tensors.iter().zip(assigned_slices.iter()).enumerate() {
        for (axis, &internal_id) in ids.iter().enumerate() {
            let node = class_offsets[tensor_idx] + tensor.axis_classes()[axis];
            if first_node_by_id[internal_id] == usize::MAX {
                first_node_by_id[internal_id] = node;
            } else {
                union(
                    &mut parent[..total_nodes],
                    first_node_by_id[internal_id],
                    node,
                );
            }
        }
    }

    let mut root_to_class = [usize::MAX; SMALL_RANK_LINEAR_LIMIT * 2];
    let mut next_class = 0usize;
    let mut result_axis_classes = Vec::with_capacity(output_ids.len());
    for &internal_id in &output_ids {
        let (tensor_idx, axis) = id_orig[internal_id];
        let node = class_offsets[tensor_idx] + tensors[tensor_idx].axis_classes()[axis];
        let root = find(&mut parent[..total_nodes], node);
        let class = if root_to_class[root] != usize::MAX {
            root_to_class[root]
        } else {
            let c = next_class;
            next_class += 1;
            root_to_class[root] = c;
            c
        };
        result_axis_classes.push(class);
    }

    Ok(ContractionPlan {
        input_ids: vec![assigned_a[..rank_a].to_vec(), assigned_b[..rank_b].to_vec()],
        output_ids,
        result_indices,
        result_axis_classes,
    })
}

pub(crate) fn build_contraction_plan_hashed(
    tensors: &[&IdxTensor],
    options: ContractionOptions<'_>,
) -> Result<ContractionPlan> {
    let has_retained = !options.retain_indices.is_empty();
    let retained_indices: FxHashSet<DynIndex> = if has_retained {
        options.retain_indices.iter().cloned().collect()
    } else {
        FxHashSet::default()
    };
    let (input_ids, internal_id_to_original) = build_internal_ids(tensors, &retained_indices)?;

    let mut counts: FxHashMap<usize, (usize, usize)> = FxHashMap::default();
    for (tensor, ids) in tensors.iter().zip(&input_ids) {
        for (index, &internal_id) in tensor.indices().iter().zip(ids) {
            let (count, dim) = counts.entry(internal_id).or_insert((0, index.dim()));
            if *dim != index.dim() {
                return Err(anyhow::anyhow!(
                    "Internal label shape mismatch: label {} has dimensions {} and {}",
                    internal_id,
                    dim,
                    index.dim()
                ));
            }
            *count += 1;
        }
    }
    let mut output_ids = Vec::new();
    let mut seen_output = FxHashSet::default();
    let mut found_retained = if has_retained {
        FxHashSet::with_capacity_and_hasher(retained_indices.len(), Default::default())
    } else {
        FxHashSet::default()
    };

    for (tensor_idx, tensor) in tensors.iter().enumerate() {
        for (axis, idx) in tensor.indices.iter().enumerate() {
            let internal_id = input_ids[tensor_idx][axis];
            let is_retained = has_retained && retained_indices.contains(idx);
            let should_output = counts[&internal_id].0 == 1 || is_retained;
            if should_output && seen_output.insert(internal_id) {
                output_ids.push(internal_id);
            }
            if is_retained {
                found_retained.insert(idx.clone());
            }
        }
    }

    if has_retained {
        for retained in retained_indices {
            if !found_retained.contains(&retained) {
                return Err(anyhow::anyhow!(
                    "Retained index {:?} does not appear in the input tensors",
                    retained
                ));
            }
        }
    }

    let result_indices: Vec<DynIndex> = output_ids
        .iter()
        .map(|&internal_id| {
            let (tensor_idx, pos) = internal_id_to_original[&internal_id];
            tensors[tensor_idx].indices[pos].clone()
        })
        .collect();
    validate_unique_output_indices(&result_indices)?;
    let result_axis_classes =
        output_axis_classes(tensors, &input_ids, &output_ids, &internal_id_to_original)?;

    Ok(ContractionPlan {
        input_ids,
        output_ids,
        result_indices,
        result_axis_classes,
    })
}

fn validate_retained_indices_exist(
    tensors: &[&IdxTensor],
    retain_indices: &[DynIndex],
) -> Result<()> {
    for retain in retain_indices {
        let found = tensors
            .iter()
            .any(|tensor| tensor.indices().iter().any(|idx| idx == retain));
        if !found {
            return Err(anyhow::anyhow!(
                "Retained index {:?} does not appear in the input tensors",
                retain
            ));
        }
    }
    Ok(())
}

fn validate_unique_output_indices(indices: &[DynIndex]) -> Result<()> {
    if indices.len() <= SMALL_RANK_LINEAR_LIMIT {
        for i in 0..indices.len() {
            for j in (i + 1)..indices.len() {
                if indices[i] == indices[j] {
                    return Err(anyhow::anyhow!(
                        "Contraction result would contain duplicate output indices"
                    ));
                }
            }
        }
        return Ok(());
    }
    let mut seen = FxHashSet::default();
    for idx in indices {
        if !seen.insert(idx.clone()) {
            return Err(anyhow::anyhow!(
                "Contraction result would contain duplicate output indices"
            ));
        }
    }
    Ok(())
}

fn output_axis_classes(
    tensors: &[&IdxTensor],
    ixs: &[Vec<usize>],
    output: &[usize],
    internal_id_to_original: &FxHashMap<usize, (usize, usize)>,
) -> Result<Vec<usize>> {
    fn find(parent: &mut [usize], value: usize) -> usize {
        if parent[value] != value {
            parent[value] = find(parent, parent[value]);
        }
        parent[value]
    }

    fn union(parent: &mut [usize], lhs: usize, rhs: usize) {
        let lhs_root = find(parent, lhs);
        let rhs_root = find(parent, rhs);
        if lhs_root != rhs_root {
            parent[rhs_root] = lhs_root;
        }
    }

    let mut class_offsets = Vec::with_capacity(tensors.len());
    let mut next_node = 0usize;
    for tensor in tensors {
        class_offsets.push(next_node);
        let payload_rank = tensor
            .axis_classes()
            .iter()
            .copied()
            .max()
            .map(|value| value + 1)
            .unwrap_or(0);
        next_node += payload_rank;
    }
    let mut parent: Vec<usize> = (0..next_node).collect();
    let mut axes_by_internal_id: FxHashMap<usize, Vec<usize>> = FxHashMap::default();

    for (tensor_idx, tensor) in tensors.iter().enumerate() {
        for (axis, &internal_id) in ixs[tensor_idx].iter().enumerate() {
            let class_id = tensor.axis_classes()[axis];
            let node = class_offsets[tensor_idx] + class_id;
            axes_by_internal_id
                .entry(internal_id)
                .or_default()
                .push(node);
        }
    }

    for nodes in axes_by_internal_id.values() {
        if let Some((&first, rest)) = nodes.split_first() {
            for &node in rest {
                union(&mut parent, first, node);
            }
        }
    }

    let mut root_to_class = FxHashMap::default();
    let mut next_class = 0usize;
    output
        .iter()
        .map(|internal_id| {
            let (tensor_idx, axis) = internal_id_to_original[internal_id];
            let class_id = tensors[tensor_idx].axis_classes()[axis];
            let node = class_offsets[tensor_idx] + class_id;
            let root = find(&mut parent, node);
            Ok(*root_to_class.entry(root).or_insert_with(|| {
                let class = next_class;
                next_class += 1;
                class
            }))
        })
        .collect::<Result<Vec<_>>>()
}

/// Build internal IDs for numeric contraction.
///
/// Uses the union-find to merge IDs that have already been proven equivalent by
/// the caller. Diagonal logical-axis metadata is intentionally handled outside
/// this numeric labeling step.
///
/// Returns: (ixs, internal_id_to_original)
#[allow(clippy::type_complexity)]
fn build_internal_ids(
    tensors: &[&IdxTensor],
    retained_indices: &FxHashSet<DynIndex>,
) -> Result<(Vec<Vec<usize>>, FxHashMap<usize, (usize, usize)>)> {
    let mut next_id = 0usize;
    let mut index_to_internal: FxHashMap<DynIndex, usize> = FxHashMap::default();
    let mut retained_index_to_internal: FxHashMap<DynIndex, usize> = FxHashMap::default();
    let mut assigned: FxHashMap<(usize, usize), usize> = FxHashMap::default();
    let mut internal_id_to_original: FxHashMap<usize, (usize, usize)> = FxHashMap::default();

    for ti in 0..tensors.len() {
        for tj in (ti + 1)..tensors.len() {
            for (pi, idx_i) in tensors[ti].indices.iter().enumerate() {
                for (pj, idx_j) in tensors[tj].indices.iter().enumerate() {
                    if idx_i.is_contractable(idx_j) {
                        let key_i = (ti, pi);
                        let key_j = (tj, pj);

                        match (assigned.get(&key_i).copied(), assigned.get(&key_j).copied()) {
                            (None, None) => {
                                let internal_id = if let Some(&id) = index_to_internal.get(idx_i) {
                                    id
                                } else {
                                    let id = next_id;
                                    next_id += 1;
                                    index_to_internal.insert(idx_i.clone(), id);
                                    internal_id_to_original.insert(id, key_i);
                                    id
                                };
                                assigned.insert(key_i, internal_id);
                                assigned.insert(key_j, internal_id);
                                if idx_i != idx_j {
                                    index_to_internal.insert(idx_j.clone(), internal_id);
                                }
                            }
                            (Some(id), None) => {
                                assigned.insert(key_j, id);
                                index_to_internal.insert(idx_j.clone(), id);
                            }
                            (None, Some(id)) => {
                                assigned.insert(key_i, id);
                                index_to_internal.insert(idx_i.clone(), id);
                            }
                            (Some(_id_i), Some(_id_j)) => {
                                // Both already assigned
                            }
                        }
                    }
                }
            }
        }
    }

    // Assign IDs for unassigned indices (external indices)
    for (tensor_idx, tensor) in tensors.iter().enumerate() {
        for (pos, idx) in tensor.indices.iter().enumerate() {
            let key = (tensor_idx, pos);
            if let std::collections::hash_map::Entry::Vacant(e) = assigned.entry(key) {
                let internal_id = if retained_indices.contains(idx) {
                    if let Some(&id) = retained_index_to_internal.get(idx) {
                        id
                    } else {
                        let id = next_id;
                        next_id += 1;
                        retained_index_to_internal.insert(idx.clone(), id);
                        internal_id_to_original.insert(id, key);
                        id
                    }
                } else {
                    let id = next_id;
                    next_id += 1;
                    internal_id_to_original.insert(id, key);
                    id
                };
                e.insert(internal_id);
            }
        }
    }

    // Build ixs
    let ixs: Vec<Vec<usize>> = tensors
        .iter()
        .enumerate()
        .map(|(tensor_idx, tensor)| {
            (0..tensor.indices.len())
                .map(|pos| assigned[&(tensor_idx, pos)])
                .collect()
        })
        .collect();

    Ok((ixs, internal_id_to_original))
}

// ============================================================================
// Helper functions for connected component detection
// ============================================================================

/// Check if two tensors have any contractable indices.
fn has_contractable_indices(a: &IdxTensor, b: &IdxTensor) -> bool {
    a.indices
        .iter()
        .any(|idx_a| b.indices.iter().any(|idx_b| idx_a.is_contractable(idx_b)))
}

/// Find connected components of tensors based on contractable indices.
///
/// Uses petgraph for O(V+E) connected component detection.
#[cfg(test)]
fn find_tensor_connected_components(tensors: &[&IdxTensor]) -> Vec<Vec<usize>> {
    find_tensor_connected_components_with_retained(tensors, &[])
}

fn find_tensor_connected_components_with_retained(
    tensors: &[&IdxTensor],
    retain_indices: &[DynIndex],
) -> Vec<Vec<usize>> {
    let n = tensors.len();
    if n == 0 {
        return vec![];
    }
    if n == 1 {
        return vec![vec![0]];
    }

    // Build undirected graph
    let mut graph = UnGraph::<(), ()>::new_undirected();
    let nodes: Vec<_> = (0..n).map(|_| graph.add_node(())).collect();

    for i in 0..n {
        for j in (i + 1)..n {
            if has_contractable_indices(tensors[i], tensors[j]) {
                graph.add_edge(nodes[i], nodes[j], ());
            }
        }
    }

    if !retain_indices.is_empty() {
        for i in 0..n {
            for j in (i + 1)..n {
                if shares_retained_index(tensors[i], tensors[j], retain_indices) {
                    graph.add_edge(nodes[i], nodes[j], ());
                }
            }
        }
    }

    // Find connected components using petgraph
    let num_components = connected_components(&graph);

    if num_components == 1 {
        return vec![(0..n).collect()];
    }

    // Multiple components - group by component ID
    use petgraph::visit::Dfs;
    let mut visited = vec![false; n];
    let mut components = Vec::new();

    for start in 0..n {
        if !visited[start] {
            let mut component = Vec::new();
            let mut dfs = Dfs::new(&graph, nodes[start]);
            while let Some(node) = dfs.next(&graph) {
                let idx = node.index();
                if !visited[idx] {
                    visited[idx] = true;
                    component.push(idx);
                }
            }
            component.sort();
            components.push(component);
        }
    }

    components.sort_by_key(|c| c[0]);
    components
}

fn shares_retained_index(a: &IdxTensor, b: &IdxTensor, retain_indices: &[DynIndex]) -> bool {
    retain_indices.iter().any(|retain| {
        a.indices().iter().any(|idx_a| idx_a == retain)
            && b.indices().iter().any(|idx_b| idx_b == retain)
    })
}

#[cfg(test)]
mod tests;
