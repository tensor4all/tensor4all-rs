//! Contraction and operations for TreeTN.
//!
//! This module provides methods for:
//! - Replacing internal indices with fresh IDs (`sim_internal_inds`)
//! - Contracting TreeTN to tensor (`contract_to_tensor`)
//! - Zip-up contraction (`contract_zipup`)
//! - Naive contraction (`contract_naive`)
//! - Successive randomized compression (`contract` with `ContractionMethod::Src`)
//! - Validation (`validate_ortho_consistency`)
//!
//! ## SRC execution contexts
//!
//! [`contract_src_with_rng_in`](contract_src_with_rng_in) runs the full SRC
//! schedule (chain and rooted-tree paths, fixed and adaptive modes, optional
//! final SVD) against one caller-owned [`ExecutionContext`](tensor4all_tensorbackend::ExecutionContext).
//! Both input trees, every probe/cap tensor, all intermediates, and the
//! result belong to that context; only bounded decision payloads (rank
//! selection, adaptive stopping scalars) cross the explicit readback
//! boundary. Mixed host/CUDA inputs and foreign CUDA contexts fail validation
//! before RNG advancement or contraction. The legacy [`contract`](contract)
//! and [`contract_src_with_rng`](contract_src_with_rng) entries keep the
//! CPU-global compatibility boundary for host inputs and reject resident
//! inputs with a typed error.
//!
//! The SRC implementation follows Algorithm 1, Sections 3.1-3.5, and
//! Appendices C--D of C. Camaño, E. N. Epperly, and J. A. Tropp,
//! "Successive randomized compression: A randomized algorithm for the
//! compressed MPO-MPS product", [arXiv:2504.06475](https://arxiv.org/abs/2504.06475).
//! The author implementation used to validate numerical behavior and parameter
//! conventions (not translated) is `chriscamano/RandomMPOMPS`, `code/tensornetwork/contraction.py`, functions
//! `random_contraction` and `random_contraction_inc`, plus
//! `code/tensornetwork/incrementalqr.py::IncrementalQR` and
//! `incrementalqr.cpp::{setup,add_cols,get_error_estimate}`. Those files are
//! consulted references; no source text is copied into this crate. The
//! factorized MPO--MPO probe contract follows the maintainer clarification in
//! tensor4all-rs issue #563 (comment 5396107820). The rooted-tree recurrence is
//! a separately derived extension and is labelled `[AI-Supplied]` in the audit
//! worklog.

use crate::error::TreeTNOperationError;
use petgraph::stable_graph::{EdgeIndex, NodeIndex};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rustc_hash::{FxHashMap, FxHashSet};
use std::fmt::Debug;
use std::hash::Hash;

use anyhow::{Context, Result};

use crate::algorithm::CanonicalForm;
use tensor4all_core::legacy::default_cpu_execution_context;
use tensor4all_core::{
    contract_pair_on_session, contract_with_options_on_session, factorize_in, factorize_on_session,
    validate_svd_truncation_options, AnyScalar, Canonical, DenseBudgetError, DenseElementBudget,
    FactorizeAlg, FactorizeOptions, IndexLike, PairwiseContractionOptions, SvdTruncationPolicy,
    TensorConstructionLike, TensorContractionLike, TensorFactorizationLike, TensorIndex,
    TensorLike,
};
use tensor4all_tensorbackend::ExecutionContext;

use super::TreeTN;

mod exact_local;
pub use exact_local::{contract_local_exact, contract_local_exact_on_session, ContractionTopology};
mod identity_passthrough;

pub(super) mod randomized;
pub use randomized::{contract_with_rng, contract_with_rng_in};
pub(crate) mod certified;
mod outcome;
mod zipup_control;
pub use outcome::{
    contract_with_outcome, contract_with_outcome_in, ContractionOutcome, ContractionReport,
    EdgeRank,
};
pub(crate) mod product_norm;
mod src_chain;
mod src_check;
mod src_probe;
mod src_sum;
mod src_tree;
pub use src_check::{SrcErrorCheck, SrcImageNorm};

fn indices_except_exact<I: IndexLike>(indices: &[I], excluded: &[I]) -> Vec<I> {
    tensor4all_core::index_ops::unique_inds(indices, excluded)
}

/// Number of entries in the output of contracting `tensors`, before creating
/// that output. Contractable index pairs are removed; every other index
/// contributes its dimension.
fn planned_block_entries<T: TensorLike>(tensors: &[&T]) -> Option<usize> {
    let axes: Vec<Vec<T::Index>> = tensors
        .iter()
        .map(|tensor| tensor.external_indices())
        .collect();
    let mut contracted: Vec<Vec<bool>> = axes
        .iter()
        .map(|tensor_axes| vec![false; tensor_axes.len()])
        .collect();

    for left_tensor in 0..axes.len() {
        for right_tensor in (left_tensor + 1)..axes.len() {
            for left_axis in 0..axes[left_tensor].len() {
                if contracted[left_tensor][left_axis] {
                    continue;
                }
                if let Some(right_axis) =
                    axes[right_tensor]
                        .iter()
                        .enumerate()
                        .position(|(axis, index)| {
                            !contracted[right_tensor][axis]
                                && axes[left_tensor][left_axis].is_contractable(index)
                        })
                {
                    contracted[left_tensor][left_axis] = true;
                    contracted[right_tensor][right_axis] = true;
                }
            }
        }
    }

    let dimensions: Vec<usize> = axes
        .iter()
        .zip(contracted.iter())
        .flat_map(|(tensor_axes, tensor_contracted)| {
            tensor_axes
                .iter()
                .zip(tensor_contracted.iter())
                .filter_map(|(index, is_contracted)| (!is_contracted).then_some(index.dim()))
        })
        .collect();
    checked_entry_product(&dimensions)
}

fn checked_entry_product(dimensions: &[usize]) -> Option<usize> {
    if dimensions.contains(&0) {
        return Some(0);
    }
    dimensions
        .iter()
        .copied()
        .try_fold(1usize, usize::checked_mul)
}

fn check_zipup_block_entries<T, V>(node: &V, tensors: &[&T], max_block_entries: usize) -> Result<()>
where
    T: TensorLike,
    V: Debug,
{
    check_zipup_block_entries_named(&format!("{node:?}"), tensors, max_block_entries)
}

fn check_zipup_block_entries_named<T: TensorLike>(
    node: &str,
    tensors: &[&T],
    max_block_entries: usize,
) -> Result<()> {
    check_planned_block_entries(node, planned_block_entries(tensors), max_block_entries)
}

fn check_planned_block_entries(
    node: &str,
    entries: Option<usize>,
    max_block_entries: usize,
) -> Result<()> {
    let node = node.to_string();
    let entries = entries.ok_or_else(|| {
        anyhow::Error::new(TreeTNOperationError::ZipupBlockEntriesOverflow {
            node: node.clone(),
            max_block_entries,
            context: String::new(),
        })
    })?;
    if entries > max_block_entries {
        return Err(anyhow::Error::new(
            TreeTNOperationError::ZipupBlockEntriesLimitExceeded {
                node,
                entries,
                max_block_entries,
                context: String::new(),
            },
        ));
    }
    Ok(())
}

thread_local! {
    /// How many zip-up nodes this thread has emitted without a contraction or
    /// factorization because the second operand is the identity there (see
    /// [`TreeTN::contract_zipup_skipping_identity_nodes`]).
    ///
    /// A per-thread diagnostic for tests: they assert that a partial apply skips
    /// the nodes its operator does not touch and that the skipped nodes come out
    /// unchanged. It counts work avoided and never affects a result.
    static ZIPUP_IDENTITY_NODE_SKIPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Value of this thread's [`ZIPUP_IDENTITY_NODE_SKIPS`] counter.
pub(crate) fn zipup_identity_node_skips() -> usize {
    ZIPUP_IDENTITY_NODE_SKIPS.with(std::cell::Cell::get)
}

/// Whether the caller asked for an exact zip-up.
///
/// Exactness is an **opt-in**, never an inference from the caller's silence. It
/// is requested only by an SVD policy whose threshold is exactly zero (no
/// truncation is possible anywhere in the zip-up) and no [`max_bond_dim`].
/// Anything else — an absent policy, which resolves to the process-wide default
/// cutoff at the factorizer, or a cap, which truncates the block itself — keeps
/// the truncating SVD schedule, so no caller's numerics change without them
/// asking for it.
///
/// An exact request has two consequences:
///
/// - every zip-up block is factorized by untruncated QR instead of SVD
///   ([`zipup_block_options`], #1285);
/// - a leaf whose second operand is the identity is emitted unchanged instead
///   of being contracted and factorized (#1186). Skipping a node is a pure
///   relabeling of the parent's view only because no factorization of the
///   schedule truncates (#1197); that holds for QR with a zero tolerance as it
///   did for the zero-threshold SVD.
///
/// The earlier form of this guard derived exactness from `svd_policy.is_none()`,
/// which is vacuous: `None` means "resolve the default", and the default is a
/// relative `1e-12` cutoff (`core::defaults::svd`), itself a mutable global that
/// another part of the program can change.
///
/// `form` must be [`CanonicalForm::Unitary`]: the LU and CI forms factorize by
/// their own pivoted decompositions and keep them.
fn zipup_is_exact(
    form: CanonicalForm,
    svd_policy: Option<SvdTruncationPolicy>,
    max_bond_dim: Option<usize>,
) -> bool {
    if form != CanonicalForm::Unitary || max_bond_dim.is_some() {
        return false;
    }
    svd_policy.is_some_and(|policy| policy.threshold == 0.0)
}

/// Left-canonical factorization options for one zip-up block.
///
/// An exact request ([`zipup_is_exact`]) factorizes by QR with a zero row
/// tolerance (#1285). Every row of `R` is retained, so each bond is
/// `min(rows, cols)` of its block, the same width the zero-threshold SVD keeps,
/// and the block is reproduced to roundoff. An exact factorization needs no
/// singular values: rank reduction belongs to the later compression, and an
/// SVD of every block (up to 8192 x 2496 for two interleaved axes at R = 10)
/// spends almost all of the application's time computing values it never uses.
///
/// Every other request keeps `alg` with the caller's policy and cap.
fn zipup_block_options(
    alg: FactorizeAlg,
    form: CanonicalForm,
    svd_policy: Option<SvdTruncationPolicy>,
    max_bond_dim: Option<usize>,
) -> Result<FactorizeOptions> {
    if zipup_is_exact(form, svd_policy, max_bond_dim) {
        let options = FactorizeOptions::qr()
            .with_canonical(Canonical::Left)
            .with_qr_rtol(0.0);
        options
            .validate()
            .context("invalid exact zipup factorization options")?;
        return Ok(options);
    }
    zipup_factorize_options(alg, Canonical::Left, svd_policy, max_bond_dim)
}

/// Sum out the identity bonds of skipped nodes that the given block still
/// carries. Every such bond is an edge the operator extension created outside
/// the operator's own support, so it is one of its dimension-one dummy links and
/// summing it out drops the leg exactly; a wider leg would mean the caller
/// handed in a bond of the operator itself, and a silent sum would be wrong.
fn sum_out_identity_legs<T: TensorLike>(
    tensor: &T,
    legs: &[T::Index],
    leaves: &dyn LeafOps<T>,
) -> Result<T> {
    if legs.is_empty() {
        return Ok(tensor.clone());
    }
    if let Some(wide) = legs.iter().find(|leg| leg.dim() != 1) {
        return Err(anyhow::anyhow!(
            "contract_zipup_with: identity bond {:?} has dimension {} instead of one",
            wide.id(),
            wide.dim()
        ));
    }
    let ones = leaves
        .ones(legs)
        .context("Failed to build the identity legs' ones tensor")?;
    leaves
        .contract_pair(&ones, tensor)
        .context("Failed to sum out an identity leg")
}

/// The node-local identities an [`apply`](crate::operator::apply_linear_operator)
/// adds to a partial operator, as `(input internal, output internal)` site index
/// pairs per node.
///
/// Empty for every other contract caller.
pub(crate) type IdentityNodes<I, V> = std::collections::HashMap<V, Vec<(I, I)>>;

fn zipup_factorize_options(
    alg: FactorizeAlg,
    canonical: Canonical,
    svd_policy: Option<SvdTruncationPolicy>,
    max_bond_dim: Option<usize>,
) -> Result<FactorizeOptions> {
    let mut options = match alg {
        FactorizeAlg::RSVD => FactorizeOptions::rsvd(max_bond_dim.unwrap_or(0)),
        FactorizeAlg::SVD => FactorizeOptions::svd(),
        FactorizeAlg::QR => FactorizeOptions::qr(),
        FactorizeAlg::LU => FactorizeOptions::lu(),
        FactorizeAlg::CI => FactorizeOptions::ci(),
    }
    .with_canonical(canonical);
    if let Some(max_bond_dim) = max_bond_dim {
        options = options.with_max_bond_dim(max_bond_dim);
    }
    if let Some(policy) = svd_policy {
        options = options.with_svd_policy(policy);
    }
    options
        .validate()
        .context("invalid zipup factorization options")?;
    Ok(options)
}

// ---------------------------------------------------------------------------
// Zip-up leaf execution strategy (issue #859 F7)
// ---------------------------------------------------------------------------

/// Column-major host values of a dense tensor, for [`LeafOps::dense_from_values`].
pub(crate) enum DenseValues {
    Real(Vec<f64>),
    Complex(Vec<num_complex::Complex64>),
}

/// Per-leaf execution strategy for the contraction schedules (zip-up and fit).
///
/// `GlobalLeaves` keeps every existing call site unchanged (process-global
/// route); `SessionLeaves` runs the same leaves in a caller-owned context and
/// serves `IdxTensor` networks - the tensor type every in-repo TreeTN network
/// uses - with a typed error for anything else rather than a silent global
/// run. The public context entries select the session strategy statically for
/// `IdxTensor` networks.
pub(crate) trait LeafOps<T>
where
    T: TensorLike,
{
    /// Contract two node tensors.
    fn contract_pair(&self, lhs: &T, rhs: &T) -> Result<T>;

    /// Contract a small tensor list (the zip-up `R + A + B` blocks).
    fn contract_list(&self, tensors: &[T]) -> Result<T>;

    /// Contract a list of tensor references (the fit environments' inputs).
    fn contract_refs(&self, tensors: &[&T]) -> Result<T>;

    /// Outer-product two tensors that share no contracted index (the fit
    /// environment's disconnected components).
    fn outer_product(&self, lhs: &T, rhs: &T) -> Result<T>;

    /// Element-wise complex conjugate of `tensor`.
    fn conj(&self, tensor: &T) -> Result<T> {
        Ok(tensor.conj())
    }

    /// Build an all-ones tensor on `indices`.
    fn ones(&self, indices: &[T::Index]) -> Result<T> {
        T::ones(indices).map_err(anyhow::Error::from)
    }

    /// Build a dense tensor on `indices` from column-major host values.
    fn dense_from_values(&self, indices: Vec<T::Index>, values: DenseValues) -> Result<T> {
        match values {
            DenseValues::Real(values) => T::from_dense(indices, values),
            DenseValues::Complex(values) => T::from_dense(indices, values),
        }
        .map_err(anyhow::Error::from)
    }

    /// The value of a rank-zero `tensor`.
    fn read_scalar(&self, tensor: &T) -> Result<AnyScalar> {
        tensor.to_scalar().map_err(anyhow::Error::from)
    }

    /// Scale `tensor` by `scalar`.
    fn scale(&self, tensor: &T, scalar: AnyScalar) -> Result<T> {
        tensor.scale(scalar).map_err(anyhow::Error::from)
    }

    /// Linear combination `a * lhs + b * rhs`.
    fn axpby(&self, lhs: &T, a: AnyScalar, rhs: &T, b: AnyScalar) -> Result<T> {
        lhs.axpby(a, rhs, b).map_err(anyhow::Error::from)
    }

    /// Frobenius norm of `tensor`.
    fn tensor_norm(&self, tensor: &T) -> Result<f64> {
        tensor.norm().map_err(anyhow::Error::from)
    }

    /// Add a new dimension-one axis `index` at `axis` (the singleton-boundary
    /// move of `factorize_allowing_empty_side`).
    fn stack_new_index(&self, tensor: &T, index: T::Index, axis: isize) -> Result<T> {
        T::stack_along_new_index(&[tensor], index, axis).map_err(anyhow::Error::from)
    }

    /// Select `position` of the dimension-one axis `index` (the inverse
    /// singleton-boundary move).
    fn select_position(&self, tensor: &T, index: &T::Index, position: usize) -> Result<T> {
        tensor
            .select_indices(std::slice::from_ref(index), &[position])
            .map_err(anyhow::Error::from)
    }

    /// If `tensor` is a structured identity/bridge delta that this `LeafOps`
    /// implementation cannot contract directly, return its index equivalence
    /// classes so zip-up can apply it algebraically on the dense operands.
    fn structured_delta_classes(&self, _tensor: &T) -> Option<Vec<Vec<T::Index>>> {
        None
    }

    /// Factorize `tensor` against `left_inds` (the direct factorization the
    /// general-graph path used).
    fn factorize(
        &self,
        tensor: &T,
        left_inds: &[T::Index],
        options: &FactorizeOptions,
    ) -> Result<tensor4all_core::FactorizeResult<T>>;

    /// Factorize using a continuous caller-owned stream.
    fn factorize_with_rng(
        &self,
        tensor: &T,
        left_inds: &[T::Index],
        options: &FactorizeOptions,
        rng: &mut dyn rand::RngCore,
    ) -> Result<tensor4all_core::FactorizeResult<T>> {
        tensor
            .factorize_with_rng(left_inds, options, rng)
            .map_err(anyhow::Error::from)
    }

    /// Factorize `tensor` against `left_inds` with the automatic Gram
    /// shortcut (the chain path's call).
    fn factorize_auto(
        &self,
        tensor: &T,
        left_inds: &[T::Index],
        options: &FactorizeOptions,
    ) -> Result<tensor4all_core::FactorizeResult<T>>;
}

impl<T> std::fmt::Debug for dyn LeafOps<T> + '_
where
    T: TensorLike,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("LeafOps")
    }
}

/// The process-global route: exactly the calls the plain implementation makes.
pub(crate) struct GlobalLeaves;

impl<T> LeafOps<T> for GlobalLeaves
where
    T: TensorLike + TensorContractionLike + TensorFactorizationLike,
{
    fn contract_pair(&self, lhs: &T, rhs: &T) -> Result<T> {
        lhs.contract_pair(rhs).map_err(anyhow::Error::from)
    }

    fn contract_list(&self, tensors: &[T]) -> Result<T> {
        let refs: Vec<&T> = tensors.iter().collect();
        T::contract(&refs).map_err(anyhow::Error::from)
    }

    fn contract_refs(&self, tensors: &[&T]) -> Result<T> {
        T::contract(tensors).map_err(anyhow::Error::from)
    }

    fn outer_product(&self, lhs: &T, rhs: &T) -> Result<T> {
        lhs.outer_product(rhs).map_err(anyhow::Error::from)
    }

    fn factorize(
        &self,
        tensor: &T,
        left_inds: &[T::Index],
        options: &FactorizeOptions,
    ) -> Result<tensor4all_core::FactorizeResult<T>> {
        tensor
            .factorize(left_inds, options)
            .map_err(anyhow::Error::from)
    }

    fn factorize_auto(
        &self,
        tensor: &T,
        left_inds: &[T::Index],
        options: &FactorizeOptions,
    ) -> Result<tensor4all_core::FactorizeResult<T>> {
        tensor
            .factorize_auto(left_inds, options)
            .map_err(anyhow::Error::from)
    }
}

/// The caller-owned-context route: session-scoped contractions
/// (`contract_pair_on_session`) and factorizations (`factorize_in`) on
/// `IdxTensor` networks. The `factorize_auto` Gram shortcut has no
/// context-scoped twin, so the session strategy uses the direct truncated-SVD
/// factorization with the same options; results agree to tight tolerance
/// (recorded in `docs/design/859-f7-consumer-inventory.md`).
pub(crate) struct SessionLeaves(pub(crate) tensor4all_tensorbackend::ExecutionContext);

impl SessionLeaves {
    /// Adopt an operand into the session's own eager runtime.
    ///
    /// This is an explicit **dense readback and rebuild**: the operand's dense
    /// payload is read (`dense_host_values`, which enters no runtime for the host
    /// tensors that session operations return) and reconstructed inside the context
    /// (`from_dense_in`), so it costs the operand's dense size per leaf. It is
    /// required because the plain helpers build some intermediates - for
    /// example the singleton boundaries of `factorize_allowing_empty_side` -
    /// on the process-global route, and because a session's own results carry
    /// the session's eager AD context: operands from different AD contexts
    /// fail the next operation even when every tensor validates against the
    /// same execution context. Compact storages (diagonal) are refused rather
    /// than silently densified.
    fn adopt_dense_readback(
        &self,
        tensor: &tensor4all_core::IdxTensor,
    ) -> Result<tensor4all_core::IdxTensor> {
        if tensor.is_diag() {
            return Err(anyhow::anyhow!(
                "context adoption refuses compact (diagonal) operands rather \
                 than silently densifying them"
            ));
        }
        let indices = tensor.external_indices().to_vec();
        if tensor.is_f64() {
            let values = tensor
                .dense_host_values::<f64>()
                .map_err(|error| anyhow::anyhow!("context adoption readback failed: {error}"))?;
            tensor4all_core::IdxTensor::from_dense_in(&self.0, indices, values)
                .map_err(|error| anyhow::anyhow!("context adoption failed: {error}"))
        } else if tensor.is_c64() {
            let values = tensor
                .dense_host_values::<num_complex::Complex64>()
                .map_err(|error| anyhow::anyhow!("context adoption readback failed: {error}"))?;
            tensor4all_core::IdxTensor::from_dense_in(&self.0, indices, values)
                .map_err(|error| anyhow::anyhow!("context adoption failed: {error}"))
        } else {
            Err(anyhow::anyhow!(
                "context adoption supports f64 and Complex64 tensors only"
            ))
        }
    }
}

/// The explicit-session route: the same leaves as [`SessionLeaves`], executed on a session the
/// caller has already entered instead of one this crate opens.
///
/// This is the route a scheduler-owned lane uses: the caller's session is reborrowed per leaf, no
/// context is entered, and the results are published as runtime-free dense host tensors. The leaves
/// share every algorithm with the other routes; only the execution differs.
pub(crate) struct SessionViewLeaves<'a, 'session> {
    session: std::cell::RefCell<&'a mut tensor4all_tensorbackend::explicit::Session<'session>>,
}

/// Build the all-ones unit tensor on `indices` as a runtime-free host tensor.
///
/// Every `LeafOps::ones` impl in this file (all the session-route leaves, and any future leaves
/// type, session-based or not) should share this. Building on the host even when the caller
/// holds a session is deliberate and admitted by the session-admission rules: a compact host
/// tensor carries no execution runtime, so it needs no session to be created, and every session
/// operation that later consumes it (`contract_pair_on_session`, ...) accepts runtime-free
/// operands. Routing it through the session instead would make the leaf re-enter the caller's
/// already-borrowed session (`RefCell` double borrow) or, on a scheduler-owned lane, wait on the
/// lane that is currently running this leaf - a deadlock, not a fix.
fn host_ones(indices: &[tensor4all_core::DynIndex]) -> Result<tensor4all_core::IdxTensor> {
    let len = indices.iter().try_fold(1usize, |acc, idx| {
        acc.checked_mul(idx.dim())
            .ok_or_else(|| anyhow::anyhow!("ones tensor size overflow"))
    })?;
    tensor4all_core::IdxTensor::from_dense_compact(indices.to_vec(), vec![1.0_f64; len])
        .map_err(anyhow::Error::from)
}

/// Build a dense tensor from host values as a runtime-free host tensor, for the
/// same reasons as [`host_ones`].
fn host_dense(
    indices: Vec<tensor4all_core::DynIndex>,
    values: DenseValues,
) -> Result<tensor4all_core::IdxTensor> {
    match values {
        DenseValues::Real(values) => {
            tensor4all_core::IdxTensor::from_dense_compact(indices, values)
        }
        DenseValues::Complex(values) => {
            tensor4all_core::IdxTensor::from_dense_compact(indices, values)
        }
    }
    .map_err(anyhow::Error::from)
}

/// The value of a rank-zero tensor, read on `session`.
///
/// `TensorConstructionLike::to_scalar` reads a runtime-free host tensor, which is
/// what the session operations return, through the process-global runtime.
pub(crate) fn read_scalar_on_session(
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    tensor: &tensor4all_core::IdxTensor,
) -> Result<AnyScalar> {
    let rank = tensor.indices().len();
    anyhow::ensure!(rank == 0, "expected a rank-zero tensor, got rank {rank}");
    tensor4all_core::sum_on_session(session, tensor).map_err(anyhow::Error::from)
}

fn contract_all_on_session(
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    tensors: &[&tensor4all_core::IdxTensor],
) -> Result<tensor4all_core::IdxTensor> {
    contract_with_options_on_session(session, tensors, tensor4all_core::ContractionOptions::new())
        .map_err(anyhow::Error::from)
}

impl<'a, 'session> SessionViewLeaves<'a, 'session> {
    pub(crate) fn new(
        session: &'a mut tensor4all_tensorbackend::explicit::Session<'session>,
    ) -> Self {
        Self {
            session: std::cell::RefCell::new(session),
        }
    }

    fn with_session<R>(
        &self,
        f: impl FnOnce(&mut tensor4all_tensorbackend::explicit::Session<'_>) -> Result<R>,
    ) -> Result<R> {
        let mut session = self.session.borrow_mut();
        f(&mut session)
    }

    fn contract(
        &self,
        lhs: &tensor4all_core::IdxTensor,
        rhs: &tensor4all_core::IdxTensor,
    ) -> Result<tensor4all_core::IdxTensor> {
        self.with_session(|session| {
            contract_pair_on_session(session, lhs, rhs, PairwiseContractionOptions::new())
                .map_err(anyhow::Error::from)
        })
    }

    fn contract_all(
        &self,
        tensors: &[&tensor4all_core::IdxTensor],
    ) -> Result<tensor4all_core::IdxTensor> {
        let mut session = self.session.borrow_mut();
        contract_all_on_session(&mut session, tensors)
    }
}

struct ZipupBlockLimit {
    node_name: String,
    max_block_entries: usize,
}

fn zipup_block_limit<V: Debug>(
    node: &V,
    max_block_entries: Option<usize>,
) -> Option<ZipupBlockLimit> {
    max_block_entries.map(|max_block_entries| ZipupBlockLimit {
        node_name: format!("{node:?}"),
        max_block_entries,
    })
}

fn apply_structured_delta_block<T: TensorLike>(
    mut r_list: Vec<T>,
    mut tensor_a: T,
    tensor_b: &T,
    classes: &[Vec<T::Index>],
    orphan_legs: &[T::Index],
    block_limit: Option<ZipupBlockLimit>,
    leaves: &dyn LeafOps<T>,
) -> Result<T> {
    if tensor_b.is_complex() && !tensor_a.is_complex() {
        tensor_a = leaves.scale(&tensor_a, AnyScalar::new_complex(1.0, 0.0))?;
    }
    let mut dummy_legs = Vec::new();
    for group in classes {
        match group.as_slice() {
            [u, v] => {
                let a_inds = tensor_a.external_indices();
                let a_has_u = a_inds.contains(u);
                let a_has_v = a_inds.contains(v);
                if a_has_u && !a_has_v {
                    tensor_a = tensor_a.replaceind(u, v)?;
                } else if a_has_v && !a_has_u {
                    tensor_a = tensor_a.replaceind(v, u)?;
                } else {
                    for r in &mut r_list {
                        let r_inds = r.external_indices();
                        if r_inds.contains(u) {
                            *r = r.replaceind(u, v)?;
                            break;
                        } else if r_inds.contains(v) {
                            *r = r.replaceind(v, u)?;
                            break;
                        }
                    }
                }
            }
            [u] if u.dim() == 1 => {
                dummy_legs.push(u.clone());
            }
            _ => {
                return Err(anyhow::anyhow!(
                    "contract_zipup_with: unsupported structured delta class of size {}",
                    group.len()
                ));
            }
        }
    }
    let mut c_temp = if r_list.is_empty() {
        tensor_a
    } else {
        r_list.push(tensor_a);
        if let Some(limit) = block_limit.as_ref() {
            let tensors: Vec<&T> = r_list.iter().collect();
            check_zipup_block_entries_named(&limit.node_name, &tensors, limit.max_block_entries)?;
        }
        leaves
            .contract_list(&r_list)
            .context("Failed to contract dense operands across structured delta")?
    };
    for leg in dummy_legs {
        let in_c = c_temp.external_indices().contains(&leg);
        if in_c {
            c_temp = sum_out_identity_legs(&c_temp, std::slice::from_ref(&leg), leaves)?;
        } else if !orphan_legs.contains(&leg) {
            let ones = leaves.ones(std::slice::from_ref(&leg))?;
            if let Some(limit) = block_limit.as_ref() {
                check_zipup_block_entries_named(
                    &limit.node_name,
                    &[&c_temp, &ones],
                    limit.max_block_entries,
                )?;
            }
            c_temp = leaves.outer_product(&c_temp, &ones)?;
        }
    }
    Ok(c_temp)
}

impl LeafOps<tensor4all_core::IdxTensor> for SessionViewLeaves<'_, '_> {
    fn structured_delta_classes(
        &self,
        tensor: &tensor4all_core::IdxTensor,
    ) -> Option<Vec<Vec<tensor4all_core::DynIndex>>> {
        tensor.delta_index_groups()
    }
    fn ones(&self, indices: &[tensor4all_core::DynIndex]) -> Result<tensor4all_core::IdxTensor> {
        host_ones(indices)
    }

    fn dense_from_values(
        &self,
        indices: Vec<tensor4all_core::DynIndex>,
        values: DenseValues,
    ) -> Result<tensor4all_core::IdxTensor> {
        host_dense(indices, values)
    }

    fn read_scalar(&self, tensor: &tensor4all_core::IdxTensor) -> Result<AnyScalar> {
        read_scalar_on_session(&mut self.session.borrow_mut(), tensor)
    }

    fn scale(
        &self,
        tensor: &tensor4all_core::IdxTensor,
        scalar: AnyScalar,
    ) -> Result<tensor4all_core::IdxTensor> {
        let mut session = self.session.borrow_mut();
        tensor4all_core::scale_on_session(&mut session, tensor, scalar).map_err(anyhow::Error::from)
    }

    fn axpby(
        &self,
        lhs: &tensor4all_core::IdxTensor,
        a: AnyScalar,
        rhs: &tensor4all_core::IdxTensor,
        b: AnyScalar,
    ) -> Result<tensor4all_core::IdxTensor> {
        let mut session = self.session.borrow_mut();
        tensor4all_core::axpby_on_session(&mut session, lhs, a, rhs, b).map_err(anyhow::Error::from)
    }

    fn tensor_norm(&self, tensor: &tensor4all_core::IdxTensor) -> Result<f64> {
        let mut session = self.session.borrow_mut();
        tensor4all_core::norm_on_session(&mut session, tensor).map_err(anyhow::Error::from)
    }

    fn stack_new_index(
        &self,
        tensor: &tensor4all_core::IdxTensor,
        index: tensor4all_core::DynIndex,
        axis: isize,
    ) -> Result<tensor4all_core::IdxTensor> {
        let mut session = self.session.borrow_mut();
        tensor4all_core::stack_along_new_index_on_session(&mut session, &[tensor], index, axis)
            .map_err(anyhow::Error::from)
    }

    fn select_position(
        &self,
        tensor: &tensor4all_core::IdxTensor,
        index: &tensor4all_core::DynIndex,
        position: usize,
    ) -> Result<tensor4all_core::IdxTensor> {
        let mut session = self.session.borrow_mut();
        tensor4all_core::select_indices_on_session(
            &mut session,
            tensor,
            std::slice::from_ref(index),
            &[position],
        )
        .map_err(anyhow::Error::from)
    }

    fn contract_pair(
        &self,
        lhs: &tensor4all_core::IdxTensor,
        rhs: &tensor4all_core::IdxTensor,
    ) -> Result<tensor4all_core::IdxTensor> {
        self.contract(lhs, rhs)
    }

    fn contract_list(
        &self,
        tensors: &[tensor4all_core::IdxTensor],
    ) -> Result<tensor4all_core::IdxTensor> {
        let refs = tensors.iter().collect::<Vec<_>>();
        self.contract_all(&refs)
    }

    fn contract_refs(
        &self,
        tensors: &[&tensor4all_core::IdxTensor],
    ) -> Result<tensor4all_core::IdxTensor> {
        self.contract_all(tensors)
    }

    fn outer_product(
        &self,
        lhs: &tensor4all_core::IdxTensor,
        rhs: &tensor4all_core::IdxTensor,
    ) -> Result<tensor4all_core::IdxTensor> {
        self.contract(lhs, rhs)
    }

    fn conj(&self, tensor: &tensor4all_core::IdxTensor) -> Result<tensor4all_core::IdxTensor> {
        let mut session = self.session.borrow_mut();
        tensor4all_core::conj_on_session(&mut session, tensor).map_err(anyhow::Error::from)
    }

    fn factorize(
        &self,
        tensor: &tensor4all_core::IdxTensor,
        left_inds: &[tensor4all_core::DynIndex],
        options: &FactorizeOptions,
    ) -> Result<tensor4all_core::FactorizeResult<tensor4all_core::IdxTensor>> {
        self.with_session(|session| {
            factorize_on_session(session, tensor, left_inds, options)
                .map_err(|error| anyhow::anyhow!("session factorization failed: {error}"))
        })
    }

    /// The Gram shortcut has no session twin, so the session route factorizes directly with the
    /// same options.
    fn factorize_with_rng(
        &self,
        tensor: &tensor4all_core::IdxTensor,
        left_inds: &[tensor4all_core::DynIndex],
        options: &FactorizeOptions,
        rng: &mut dyn rand::RngCore,
    ) -> Result<tensor4all_core::FactorizeResult<tensor4all_core::IdxTensor>> {
        self.with_session(|session| {
            tensor4all_core::factorize_with_rng_on_session(session, tensor, left_inds, options, rng)
                .map_err(anyhow::Error::from)
        })
    }

    fn factorize_auto(
        &self,
        tensor: &tensor4all_core::IdxTensor,
        left_inds: &[tensor4all_core::DynIndex],
        options: &FactorizeOptions,
    ) -> Result<tensor4all_core::FactorizeResult<tensor4all_core::IdxTensor>> {
        self.factorize(tensor, left_inds, options)
    }
}

/// Shared-cell variant of [`SessionViewLeaves`] so callers that need both
/// boxed `LeafOps` (such as `FitUpdater` or `RandomizedLeaves`) and
/// `ZipupCenterOps` or `log_norm_on_session` can reborrow the same caller
/// `Session` without cloning or entering the process-global backend.
#[derive(Clone, Copy)]
pub(crate) struct SharedSessionLeaves<'a, 'b, 'session> {
    session: &'a std::cell::RefCell<&'b mut tensor4all_tensorbackend::explicit::Session<'session>>,
}

impl<'a, 'b, 'session> SharedSessionLeaves<'a, 'b, 'session> {
    pub(crate) fn new(
        session: &'a std::cell::RefCell<
            &'b mut tensor4all_tensorbackend::explicit::Session<'session>,
        >,
    ) -> Self {
        Self { session }
    }

    fn contract(
        &self,
        lhs: &tensor4all_core::IdxTensor,
        rhs: &tensor4all_core::IdxTensor,
    ) -> Result<tensor4all_core::IdxTensor> {
        let mut session = self.session.borrow_mut();
        contract_pair_on_session(&mut session, lhs, rhs, PairwiseContractionOptions::new())
            .map_err(anyhow::Error::from)
    }

    fn contract_all(
        &self,
        tensors: &[&tensor4all_core::IdxTensor],
    ) -> Result<tensor4all_core::IdxTensor> {
        let mut session = self.session.borrow_mut();
        contract_all_on_session(&mut session, tensors)
    }
}

impl LeafOps<tensor4all_core::IdxTensor> for SharedSessionLeaves<'_, '_, '_> {
    fn structured_delta_classes(
        &self,
        tensor: &tensor4all_core::IdxTensor,
    ) -> Option<Vec<Vec<tensor4all_core::DynIndex>>> {
        tensor.delta_index_groups()
    }
    fn ones(&self, indices: &[tensor4all_core::DynIndex]) -> Result<tensor4all_core::IdxTensor> {
        host_ones(indices)
    }

    fn dense_from_values(
        &self,
        indices: Vec<tensor4all_core::DynIndex>,
        values: DenseValues,
    ) -> Result<tensor4all_core::IdxTensor> {
        host_dense(indices, values)
    }

    fn read_scalar(&self, tensor: &tensor4all_core::IdxTensor) -> Result<AnyScalar> {
        read_scalar_on_session(&mut self.session.borrow_mut(), tensor)
    }

    fn scale(
        &self,
        tensor: &tensor4all_core::IdxTensor,
        scalar: AnyScalar,
    ) -> Result<tensor4all_core::IdxTensor> {
        let mut session = self.session.borrow_mut();
        tensor4all_core::scale_on_session(&mut session, tensor, scalar).map_err(anyhow::Error::from)
    }

    fn axpby(
        &self,
        lhs: &tensor4all_core::IdxTensor,
        a: AnyScalar,
        rhs: &tensor4all_core::IdxTensor,
        b: AnyScalar,
    ) -> Result<tensor4all_core::IdxTensor> {
        let mut session = self.session.borrow_mut();
        tensor4all_core::axpby_on_session(&mut session, lhs, a, rhs, b).map_err(anyhow::Error::from)
    }

    fn tensor_norm(&self, tensor: &tensor4all_core::IdxTensor) -> Result<f64> {
        let mut session = self.session.borrow_mut();
        tensor4all_core::norm_on_session(&mut session, tensor).map_err(anyhow::Error::from)
    }

    fn stack_new_index(
        &self,
        tensor: &tensor4all_core::IdxTensor,
        index: tensor4all_core::DynIndex,
        axis: isize,
    ) -> Result<tensor4all_core::IdxTensor> {
        let mut session = self.session.borrow_mut();
        tensor4all_core::stack_along_new_index_on_session(&mut session, &[tensor], index, axis)
            .map_err(anyhow::Error::from)
    }

    fn select_position(
        &self,
        tensor: &tensor4all_core::IdxTensor,
        index: &tensor4all_core::DynIndex,
        position: usize,
    ) -> Result<tensor4all_core::IdxTensor> {
        let mut session = self.session.borrow_mut();
        tensor4all_core::select_indices_on_session(
            &mut session,
            tensor,
            std::slice::from_ref(index),
            &[position],
        )
        .map_err(anyhow::Error::from)
    }

    fn contract_pair(
        &self,
        lhs: &tensor4all_core::IdxTensor,
        rhs: &tensor4all_core::IdxTensor,
    ) -> Result<tensor4all_core::IdxTensor> {
        self.contract(lhs, rhs)
    }

    fn contract_list(
        &self,
        tensors: &[tensor4all_core::IdxTensor],
    ) -> Result<tensor4all_core::IdxTensor> {
        let refs = tensors.iter().collect::<Vec<_>>();
        self.contract_all(&refs)
    }

    fn contract_refs(
        &self,
        tensors: &[&tensor4all_core::IdxTensor],
    ) -> Result<tensor4all_core::IdxTensor> {
        self.contract_all(tensors)
    }

    fn outer_product(
        &self,
        lhs: &tensor4all_core::IdxTensor,
        rhs: &tensor4all_core::IdxTensor,
    ) -> Result<tensor4all_core::IdxTensor> {
        self.contract(lhs, rhs)
    }

    fn conj(&self, tensor: &tensor4all_core::IdxTensor) -> Result<tensor4all_core::IdxTensor> {
        let mut session = self.session.borrow_mut();
        tensor4all_core::conj_on_session(&mut session, tensor).map_err(anyhow::Error::from)
    }

    fn factorize(
        &self,
        tensor: &tensor4all_core::IdxTensor,
        left_inds: &[tensor4all_core::DynIndex],
        options: &FactorizeOptions,
    ) -> Result<tensor4all_core::FactorizeResult<tensor4all_core::IdxTensor>> {
        let mut session = self.session.borrow_mut();
        factorize_on_session(&mut session, tensor, left_inds, options)
            .map_err(|error| anyhow::anyhow!("session factorization failed: {error}"))
    }

    fn factorize_with_rng(
        &self,
        tensor: &tensor4all_core::IdxTensor,
        left_inds: &[tensor4all_core::DynIndex],
        options: &FactorizeOptions,
        rng: &mut dyn rand::RngCore,
    ) -> Result<tensor4all_core::FactorizeResult<tensor4all_core::IdxTensor>> {
        let mut session = self.session.borrow_mut();
        tensor4all_core::factorize_with_rng_on_session(
            &mut session,
            tensor,
            left_inds,
            options,
            rng,
        )
        .map_err(anyhow::Error::from)
    }

    fn factorize_auto(
        &self,
        tensor: &tensor4all_core::IdxTensor,
        left_inds: &[tensor4all_core::DynIndex],
        options: &FactorizeOptions,
    ) -> Result<tensor4all_core::FactorizeResult<tensor4all_core::IdxTensor>> {
        self.factorize(tensor, left_inds, options)
    }
}

impl<V> ZipupCenterOps<tensor4all_core::IdxTensor, V> for SharedSessionLeaves<'_, '_, '_>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    fn canonicalize_unitary(
        &self,
        tn: &mut TreeTN<tensor4all_core::IdxTensor, V>,
        center: V,
        context_name: &str,
    ) -> Result<()> {
        let mut session = self.session.borrow_mut();
        tn.canonicalize_impl_on_session(
            [center],
            CanonicalForm::Unitary,
            context_name,
            &mut session,
        )
    }

    fn canonicalize_unitary_with_identity_nodes(
        &self,
        tn: &mut TreeTN<tensor4all_core::IdxTensor, V>,
        center: V,
        identity_nodes: &IdentityNodes<tensor4all_core::DynIndex, V>,
        context_name: &str,
    ) -> Result<()> {
        if identity_nodes.is_empty() {
            return self.canonicalize_unitary(tn, center, context_name);
        }
        let mut session = self.session.borrow_mut();
        tn.canonicalize_impl_on_session_skipping_nodes(
            [center],
            CanonicalForm::Unitary,
            context_name,
            identity_nodes,
            &mut session,
        )
    }

    fn truncate_unitary(
        &self,
        tn: &mut TreeTN<tensor4all_core::IdxTensor, V>,
        center: V,
        svd_policy: Option<SvdTruncationPolicy>,
        max_bond_dim: Option<usize>,
        context_name: &str,
    ) -> Result<()> {
        let mut session = self.session.borrow_mut();
        tn.truncate_impl_on_session(
            [center],
            svd_policy,
            max_bond_dim,
            context_name,
            &mut session,
            None,
        )
    }

    fn contract_root_pair(
        &self,
        a: &tensor4all_core::IdxTensor,
        b: &tensor4all_core::IdxTensor,
    ) -> Result<tensor4all_core::IdxTensor> {
        self.contract_pair(a, b)
    }
}

pub(crate) trait ZipupCenterOps<T, V>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    fn canonicalize_unitary(
        &self,
        tn: &mut TreeTN<T, V>,
        center: V,
        context_name: &str,
    ) -> Result<()>;

    fn canonicalize_unitary_with_identity_nodes(
        &self,
        tn: &mut TreeTN<T, V>,
        center: V,
        _identity_nodes: &IdentityNodes<T::Index, V>,
        context_name: &str,
    ) -> Result<()> {
        self.canonicalize_unitary(tn, center, context_name)
    }

    fn truncate_unitary(
        &self,
        tn: &mut TreeTN<T, V>,
        center: V,
        svd_policy: Option<SvdTruncationPolicy>,
        max_bond_dim: Option<usize>,
        context_name: &str,
    ) -> Result<()>;

    fn contract_root_pair(&self, a: &T, b: &T) -> Result<T>;
}

struct GlobalZipupCenterOps;

impl<T, V> ZipupCenterOps<T, V> for GlobalZipupCenterOps
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    fn canonicalize_unitary(
        &self,
        tn: &mut TreeTN<T, V>,
        center: V,
        context_name: &str,
    ) -> Result<()> {
        tn.canonicalize_impl([center], CanonicalForm::Unitary, context_name)
    }

    fn truncate_unitary(
        &self,
        tn: &mut TreeTN<T, V>,
        center: V,
        svd_policy: Option<SvdTruncationPolicy>,
        max_bond_dim: Option<usize>,
        context_name: &str,
    ) -> Result<()> {
        tn.truncate_impl([center], svd_policy, max_bond_dim, context_name)
    }

    fn contract_root_pair(&self, a: &T, b: &T) -> Result<T> {
        T::contract(&[a, b]).map_err(anyhow::Error::from)
    }
}

impl<V> ZipupCenterOps<tensor4all_core::IdxTensor, V> for SessionViewLeaves<'_, '_>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    fn canonicalize_unitary(
        &self,
        tn: &mut TreeTN<tensor4all_core::IdxTensor, V>,
        center: V,
        context_name: &str,
    ) -> Result<()> {
        let mut session = self.session.borrow_mut();
        tn.canonicalize_impl_on_session(
            [center],
            CanonicalForm::Unitary,
            context_name,
            &mut session,
        )
    }

    fn canonicalize_unitary_with_identity_nodes(
        &self,
        tn: &mut TreeTN<tensor4all_core::IdxTensor, V>,
        center: V,
        identity_nodes: &IdentityNodes<tensor4all_core::DynIndex, V>,
        context_name: &str,
    ) -> Result<()> {
        if identity_nodes.is_empty() {
            return self.canonicalize_unitary(tn, center, context_name);
        }
        let mut session = self.session.borrow_mut();
        tn.canonicalize_impl_on_session_skipping_nodes(
            [center],
            CanonicalForm::Unitary,
            context_name,
            identity_nodes,
            &mut session,
        )
    }

    fn truncate_unitary(
        &self,
        tn: &mut TreeTN<tensor4all_core::IdxTensor, V>,
        center: V,
        svd_policy: Option<SvdTruncationPolicy>,
        max_bond_dim: Option<usize>,
        context_name: &str,
    ) -> Result<()> {
        let mut session = self.session.borrow_mut();
        tn.truncate_impl_on_session(
            [center],
            svd_policy,
            max_bond_dim,
            context_name,
            &mut session,
            None,
        )
    }

    fn contract_root_pair(
        &self,
        a: &tensor4all_core::IdxTensor,
        b: &tensor4all_core::IdxTensor,
    ) -> Result<tensor4all_core::IdxTensor> {
        self.contract_pair(a, b)
    }
}

/// `SessionLeaves` deliberately keeps the trait defaults for `stack_new_index` and
/// `select_position`: `tensor4all-core` has no context-scoped (`_in`) twin of
/// `stack_along_new_index` / `select_indices` (only `stack_along_new_index_on_session` and
/// `select_indices_on_session`, which need an explicit `Session` this route does not hold). The
/// default builds the singleton-boundary tensor on the process-global route, and the next leaf
/// operation re-adopts it into the context through `adopt_dense_readback` (see its docs), so the
/// stacked index is the same as on the other routes.
impl LeafOps<tensor4all_core::IdxTensor> for SessionLeaves {
    // `stack_new_index` / `select_position` are deliberately NOT overridden:
    // `SessionLeaves` holds an `ExecutionContext`, not a session, and these two
    // moves are pure structural (layout) operations on a tensor that is already
    // owned by that context - the trait default runs them on the tensor's own
    // runtime. The session-borrowing leaves (`SessionViewLeaves`,
    // `SharedSessionLeaves`) override them only to reuse the caller's single
    // `&mut Session`. Adding `with_concrete_session` here would also add new
    // implicit-engine sites (#1376 ratchet) for no behavioral gain.
    fn ones(&self, indices: &[tensor4all_core::DynIndex]) -> Result<tensor4all_core::IdxTensor> {
        host_ones(indices)
    }

    fn dense_from_values(
        &self,
        indices: Vec<tensor4all_core::DynIndex>,
        values: DenseValues,
    ) -> Result<tensor4all_core::IdxTensor> {
        host_dense(indices, values)
    }

    fn read_scalar(&self, tensor: &tensor4all_core::IdxTensor) -> Result<AnyScalar> {
        self.adopt_dense_readback(tensor)?
            .to_scalar()
            .map_err(anyhow::Error::from)
    }

    fn contract_pair(
        &self,
        lhs: &tensor4all_core::IdxTensor,
        rhs: &tensor4all_core::IdxTensor,
    ) -> Result<tensor4all_core::IdxTensor> {
        let (lhs, rhs) = (
            self.adopt_dense_readback(lhs)?,
            self.adopt_dense_readback(rhs)?,
        );
        let (lhs, rhs) = (&lhs, &rhs);
        match &self.0 {
            tensor4all_tensorbackend::ExecutionContext::Cpu(cpu) => cpu
                .with_concrete_session(|session| {
                    contract_pair_on_session(session, lhs, rhs, PairwiseContractionOptions::new())
                })
                .map_err(anyhow::Error::from)?
                .map_err(anyhow::Error::from),
            #[allow(unreachable_patterns)]
            _ => Err(anyhow::anyhow!(
                "zip-up in a non-CPU execution context is not supported"
            )),
        }
    }

    fn contract_list(
        &self,
        tensors: &[tensor4all_core::IdxTensor],
    ) -> Result<tensor4all_core::IdxTensor> {
        if tensors.len() == 1 {
            return Ok(tensors[0].clone());
        }
        let mut acc = self.contract_pair(&tensors[0], &tensors[1])?;
        for tensor in &tensors[2..] {
            acc = self.contract_pair(&acc, tensor)?;
        }
        Ok(acc)
    }

    fn contract_refs(
        &self,
        tensors: &[&tensor4all_core::IdxTensor],
    ) -> Result<tensor4all_core::IdxTensor> {
        if tensors.len() == 1 {
            return self.adopt_dense_readback(tensors[0]);
        }
        let mut acc = self.contract_pair(tensors[0], tensors[1])?;
        for tensor in &tensors[2..] {
            acc = self.contract_pair(&acc, tensor)?;
        }
        Ok(acc)
    }

    fn outer_product(
        &self,
        lhs: &tensor4all_core::IdxTensor,
        rhs: &tensor4all_core::IdxTensor,
    ) -> Result<tensor4all_core::IdxTensor> {
        let (lhs, rhs) = (
            self.adopt_dense_readback(lhs)?,
            self.adopt_dense_readback(rhs)?,
        );
        lhs.outer_product(&rhs)
            .map_err(|error| anyhow::anyhow!("context outer product failed: {error}"))
    }

    fn factorize(
        &self,
        tensor: &tensor4all_core::IdxTensor,
        left_inds: &[tensor4all_core::DynIndex],
        options: &FactorizeOptions,
    ) -> Result<tensor4all_core::FactorizeResult<tensor4all_core::IdxTensor>> {
        let tensor = self.adopt_dense_readback(tensor)?;
        factorize_in(&tensor, left_inds, options, &self.0)
            .map_err(|error| anyhow::anyhow!("context factorization failed: {error}"))
    }

    /// The Gram shortcut has no context-scoped twin, so the session route
    /// factorizes directly with the same options.
    fn factorize_with_rng(
        &self,
        tensor: &tensor4all_core::IdxTensor,
        left_inds: &[tensor4all_core::DynIndex],
        options: &FactorizeOptions,
        rng: &mut dyn rand::RngCore,
    ) -> Result<tensor4all_core::FactorizeResult<tensor4all_core::IdxTensor>> {
        let tensor = self.adopt_dense_readback(tensor)?;
        tensor4all_core::factorize_with_rng_in(&tensor, left_inds, options, rng, &self.0)
            .map_err(anyhow::Error::from)
    }

    fn factorize_auto(
        &self,
        tensor: &tensor4all_core::IdxTensor,
        left_inds: &[tensor4all_core::DynIndex],
        options: &FactorizeOptions,
    ) -> Result<tensor4all_core::FactorizeResult<tensor4all_core::IdxTensor>> {
        factorize_in(tensor, left_inds, options, &self.0)
            .map_err(|error| anyhow::anyhow!("context factorization failed: {error}"))
    }
}

impl<T, V> TreeTN<T, V>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    /// Create a copy with all internal (link/bond) indices replaced by fresh IDs.
    ///
    /// External (site/physical) indices remain unchanged. This is useful when
    /// contracting two TreeTNs that might have overlapping internal index IDs.
    ///
    /// # Returns
    /// A new TreeTN with all bond indices replaced by `sim` indices (same dimension,
    /// new unique ID).
    pub fn sim_internal_inds(&self) -> Self {
        // Clone the structure
        let mut result = self.clone();

        // For each edge, create a sim index and update both the edge and tensors
        let edges: Vec<EdgeIndex> = result.graph.graph().edge_indices().collect();

        for edge in edges {
            // Get the current bond index
            let old_bond_idx = match result.bond_index(edge) {
                Some(idx) => idx.clone(),
                None => continue,
            };

            // Create a new sim index (same dimension, new ID)
            let new_bond_idx = old_bond_idx.sim();

            // Get the endpoint nodes
            let (node_a, node_b) = match result.graph.graph().edge_endpoints(edge) {
                Some(endpoints) => endpoints,
                None => continue,
            };

            // Update the edge weight
            if let Some(edge_weight) = result.graph.graph_mut().edge_weight_mut(edge) {
                *edge_weight = new_bond_idx.clone();
            }

            // Update tensor at node_a
            if let Some(tensor_a) = result.graph.graph_mut().node_weight_mut(node_a) {
                if let Ok(new_tensor) = tensor_a.replaceind(&old_bond_idx, &new_bond_idx) {
                    *tensor_a = new_tensor;
                }
            }

            // Update tensor at node_b
            if let Some(tensor_b) = result.graph.graph_mut().node_weight_mut(node_b) {
                if let Ok(new_tensor) = tensor_b.replaceind(&old_bond_idx, &new_bond_idx) {
                    *tensor_b = new_tensor;
                }
            }

            // Keep the reverse lookups in step with the new bond index. A stale
            // `link_index_network` entry makes the next operation that updates this
            // bond (for example a zip-up) fail with "Index ... not found in
            // link_index_network". `replace_index` only fails when the old index was
            // not registered for this edge, in which case registering the new one is
            // still the right repair.
            if result
                .link_index_network
                .replace_index(&old_bond_idx, &new_bond_idx, edge)
                .is_err()
            {
                result.link_index_network.insert(edge, &new_bond_idx);
            }

            // `ortho_towards` is keyed by bond index, so it needs the same rename.
            if let Some(dir) = result.ortho_towards.remove(&old_bond_idx) {
                result.ortho_towards.insert(new_bond_idx, dir);
            }
        }

        result
    }

    /// Contract the TreeTN to a single tensor.
    ///
    /// This method contracts all tensors in the network into a single tensor
    /// containing all physical indices. The contraction is performed using
    /// an edge-based order (post-order DFS edges towards root), processing
    /// each edge in sequence and using Connection information to identify
    /// which indices to contract.
    ///
    /// The result has only site (physical) indices; all bond indices are summed out.
    /// See also [`to_dense`](Self::to_dense), which is an alias for this method.
    ///
    /// # Output index order
    /// Nodes are ordered by **sorted node name**, and each node's site legs
    /// follow that node tensor's own leg order
    /// ([`node_site_indices`](Self::node_site_indices)). This differs from
    /// [`TensorIndex::external_indices`](tensor4all_core::TensorIndex::external_indices),
    /// which lists nodes in [`node_names`](Self::node_names) (insertion) order:
    /// for a chain supplied as `C, A, B` where `A` stores `[a2, bond, a1, bond]`,
    /// `external_indices()` is `[c, a2, a1, b]` but the dense result is ordered
    /// `[a2, a1, b, c]`.
    ///
    /// # Returns
    /// A single tensor representing the full contraction of the network.
    ///
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError`] when the network is empty, when it does not form a
    /// tree, when a node tensor is missing, when an edge contraction fails, or
    /// when the final index permutation fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetn::TreeTN;
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorIndex, TensorLike};
    ///
    /// let s0 = DynIndex::new_dyn(2);
    /// let bond = DynIndex::new_dyn(2);
    /// let s1 = DynIndex::new_dyn(2);
    ///
    /// let t0 = IdxTensor::from_dense(
    ///     vec![s0.clone(), bond.clone()],
    ///     vec![1.0_f64, 0.0, 0.0, 1.0],
    /// ).unwrap();
    /// let t1 = IdxTensor::from_dense(
    ///     vec![bond, s1.clone()],
    ///     vec![1.0_f64, 0.0, 0.0, 1.0],
    /// ).unwrap();
    ///
    /// let tn = TreeTN::<_, usize>::from_tensors(vec![t0, t1], vec![0, 1]).unwrap();
    /// let dense = tn.contract_to_tensor().unwrap();
    ///
    /// // Result has only site indices
    /// assert_eq!(dense.num_external_indices(), 2);
    ///
    /// // Output order: nodes by sorted name, legs in each tensor's order.
    /// let (a1, a2, b, c) = (
    ///     DynIndex::new_dyn(2),
    ///     DynIndex::new_dyn(2),
    ///     DynIndex::new_dyn(2),
    ///     DynIndex::new_dyn(2),
    /// );
    /// let (bond_ca, bond_ab) = (DynIndex::new_dyn(1), DynIndex::new_dyn(1));
    /// let tc = IdxTensor::from_dense(vec![c.clone(), bond_ca.clone()], vec![1.0_f64; 2]).unwrap();
    /// let ta = IdxTensor::from_dense(
    ///     vec![a2.clone(), bond_ca, a1.clone(), bond_ab.clone()],
    ///     vec![1.0_f64; 4],
    /// )
    /// .unwrap();
    /// let tb = IdxTensor::from_dense(vec![bond_ab, b.clone()], vec![1.0_f64; 2]).unwrap();
    /// let chain = TreeTN::<_, &str>::from_tensors(vec![tc, ta, tb], vec!["C", "A", "B"]).unwrap();
    /// assert_eq!(
    ///     chain.external_indices(),
    ///     vec![c.clone(), a2.clone(), a1.clone(), b.clone()]
    /// );
    /// assert_eq!(
    ///     chain.contract_to_tensor().unwrap().external_indices(),
    ///     vec![a2, a1, b, c]
    /// );
    /// ```
    pub fn contract_to_tensor(&self) -> std::result::Result<T, TreeTNOperationError>
    where
        V: Ord,
    {
        self.contract_to_tensor_with_leaves(&GlobalLeaves)
    }

    /// The same contraction with an explicit leaf strategy (issue #859 F7).
    pub(crate) fn contract_to_tensor_with_leaves(
        &self,
        leaves: &dyn LeafOps<T>,
    ) -> std::result::Result<T, TreeTNOperationError>
    where
        V: Ord,
    {
        if self.node_count() == 0 {
            return Err(anyhow::anyhow!("Cannot contract empty TreeTN").into());
        }

        if self.node_count() == 1 {
            // Single node - just return a clone of its tensor
            let node = self
                .graph
                .graph()
                .node_indices()
                .next()
                .ok_or_else(|| anyhow::anyhow!("No nodes found"))?;
            return self
                .tensor(node)
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("Tensor not found"))
                .map_err(TreeTNOperationError::from);
        }

        // Validate tree structure
        self.validate_tree()
            .context("contract_to_tensor: graph must be a tree")?;

        // Choose a deterministic root (minimum node name)
        let root_name = self
            .graph
            .graph()
            .node_indices()
            .filter_map(|idx| self.graph.node_name(idx).cloned())
            .min()
            .ok_or_else(|| anyhow::anyhow!("No nodes found"))?;
        let root = self
            .graph
            .node_index(&root_name)
            .ok_or_else(|| anyhow::anyhow!("Root node not found"))?;

        // Get edges to process (post-order DFS edges towards root)
        let edges = self.site_index_network.edges_to_canonicalize(None, root);

        // Initialize with original tensors
        let mut tensors: FxHashMap<NodeIndex, T> = self
            .graph
            .graph()
            .node_indices()
            .filter_map(|n| self.tensor(n).cloned().map(|t| (n, t)))
            .collect();

        // Process each edge: contract tensor at `from` into tensor at `to`
        for (from, to) in edges {
            let from_tensor = tensors
                .remove(&from)
                .ok_or_else(|| anyhow::anyhow!("Tensor not found for node {:?}", from))?;
            let to_tensor = tensors
                .remove(&to)
                .ok_or_else(|| anyhow::anyhow!("Tensor not found for node {:?}", to))?;

            // Contract and store result at `to`
            // (bond indices are auto-detected via is_contractable)
            let contracted = leaves
                .contract_list(&[to_tensor.clone(), from_tensor.clone()])
                .context("Failed to contract along edge")?;
            tensors.insert(to, contracted);
        }

        // The root's tensor is the final result
        let result = tensors
            .remove(&root)
            .ok_or_else(|| anyhow::anyhow!("Contraction produced no result"))?;

        // Permute result indices to match canonical site index order:
        // node names sorted, then each node's site legs in the node tensor's own
        // leg order (`node_site_indices`). The site space itself is an unordered
        // set and must not be iterated here.
        let mut expected_indices: Vec<T::Index> = Vec::new();
        let mut node_names: Vec<V> = self.node_names();
        node_names.sort();
        for node_name in &node_names {
            if let Some(site_indices) = self.node_site_indices(node_name) {
                expected_indices.extend(site_indices);
            }
        }

        // Get current index order from result tensor
        let current_indices = result.external_indices();

        // Check if permutation is needed
        if current_indices.len() != expected_indices.len() {
            // This shouldn't happen, but return as-is if sizes don't match
            return Ok(result);
        }

        // Check if already in correct order
        let already_ordered = current_indices
            .iter()
            .zip(expected_indices.iter())
            .all(|(c, e)| c == e);

        if already_ordered {
            return Ok(result);
        }

        // Build permutation: for each expected index, find its position in current indices
        // Then use replaceind to reorder (permuting indices)
        result
            .permuteinds(&expected_indices)
            .map_err(|e| TreeTNOperationError::from(anyhow::Error::new(e)))
    }

    /// Contract two TreeTNs with the same topology using the zip-up algorithm.
    ///
    /// The zip-up algorithm traverses from leaves towards the center, contracting
    /// corresponding nodes from both networks and optionally truncating at each step.
    ///
    /// # Algorithm
    /// 1. Replace internal (bond) indices of both networks with fresh IDs to avoid collision
    /// 2. Traverse from leaves towards center
    /// 3. At each edge (child → parent):
    ///    - Contract the child tensors from both networks (along their shared site indices)
    ///    - Factorize, keeping site indices + parent bond on left (canonical form)
    ///    - Store left factor as child tensor in result
    ///    - Contract right factor into parent tensor
    /// 4. Contract the final center tensors
    ///
    /// # Truncation
    /// Each factorization in step 3 truncates a local block that still carries
    /// the open bonds of both input networks towards the center, so its rank
    /// can exceed the rank of the exact result across the same edge. A
    /// `max_bond_dim` equal to the exact result's bond dimension can therefore
    /// discard non-negligible weight; zip-up is exact only when the cap also
    /// covers these intermediate ranks (at most the product of the two input
    /// networks' bond dimensions on that edge). For a cap
    /// at or near the final rank, use fit or SRC contraction instead.
    ///
    /// An exact zip-up is requested with `Some(SvdTruncationPolicy::new(0.0))`
    /// and no `max_bond_dim`; `None` resolves to the default cutoff and is not
    /// exact. Such a request factorizes every block by untruncated QR rather
    /// than SVD: each bond keeps the full `min(rows, cols)` width of its block,
    /// and no singular values are computed. Compress the result afterwards to
    /// reduce its rank.
    ///
    /// # Arguments
    /// * `other` - The other TreeTN to contract with (must have same topology)
    /// * `center` - The center node name towards which to contract
    /// * `svd_policy` - Optional SVD truncation policy; a zero threshold with no
    ///   cap requests the exact QR zip-up (see "Truncation")
    /// * `max_bond_dim` - Optional maximum bond dimension, applied to every
    ///   intermediate factorization (see "Truncation")
    ///
    /// # Returns
    /// The contracted TreeTN result, or an error if topologies don't match or contraction fails.
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError`] when `max_bond_dim` is zero, when the two networks have
    /// different topologies, when `center` is not a node, or when a contraction
    /// or factorization step fails.
    ///
    /// # Examples
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_treetn::TreeTN;
    /// let shared = DynIndex::new_dyn(2);
    /// let left = TreeTN::from_tensors(vec![
    ///     IdxTensor::from_dense(vec![shared.clone()], vec![1.0, 2.0]).unwrap()], vec![0]).unwrap();
    /// let right = TreeTN::from_tensors(vec![
    ///     IdxTensor::from_dense(vec![shared], vec![5.0, 6.0]).unwrap()], vec![0]).unwrap();
    /// let result = left.contract_zipup(&right, &0, None, None).unwrap();
    /// assert_eq!(result.contract_to_tensor().unwrap().to_vec::<f64>().unwrap(), vec![17.0]);
    /// assert!(left.contract_zipup(&right, &0, None, Some(0)).is_err());
    /// ```
    pub fn contract_zipup(
        &self,
        other: &Self,
        center: &V,
        svd_policy: Option<SvdTruncationPolicy>,
        max_bond_dim: Option<usize>,
    ) -> std::result::Result<Self, TreeTNOperationError>
    where
        V: Ord,
        <T::Index as IndexLike>::Id:
            Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    {
        self.contract_zipup_with(
            other,
            center,
            CanonicalForm::Unitary,
            svd_policy,
            max_bond_dim,
        )
    }

    /// Contract two TreeTNs with the same topology using zip-up and a specified canonical form.
    ///
    /// # Algorithm
    /// 1. Process leaves: contract `A[leaf] * B[leaf]`, factorize, store R at parent
    /// 2. Process internal nodes: contract incoming factors with `A[node]` and `B[node]`, factorize, store R\_new at parent
    /// 3. Process root: contract `[R_list..., A[root], B[root]]`, store as final result
    /// 4. Set canonical center
    ///
    /// # Arguments
    /// * `other` - The other TreeTN to contract with (must have same topology)
    /// * `center` - The center node name towards which to contract
    /// * `form` - Canonical form (Unitary/LU/CI)
    /// * `svd_policy` - Optional SVD truncation policy; only valid with `Unitary`.
    ///   Use `None` for LU/CI or to keep the default SVD truncation behavior.
    ///   With `Unitary`, a zero threshold and no `max_bond_dim` request an exact
    ///   zip-up, which factorizes every block by untruncated QR instead of SVD.
    /// * `max_bond_dim` - Optional positive maximum bond dimension; `None` means no cap
    ///
    /// # Returns
    /// The contracted TreeTN result, or an error if topologies don't match or contraction fails.
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError`] when `max_bond_dim` is zero, when an SVD policy is given
    /// with `LU`/`CI`, when the two networks have different topologies, when
    /// `center` is not a node, or when a contraction or factorization step fails.
    ///
    /// # Examples
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor, SvdTruncationPolicy};
    /// use tensor4all_treetn::{CanonicalForm, TreeTN};
    /// let site = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(vec![
    ///     IdxTensor::from_dense(vec![site], vec![1.0, 2.0]).unwrap()], vec![0]).unwrap();
    /// let error = tree.contract_zipup_with(
    ///     &tree, &0, CanonicalForm::LU, Some(SvdTruncationPolicy::new(1e-8)), None).unwrap_err();
    /// // The factorization validates its options in the tensor layer, so it keeps
    /// // the catch-all variant; the message carries the typed cause.
    /// assert!(matches!(error, tensor4all_treetn::TreeTNOperationError::Operation { .. }));
    /// assert!(error.to_string().contains("factorization options"), "{error}");
    /// ```
    pub fn contract_zipup_with(
        &self,
        other: &Self,
        center: &V,
        form: CanonicalForm,
        svd_policy: Option<SvdTruncationPolicy>,
        max_bond_dim: Option<usize>,
    ) -> std::result::Result<Self, TreeTNOperationError>
    where
        V: Ord,
        <T::Index as IndexLike>::Id:
            Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    {
        self.contract_zipup_impl(
            other,
            center,
            form,
            svd_policy,
            max_bond_dim,
            ContractionTopology::PruneScalarSubtrees,
            &IdentityNodes::new(),
            &GlobalLeaves,
        )
        .map_err(TreeTNOperationError::from)
    }

    /// The same zip-up as [`Self::contract_zipup`] for a second operand that is
    /// the identity on the nodes in `identity_nodes` (the gap nodes
    /// [`apply_linear_operator`](crate::operator::apply_linear_operator) extends
    /// a partial operator with).
    ///
    /// Each such node is emitted as its first operand's tensor with the
    /// identity's input site indices renamed to its output ones, without
    /// contraction or factorization, and it passes no remainder to its parent.
    /// An identity factor adds no rank, so factorizing such a node cannot create
    /// a wider bond than the first operand already has on that edge; it rebuilds
    /// that bond (or a truncation of it, when the block is rank-deficient or a
    /// cap is set) as an isometry times a remainder. Skipping it keeps the bond
    /// and the node's amplitudes bit for bit (issue #1186). Its own bond indices
    /// stay on the edges they came from, so the untouched region of the result
    /// carries the first operand's values and bonds unchanged, promoting a real
    /// tensor to complex when its identity operand is complex. A node that
    /// receives a remainder from an operator-carrying child is contracted and
    /// factorized as usual.
    ///
    /// Only the general tree schedule takes this path. The chain schedule hands
    /// one remainder per edge to its successor and cannot emit a node without
    /// one, so a chain-shaped first operand keeps its own schedule and
    /// factorizes every node.
    pub(crate) fn contract_zipup_skipping_identity_nodes(
        &self,
        other: &Self,
        center: &V,
        svd_policy: Option<SvdTruncationPolicy>,
        max_bond_dim: Option<usize>,
        identity_nodes: &IdentityNodes<T::Index, V>,
    ) -> std::result::Result<Self, TreeTNOperationError>
    where
        V: Ord,
        <T::Index as IndexLike>::Id:
            Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    {
        self.contract_zipup_impl(
            other,
            center,
            CanonicalForm::Unitary,
            svd_policy,
            max_bond_dim,
            ContractionTopology::PruneScalarSubtrees,
            identity_nodes,
            &GlobalLeaves,
        )
        .map_err(TreeTNOperationError::from)
    }

    pub(crate) fn contract_zipup_preserving_topology_with(
        &self,
        other: &Self,
        center: &V,
        form: CanonicalForm,
        svd_policy: Option<SvdTruncationPolicy>,
        max_bond_dim: Option<usize>,
    ) -> Result<Self>
    where
        V: Ord,
        <T::Index as IndexLike>::Id:
            Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    {
        self.contract_zipup_preserving_topology_with_leaves(
            other,
            center,
            form,
            svd_policy,
            max_bond_dim,
            &GlobalLeaves,
        )
    }

    /// The same schedule as [`Self::contract_zipup_preserving_topology_with`]
    /// with an explicit leaf strategy (issue #859 F7; used by the fit
    /// contraction's context route).
    pub(crate) fn contract_zipup_preserving_topology_with_leaves(
        &self,
        other: &Self,
        center: &V,
        form: CanonicalForm,
        svd_policy: Option<SvdTruncationPolicy>,
        max_bond_dim: Option<usize>,
        leaves: &dyn LeafOps<T>,
    ) -> Result<Self>
    where
        V: Ord,
        <T::Index as IndexLike>::Id:
            Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    {
        self.contract_zipup_impl(
            other,
            center,
            form,
            svd_policy,
            max_bond_dim,
            ContractionTopology::PreserveInputTopology,
            &IdentityNodes::new(),
            leaves,
        )
    }

    fn chain_order(&self, center: &V) -> Option<Vec<V>>
    where
        V: Ord,
    {
        let graph = self.graph.graph();
        let node_count = graph.node_count();
        if node_count == 0 || self.node_index(center).is_none() {
            return None;
        }
        if node_count == 1 {
            return Some(vec![center.clone()]);
        }
        if graph.edge_count() != node_count - 1 {
            return None;
        }

        let mut endpoints: Vec<(NodeIndex, V)> = graph
            .node_indices()
            .filter(|node| graph.neighbors_undirected(*node).count() == 1)
            .filter_map(|node| self.graph.node_name(node).cloned().map(|name| (node, name)))
            .collect();
        if endpoints.len() != 2 {
            return None;
        }
        endpoints.sort_by(|(_, a), (_, b)| a.cmp(b));

        let (start, end) = if center == &endpoints[0].1 {
            (endpoints[1].0, endpoints[0].0)
        } else {
            (endpoints[0].0, endpoints[1].0)
        };

        let mut path = Vec::with_capacity(node_count);
        let mut previous = None;
        let mut current = start;
        loop {
            path.push(self.graph.node_name(current)?.clone());
            if current == end {
                break;
            }
            let next = graph
                .neighbors_undirected(current)
                .find(|node| Some(*node) != previous)?;
            previous = Some(current);
            current = next;
            if path.len() > node_count {
                return None;
            }
        }
        (path.len() == node_count).then_some(path)
    }

    /// Choose a deterministic default contraction center, preferring an
    /// actual topological endpoint (leaf) of the network's graph when the
    /// topology is chain-shaped (a path graph).
    ///
    /// `chain_order`'s fast-path callers -- `contract_zipup_with`'s chain
    /// specialization, and SRC's `chain.last() == center` dispatch check in
    /// `src_tree.rs` -- only take their efficient path when the requested
    /// center is one of the two endpoints of a path-graph topology. Picking
    /// "the node name that sorts smallest" (the historical default in
    /// `apply_linear_operator`) lands on an endpoint only by coincidence:
    /// for topologies whose node-ID assignment doesn't follow the graph's
    /// path order -- e.g. quantics `NBlock`/`Comb` layouts, which assign IDs
    /// by a fixed per-axis interleaving unrelated to the constructed tree's
    /// actual edges -- the smallest ID is typically an interior node. That
    /// silently forces every SRC contraction onto the more expensive general
    /// tree path even though a cheap endpoint choice was available and would
    /// have produced an equally valid canonical center (zip-up's chain
    /// specialization does not suffer the same fast/slow split, so this
    /// choice is a pure win for SRC and neutral elsewhere).
    ///
    /// For a non-chain topology (a genuine branching tree), there is no
    /// endpoint pair for a chain-only fast path to key on, so this falls
    /// back to the same smallest-node-name choice used before. Returns
    /// `None` only when the network has no nodes.
    pub(crate) fn preferred_contraction_center(&self) -> Option<V>
    where
        V: Ord,
    {
        let mut node_names: Vec<V> = self.node_names();
        node_names.sort();
        if node_names.is_empty() {
            return None;
        }

        let graph = self.graph.graph();
        let node_count = graph.node_count();
        if node_count > 1 && graph.edge_count() == node_count - 1 {
            let mut endpoints: Vec<V> = graph
                .node_indices()
                .filter(|node| graph.neighbors_undirected(*node).count() == 1)
                .filter_map(|node| self.graph.node_name(node).cloned())
                .collect();
            if endpoints.len() == 2 {
                endpoints.sort();
                return Some(endpoints[0].clone());
            }
        }

        node_names.into_iter().next()
    }

    // Inspired by ITensorMPS.jl v0.3.45, commit 794c97d, src/mpo.jl;
    // independently implemented via Rust APIs.
    #[allow(clippy::too_many_arguments)]
    fn contract_zipup_chain(
        &self,
        other: &Self,
        center: &V,
        chain: &[V],
        svd_policy: Option<SvdTruncationPolicy>,
        max_bond_dim: Option<usize>,
        max_block_entries: Option<usize>,
        topology_mode: ContractionTopology,
        identity_nodes: &IdentityNodes<T::Index, V>,
        leaves: &dyn LeafOps<T>,
        center_ops: &dyn ZipupCenterOps<T, V>,
    ) -> Result<Self>
    where
        V: Ord,
        <T::Index as IndexLike>::Id:
            Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    {
        let node_count = chain.len();
        let block_limit = max_block_entries
            .filter(|_| zipup_is_exact(CanonicalForm::Unitary, svd_policy, max_bond_dim));
        if node_count == 0 {
            return Err(anyhow::anyhow!("contract_zipup: empty chain"));
        }
        let retained_nodes = exact_local::output_nodes(
            self,
            center,
            topology_mode,
            Some(chain),
            exact_local::output_site_nodes(self, other),
        )?;

        // Put both operands in exact QR form at the first sweep site before
        // changing their internal indices. This keeps the zip-up remainder
        // well-conditioned without altering either caller-owned operand.
        let mut tn_a = self.clone();
        let mut tn_b = other.clone();
        center_ops.canonicalize_unitary(
            &mut tn_a,
            chain[0].clone(),
            "contract_zipup: first operand QR",
        )?;
        center_ops.canonicalize_unitary_with_identity_nodes(
            &mut tn_b,
            chain[0].clone(),
            identity_nodes,
            "contract_zipup: second operand QR",
        )?;
        let tn_a = tn_a.sim_internal_inds();
        let tn_b = tn_b.sim_internal_inds();

        if node_count == 1 {
            let node_a = tn_a
                .node_index(&chain[0])
                .ok_or_else(|| anyhow::anyhow!("contract_zipup: single node missing"))?;
            let node_b = tn_b
                .node_index(&chain[0])
                .ok_or_else(|| anyhow::anyhow!("contract_zipup: single node missing"))?;
            let tensor_a = tn_a
                .tensor(node_a)
                .ok_or_else(|| anyhow::anyhow!("contract_zipup: single tensor missing"))?;
            let tensor_b = tn_b
                .tensor(node_b)
                .ok_or_else(|| anyhow::anyhow!("contract_zipup: single tensor missing"))?;
            if let Some(limit) = block_limit {
                check_zipup_block_entries(&chain[0], &[tensor_a, tensor_b], limit)?;
            }
            let contracted = leaves.contract_pair(tensor_a, tensor_b)?;
            let mut result = TreeTN::new();
            result.add_tensor(chain[0].clone(), contracted)?;
            result.set_canonical_region([center.clone()])?;
            return Ok(result);
        }

        let exact = zipup_is_exact(CanonicalForm::Unitary, svd_policy, max_bond_dim);
        let factorize_left = zipup_block_options(
            FactorizeAlg::SVD,
            CanonicalForm::Unitary,
            svd_policy,
            max_bond_dim,
        )?;
        let factorize_right = zipup_factorize_options(
            FactorizeAlg::SVD,
            Canonical::Right,
            svd_policy,
            max_bond_dim,
        )?;
        // The Gram shortcut of `factorize_auto` serves SVD only; the exact QR
        // blocks are factorized directly.
        let factorize_block =
            |tensor: &T, left: &[T::Index], options: &FactorizeOptions| match options.alg {
                FactorizeAlg::SVD => leaves.factorize_auto(tensor, left, options),
                _ => leaves.factorize(tensor, left, options),
            };
        let mut remainder: Option<T> = None;
        let mut result_tensors: FxHashMap<V, T> = FxHashMap::default();
        let mut result_bonds: Vec<Option<T::Index>> = vec![None; node_count - 1];

        // Contract and factorize all but the final two sites. The multi-tensor
        // planner owns the order of R + A + B.
        for site in 0..node_count.saturating_sub(2) {
            let node = &chain[site];
            let next = &chain[site + 1];
            let node_a = tn_a.node_index(node).ok_or_else(|| {
                anyhow::anyhow!("contract_zipup: node missing from first operand")
            })?;
            let node_b = tn_b.node_index(node).ok_or_else(|| {
                anyhow::anyhow!("contract_zipup: node missing from second operand")
            })?;
            let tensor_a = tn_a
                .tensor(node_a)
                .ok_or_else(|| anyhow::anyhow!("contract_zipup: first site tensor missing"))?;
            let tensor_b = tn_b
                .tensor(node_b)
                .ok_or_else(|| anyhow::anyhow!("contract_zipup: second site tensor missing"))?;
            let right_a = tn_a
                .edge_between(node, next)
                .and_then(|edge| tn_a.bond_index(edge))
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("contract_zipup: first site bond missing"))?;
            let right_b = tn_b
                .edge_between(node, next)
                .and_then(|edge| tn_b.bond_index(edge))
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("contract_zipup: second site bond missing"))?;

            let contracted = if let Some(ref remainder) = remainder {
                if let Some(limit) = block_limit {
                    check_zipup_block_entries(node, &[remainder, tensor_a, tensor_b], limit)?;
                }
                leaves
                    .contract_list(&[remainder.clone(), tensor_a.clone(), tensor_b.clone()])
                    .context("contract_zipup: site contraction failed")?
            } else {
                if let Some(limit) = block_limit {
                    check_zipup_block_entries(node, &[tensor_a, tensor_b], limit)?;
                }
                leaves
                    .contract_pair(tensor_a, tensor_b)
                    .context("contract_zipup: first site contraction failed")?
            };
            let left_inds =
                indices_except_exact(&contracted.external_indices(), &[right_a, right_b]);

            if !retained_nodes.contains(node) {
                remainder = Some(contracted);
                continue;
            }

            // Under PreserveInputTopology a site-free node keeps its place on a
            // dimension-one bond via the shared empty-side factorization.
            let factorized =
                super::factorize_allowing_empty_side(&contracted, &left_inds, |tensor, left| {
                    factorize_block(tensor, left, &factorize_left)
                })
                .context("contract_zipup: site factorization failed")?;
            result_bonds[site] = Some(factorized.bond_index.clone());
            result_tensors.insert(node.clone(), factorized.left);
            remainder = Some(factorized.right);
        }

        // Contract the final two sites as one block, then factorize once. This
        // is the ITensorMPS schedule and leaves the numerical center at the
        // penultimate site before the final center reconciliation below.
        let penultimate = &chain[node_count - 2];
        let last = &chain[node_count - 1];
        let penultimate_a = tn_a
            .node_index(penultimate)
            .ok_or_else(|| anyhow::anyhow!("contract_zipup: penultimate node missing"))?;
        let penultimate_b = tn_b
            .node_index(penultimate)
            .ok_or_else(|| anyhow::anyhow!("contract_zipup: penultimate node missing"))?;
        let last_a = tn_a
            .node_index(last)
            .ok_or_else(|| anyhow::anyhow!("contract_zipup: last node missing"))?;
        let last_b = tn_b
            .node_index(last)
            .ok_or_else(|| anyhow::anyhow!("contract_zipup: last node missing"))?;
        let penultimate_tensor_a = tn_a
            .tensor(penultimate_a)
            .ok_or_else(|| anyhow::anyhow!("contract_zipup: penultimate tensor missing"))?;
        let penultimate_tensor_b = tn_b
            .tensor(penultimate_b)
            .ok_or_else(|| anyhow::anyhow!("contract_zipup: penultimate tensor missing"))?;
        let last_tensor_a = tn_a
            .tensor(last_a)
            .ok_or_else(|| anyhow::anyhow!("contract_zipup: last tensor missing"))?;
        let last_tensor_b = tn_b
            .tensor(last_b)
            .ok_or_else(|| anyhow::anyhow!("contract_zipup: last tensor missing"))?;
        let final_block = if let Some(ref remainder) = remainder {
            if let Some(limit) = block_limit {
                check_zipup_block_entries(
                    penultimate,
                    &[
                        remainder,
                        penultimate_tensor_a,
                        penultimate_tensor_b,
                        last_tensor_a,
                        last_tensor_b,
                    ],
                    limit,
                )?;
            }
            leaves
                .contract_list(&[
                    remainder.clone(),
                    penultimate_tensor_a.clone(),
                    penultimate_tensor_b.clone(),
                    last_tensor_a.clone(),
                    last_tensor_b.clone(),
                ])
                .context("contract_zipup: final block contraction failed")?
        } else if identity_nodes.contains_key(penultimate) || identity_nodes.contains_key(last) {
            if let Some(limit) = block_limit {
                check_zipup_block_entries(
                    penultimate,
                    &[
                        penultimate_tensor_a,
                        penultimate_tensor_b,
                        last_tensor_a,
                        last_tensor_b,
                    ],
                    limit,
                )?;
            }
            // A compact identity shares no leg with the other operand tensor
            // of its tree, so it cannot be paired with it first; the
            // multi-tensor planner contracts it against its own site block.
            leaves
                .contract_list(&[
                    penultimate_tensor_a.clone(),
                    penultimate_tensor_b.clone(),
                    last_tensor_a.clone(),
                    last_tensor_b.clone(),
                ])
                .context("contract_zipup: final block contraction failed")?
        } else {
            // Keep the tree-wise pairing of the plain schedule: pair each
            // tree's last two tensors, then pair the two blocks.
            if let Some(limit) = block_limit {
                check_zipup_block_entries(
                    penultimate,
                    &[penultimate_tensor_a, last_tensor_a],
                    limit,
                )?;
                check_zipup_block_entries(
                    penultimate,
                    &[penultimate_tensor_b, last_tensor_b],
                    limit,
                )?;
            }
            let block_a = leaves
                .contract_pair(penultimate_tensor_a, last_tensor_a)
                .context("contract_zipup: first final operand failed")?;
            let block_b = leaves
                .contract_pair(penultimate_tensor_b, last_tensor_b)
                .context("contract_zipup: second final operand failed")?;
            if let Some(limit) = block_limit {
                check_zipup_block_entries(penultimate, &[&block_a, &block_b], limit)?;
            }
            leaves
                .contract_pair(&block_a, &block_b)
                .context("contract_zipup: final operand contraction failed")?
        };
        let final_indices = final_block.external_indices();
        let last_sites: FxHashSet<T::Index> = tn_a
            .site_space(last)
            .into_iter()
            .flatten()
            .chain(tn_b.site_space(last).into_iter().flatten())
            .cloned()
            .collect();
        let left_inds: Vec<T::Index> = final_indices
            .iter()
            .filter(|index| !last_sites.contains(*index))
            .cloned()
            .collect();
        if !retained_nodes.contains(penultimate) || !retained_nodes.contains(last) {
            result_tensors.insert(
                if !retained_nodes.contains(penultimate) {
                    last.clone()
                } else {
                    penultimate.clone()
                },
                final_block,
            );
        } else if exact {
            // QR has no right-canonical form, so the final block is factorized
            // with the last site's indices on the orthogonal side: `Q` goes to
            // the last node and `R` to the penultimate one. The numerical
            // center stays at the penultimate site, as in the SVD schedule.
            let last_inds: Vec<T::Index> = final_indices
                .iter()
                .filter(|index| last_sites.contains(*index))
                .cloned()
                .collect();
            let factorized =
                super::factorize_allowing_empty_side(&final_block, &last_inds, |tensor, left| {
                    factorize_block(tensor, left, &factorize_left)
                })
                .context("contract_zipup: final block factorization failed")?;
            result_bonds[node_count - 2] = Some(factorized.bond_index);
            result_tensors.insert(penultimate.clone(), factorized.right);
            result_tensors.insert(last.clone(), factorized.left);
        } else {
            let factorized =
                super::factorize_allowing_empty_side(&final_block, &left_inds, |tensor, left| {
                    leaves.factorize_auto(tensor, left, &factorize_right)
                })
                .context("contract_zipup: final block factorization failed")?;
            result_bonds[node_count - 2] = Some(factorized.bond_index);
            result_tensors.insert(penultimate.clone(), factorized.left);
            result_tensors.insert(last.clone(), factorized.right);
        }

        let mut result = TreeTN::new();
        for node in chain {
            if let Some(tensor) = result_tensors.remove(node) {
                result.add_tensor(node.clone(), tensor)?;
            }
        }
        for (site, bond) in result_bonds.into_iter().enumerate() {
            let Some(bond) = bond else { continue };
            let Some(left) = result.node_index(&chain[site]) else {
                continue;
            };
            let Some(right) = result.node_index(&chain[site + 1]) else {
                continue;
            };
            if result
                .tensor(left)
                .is_some_and(|tensor| tensor.external_indices().contains(&bond))
                && result
                    .tensor(right)
                    .is_some_and(|tensor| tensor.external_indices().contains(&bond))
            {
                result.connect_internal(left, &bond, right, &bond)?;
            }
        }

        let seed = if result.node_index(penultimate).is_some() {
            penultimate.clone()
        } else if result.node_index(center).is_some() {
            center.clone()
        } else {
            result
                .node_names()
                .into_iter()
                .min()
                .ok_or_else(|| anyhow::anyhow!("contract_zipup: result has no nodes"))?
        };
        result.set_canonical_region([seed.clone()])?;

        let seed_pos = chain.iter().position(|node| node == &seed);
        let directions: Vec<_> = result
            .graph
            .graph()
            .edge_indices()
            .filter_map(|edge| {
                let (a, b) = result.graph.graph().edge_endpoints(edge)?;
                let a_name = result.graph.node_name(a)?.clone();
                let b_name = result.graph.node_name(b)?.clone();
                let a_pos = chain.iter().position(|node| node == &a_name)?;
                let b_pos = chain.iter().position(|node| node == &b_name)?;
                let target = match seed_pos {
                    Some(seed_pos)
                        if (a_pos as isize - seed_pos as isize).abs()
                            < (b_pos as isize - seed_pos as isize).abs() =>
                    {
                        a_name
                    }
                    _ => b_name,
                };
                Some((edge, target))
            })
            .collect();
        for (edge, target) in directions {
            result.set_edge_ortho_towards(edge, Some(target))?;
        }

        if result.node_index(center).is_some() {
            match topology_mode {
                ContractionTopology::PruneScalarSubtrees => center_ops.truncate_unitary(
                    &mut result,
                    center.clone(),
                    svd_policy,
                    max_bond_dim,
                    "contract_zipup: final truncate",
                )?,
                ContractionTopology::PreserveInputTopology => center_ops.canonicalize_unitary(
                    &mut result,
                    center.clone(),
                    "contract_zipup: move center",
                )?,
            }
        }
        Ok(result)
    }

    // INVARIANT: this owner-level entry passes the existing schedule and execution strategy intact.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn contract_zipup_impl_with_center_ops(
        &self,
        other: &Self,
        center: &V,
        form: CanonicalForm,
        svd_policy: Option<SvdTruncationPolicy>,
        max_bond_dim: Option<usize>,
        topology_mode: ContractionTopology,
        identity_nodes: &IdentityNodes<T::Index, V>,
        leaves: &dyn LeafOps<T>,
        center_ops: &dyn ZipupCenterOps<T, V>,
    ) -> Result<Self>
    where
        V: Ord,
        <T::Index as IndexLike>::Id:
            Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    {
        self.contract_zipup_controlled_with(
            other,
            center,
            form,
            svd_policy,
            max_bond_dim,
            None,
            topology_mode,
            identity_nodes,
            leaves,
            center_ops,
            zipup_control::Complete,
        )
    }

    // INVARIANT: this owner-level entry passes the existing schedule and execution strategy intact.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn contract_zipup_impl(
        &self,
        other: &Self,
        center: &V,
        form: CanonicalForm,
        svd_policy: Option<SvdTruncationPolicy>,
        max_bond_dim: Option<usize>,
        topology_mode: ContractionTopology,
        identity_nodes: &IdentityNodes<T::Index, V>,
        leaves: &dyn LeafOps<T>,
    ) -> Result<Self>
    where
        V: Ord,
        <T::Index as IndexLike>::Id:
            Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    {
        self.contract_zipup_controlled_with(
            other,
            center,
            form,
            svd_policy,
            max_bond_dim,
            None,
            topology_mode,
            identity_nodes,
            leaves,
            &GlobalZipupCenterOps,
            zipup_control::Complete,
        )
    }

    // INVARIANT: the completion policy is static; the schedule and numerical leaves are shared.
    #[allow(clippy::too_many_arguments)]
    fn contract_zipup_controlled<C: zipup_control::ZipupControl<T, V>>(
        &self,
        other: &Self,
        center: &V,
        form: CanonicalForm,
        svd_policy: Option<SvdTruncationPolicy>,
        max_bond_dim: Option<usize>,
        max_block_entries: Option<usize>,
        topology_mode: ContractionTopology,
        identity_nodes: &IdentityNodes<T::Index, V>,
        leaves: &dyn LeafOps<T>,
        control: C,
    ) -> Result<C::Output>
    where
        V: Ord,
        <T::Index as IndexLike>::Id:
            Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    {
        self.contract_zipup_controlled_with(
            other,
            center,
            form,
            svd_policy,
            max_bond_dim,
            max_block_entries,
            topology_mode,
            identity_nodes,
            leaves,
            &GlobalZipupCenterOps,
            control,
        )
    }

    // INVARIANT: the completion policy is static; the schedule and numerical leaves are shared.
    #[allow(clippy::too_many_arguments)]
    fn contract_zipup_controlled_with<C: zipup_control::ZipupControl<T, V>>(
        &self,
        other: &Self,
        center: &V,
        form: CanonicalForm,
        svd_policy: Option<SvdTruncationPolicy>,
        max_bond_dim: Option<usize>,
        max_block_entries: Option<usize>,
        topology_mode: ContractionTopology,
        identity_nodes: &IdentityNodes<T::Index, V>,
        leaves: &dyn LeafOps<T>,
        center_ops: &dyn ZipupCenterOps<T, V>,
        control: C,
    ) -> Result<C::Output>
    where
        V: Ord,
        <T::Index as IndexLike>::Id:
            Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    {
        let alg = match form {
            CanonicalForm::Unitary => FactorizeAlg::SVD,
            CanonicalForm::LU => FactorizeAlg::LU,
            CanonicalForm::CI => FactorizeAlg::CI,
        };
        let factorize_options = zipup_block_options(alg, form, svd_policy, max_bond_dim)?;
        let block_limit =
            max_block_entries.filter(|_| zipup_is_exact(form, svd_policy, max_bond_dim));

        // 1. Verify topologies are compatible
        if !self.same_topology(other) {
            return Err(anyhow::anyhow!(
                "contract_zipup_with: networks have incompatible topologies"
            ));
        }

        if form == CanonicalForm::Unitary
            && (identity_nodes.is_empty() || !zipup_is_exact(form, svd_policy, max_bond_dim))
        {
            if let Some(chain) = exact_local::zipup_chain_order(self, other, center) {
                // Non-exact (truncated) chain applies and full-support exact
                // chain applies keep the chain schedule, which conditions both
                // operands up front. Exact partial applies with spectator
                // identity nodes fall through to the general tree zip-up so
                // untouched spectator subtrees are emitted by relabeling
                // without contracting or factorizing their identity tensors.
                let network = self.contract_zipup_chain(
                    other,
                    center,
                    &chain,
                    svd_policy,
                    max_bond_dim,
                    block_limit,
                    topology_mode,
                    identity_nodes,
                    leaves,
                    center_ops,
                )?;
                return control.finish(network);
            }
        }
        let retained_nodes = exact_local::output_nodes(
            self,
            center,
            topology_mode,
            None,
            exact_local::output_site_nodes(self, other),
        )?;

        // 2. Replace internal indices with fresh IDs to avoid collision
        let tn_a = self.sim_internal_inds();
        let tn_b = other.sim_internal_inds();

        // 3. Get traversal edges from leaves to center (post-order DFS)
        let edges = tn_a.edges_to_canonicalize_by_names(center).ok_or_else(|| {
            anyhow::anyhow!("contract_zipup_with: center node {:?} not found", center)
        })?;

        // 4. Handle single node case
        if edges.is_empty() && self.node_count() == 1 {
            let node_idx = tn_a
                .graph
                .graph()
                .node_indices()
                .next()
                .ok_or_else(|| anyhow::anyhow!("contract_zipup_with: no nodes found"))?;
            let t_a = tn_a
                .tensor(node_idx)
                .ok_or_else(|| anyhow::anyhow!("contract_zipup_with: tensor not found in tn_a"))?;
            let t_b = tn_b
                .tensor(tn_b.graph.graph().node_indices().next().ok_or_else(|| {
                    anyhow::anyhow!("contract_zipup_with: tensor not found in tn_b")
                })?)
                .ok_or_else(|| anyhow::anyhow!("contract_zipup_with: tensor not found in tn_b"))?;

            if let Some(limit) = block_limit {
                check_zipup_block_entries(center, &[t_a, t_b], limit)?;
            }
            let contracted = leaves.contract_pair(t_a, t_b)?;
            let node_name = tn_a
                .graph
                .node_name(node_idx)
                .ok_or_else(|| anyhow::anyhow!("contract_zipup_with: node name not found"))?;

            let mut result = TreeTN::new();
            result.add_tensor(node_name.clone(), contracted)?;
            result.set_canonical_region(std::iter::once(center.clone()))?;
            return control.finish(result);
        }

        // 5. Initialize intermediate tensors storage: HashMap<node_name, Vec<intermediate_tensor>>
        let mut intermediate_tensors: FxHashMap<V, Vec<T>> = FxHashMap::default();

        // Identity bonds of skipped nodes, per parent: nothing will contract the
        // parent's copy of such a bond, so it is summed out when the parent is
        // processed instead of surviving as a stray leg of the result.
        let mut orphan_identity_legs: FxHashMap<V, Vec<T::Index>> = FxHashMap::default();

        // 6. Initialize result tensors: HashMap<node_name, tensor>
        let mut result_tensors: FxHashMap<V, T> = FxHashMap::default();

        // 7. Determine which nodes are leaves (for processing logic)
        let root_name = center.clone();

        // Helper: Get bond index between two nodes
        let get_bond_index = |tn: &TreeTN<T, V>, node_a: &V, node_b: &V| -> Result<T::Index> {
            let edge = tn.edge_between(node_a, node_b).ok_or_else(|| {
                anyhow::anyhow!("Edge not found between {:?} and {:?}", node_a, node_b)
            })?;
            tn.bond_index(edge)
                .ok_or_else(|| anyhow::anyhow!("Bond index not found for edge"))
                .cloned()
        };

        // A skipped tensor has not been factorized here. Certify the result
        // only if every such tensor already has the requested canonical form
        // towards its parent. Otherwise leave all canonical metadata unset.
        let mut canonical_certified = true;

        // Untouched identity subtrees hanging directly on `center` (issue #1682).
        // `edges` is the directed `(child, parent)` tree orientation toward
        // `root_name` (from `edges_to_canonicalize_by_names`); the helper builds
        // its own adjacency map, so it does not rely on post-order and derives
        // fresh marks on every call when `ApplyOptions::center` changes.
        let center_identity_subtree_nodes = if form == CanonicalForm::Unitary {
            identity_passthrough::center_hanging_identity_subtree_nodes(
                &edges,
                &root_name,
                identity_nodes,
            )
        } else {
            std::collections::HashSet::new()
        };

        // 8. Process edges from leaves towards root
        for (source_name, destination_name) in &edges {
            // Get tensors from both networks
            let node_a_idx = tn_a
                .node_index(source_name)
                .ok_or_else(|| anyhow::anyhow!("Node {:?} not found in tn_a", source_name))?;
            let node_b_idx = tn_b
                .node_index(source_name)
                .ok_or_else(|| anyhow::anyhow!("Node {:?} not found in tn_b", source_name))?;

            let tensor_a = tn_a
                .tensor(node_a_idx)
                .ok_or_else(|| {
                    anyhow::anyhow!("Tensor not found for node {:?} in tn_a", source_name)
                })?
                .clone();
            let tensor_b = tn_b
                .tensor(node_b_idx)
                .ok_or_else(|| {
                    anyhow::anyhow!("Tensor not found for node {:?} in tn_b", source_name)
                })?
                .clone();

            // Check if this is a leaf node (no intermediate tensors accumulated yet)
            let is_leaf = !intermediate_tensors.contains_key(source_name)
                || intermediate_tensors
                    .get(source_name)
                    .map(|v| v.is_empty())
                    .unwrap_or(true);

            // Factorize child tensor and pass the right factor to destination (even if destination is root)
            let bond_to_dest_a = get_bond_index(&tn_a, source_name, destination_name)
                .context("Failed to get bond index to destination in tn_a")?;
            let bond_to_dest_b = get_bond_index(&tn_b, source_name, destination_name)
                .context("Failed to get bond index to destination in tn_b")?;

            // A node whose second operand is the identity on its site space
            // (an `apply` gap node, `identity_nodes`) carries no bond and no
            // remainder of its own: it only relabels its site legs from the
            // identity's input to its output indices. Contracting it would copy
            // the tensor, and factorizing the block would emit an isometry plus a
            // remainder over a bond that is the state's own, because an identity
            // factor adds no rank.
            //
            // That is safe in two cases:
            // 1. The factorization it replaces was exact (`zipup_is_exact`,
            //    issue #1197), so no parent cutoff can drop a direction.
            // 2. `form == CanonicalForm::Unitary` and the node lies in an
            //    untouched identity subtree hanging directly on `center`
            //    (`center_identity_subtree_nodes`, issue #1682): every node in
            //    the marked subtree is emitted unchanged without factorization,
            //    so the untouched region keeps its input bond dimensions —
            //    including bonds a truncating zip-up would otherwise have cut
            //    or capped (for example, under a gap `center` or inside a
            //    marked subtree with more than one bond leaving it) — while
            //    factorizations on the operator's region remain unaffected.
            //
            // Otherwise — an untouched subtree under a node that is cut —
            // skipping a node whose remainder is not unitary hands the parent's
            // cutoff a differently scaled matrix and can drop a direction the
            // untouched subtree makes dominant: a leaf with `diag(1e-8, 1e8)`
            // under a hub with `diag(1, 1e-8)` then loses an amplitude of 1 at
            // `rtol = 1e-6`. Such nodes keep the ordinary contraction and
            // factorization, as does any node that receives a remainder from an
            // operator-bearing child.
            //
            // The parent's copy of the emitted node's identity bond is left
            // without a partner, so it is recorded and summed out when the parent
            // is processed.
            if is_leaf
                && (zipup_is_exact(form, svd_policy, max_bond_dim)
                    || (form == CanonicalForm::Unitary
                        && center_identity_subtree_nodes.contains(source_name)))
            {
                if let Some(pairs) = identity_nodes
                    .get(source_name)
                    .filter(|pairs| !pairs.is_empty())
                {
                    let mut emitted = tensor_a.clone();
                    // Skipping the identity contraction must preserve its scalar
                    // promotion too: a complex identity times a real state is
                    // complex, including on untouched spectator branches.
                    if tensor_b.is_complex() && !emitted.is_complex() {
                        emitted = leaves.scale(&emitted, AnyScalar::new_complex(1.0, 0.0))?;
                    }
                    for (input, output) in pairs {
                        emitted = emitted.replaceind(input, output).with_context(|| {
                            format!(
                                "Failed to relabel the identity site indices of {source_name:?}"
                            )
                        })?;
                    }
                    // Consult the original operand: its bond indices own the
                    // input certificates, before sim_internal_inds relabels them.
                    let certified = self.canonical_form() == Some(form)
                        && self
                            .edge_between(source_name, destination_name)
                            .and_then(|edge| self.ortho_towards_node(edge))
                            == Some(destination_name);
                    canonical_certified &= certified;
                    result_tensors.insert(source_name.clone(), emitted);
                    orphan_identity_legs
                        .entry(destination_name.clone())
                        .or_default()
                        .push(bond_to_dest_b);
                    ZIPUP_IDENTITY_NODE_SKIPS.set(ZIPUP_IDENTITY_NODE_SKIPS.get() + 1);
                    continue;
                }
            }

            let orphan_legs = orphan_identity_legs.remove(source_name).unwrap_or_default();
            let structured_classes = identity_nodes
                .contains_key(source_name)
                .then(|| leaves.structured_delta_classes(&tensor_b))
                .flatten();
            let mut c_temp = if let Some(classes) = structured_classes {
                let r_list = intermediate_tensors.remove(source_name).unwrap_or_default();
                apply_structured_delta_block(
                    r_list,
                    tensor_a,
                    &tensor_b,
                    &classes,
                    &orphan_legs,
                    zipup_block_limit(source_name, block_limit),
                    leaves,
                )?
            } else if is_leaf {
                // Leaf node: contract A[source] * B[source]
                if let Some(limit) = block_limit {
                    check_zipup_block_entries(source_name, &[&tensor_a, &tensor_b], limit)?;
                }
                leaves
                    .contract_pair(&tensor_a, &tensor_b)
                    .context("Failed to contract leaf tensors")?
            } else {
                // Internal node: contract [R_accumulated..., A[source], B[source]]
                let mut tensor_list = Vec::new();
                if let Some(r_list) = intermediate_tensors.remove(source_name) {
                    tensor_list.extend(r_list);
                }
                tensor_list.push(tensor_a);
                tensor_list.push(tensor_b);
                if let Some(limit) = block_limit {
                    let tensors: Vec<&T> = tensor_list.iter().collect();
                    check_zipup_block_entries(source_name, &tensors, limit)?;
                }
                leaves
                    .contract_list(&tensor_list)
                    .context("Failed to contract internal node tensors")?
            };
            let remaining_orphans: Vec<_> = orphan_legs
                .into_iter()
                .filter(|leg| c_temp.external_indices().contains(leg))
                .collect();
            if !remaining_orphans.is_empty() {
                c_temp = sum_out_identity_legs(&c_temp, &remaining_orphans, leaves)?;
            }

            // left_inds = all indices except the two parent bonds (keep site + child bonds)
            let c_temp_indices = c_temp.external_indices();
            let excluded_parent_bonds = [bond_to_dest_a, bond_to_dest_b];
            let left_inds = indices_except_exact(&c_temp_indices, &excluded_parent_bonds);

            if !retained_nodes.contains(source_name) {
                // If no left indices remain, pass the tensor directly to destination.
                intermediate_tensors
                    .entry(destination_name.clone())
                    .or_default()
                    .push(c_temp);
                continue;
            }

            // Fit sweeps require C to retain A/B's node set. Under
            // PreserveInputTopology a subtree without surviving site indices
            // stays connected by the dimension-one bond of the shared
            // empty-side factorization instead of being pruned.
            let factorize_result =
                super::factorize_allowing_empty_side(&c_temp, &left_inds, |tensor, left| {
                    leaves.factorize(tensor, left, &factorize_options)
                })
                .context("Failed to factorize")?;

            #[cfg(test)]
            zipup_control::tests::record_factorization();

            // INVARIANT: pruning happens before this factorization. Its retained
            // link is passed to the parent and never resized again on this path;
            // see the tree-specific proof in treetn-contraction-outcome.md.
            if let Some(output) = control.edge(source_name, destination_name, factorize_result.rank)
            {
                return Ok(output);
            }

            // Store left factor as result tensor for source node
            result_tensors.insert(source_name.clone(), factorize_result.left);

            // Store right factor (intermediate tensor R) at destination
            intermediate_tensors
                .entry(destination_name.clone())
                .or_default()
                .push(factorize_result.right);

            // Note: bond index update will be handled when building the result TreeTN
        }

        // 9.5. Process root node (if it has intermediate tensors accumulated)
        if let Some(r_list) = intermediate_tensors.remove(&root_name) {
            // Get root tensors from both networks
            let root_a_idx = tn_a
                .node_index(&root_name)
                .ok_or_else(|| anyhow::anyhow!("Root node {:?} not found in tn_a", root_name))?;
            let root_b_idx = tn_b
                .node_index(&root_name)
                .ok_or_else(|| anyhow::anyhow!("Root node {:?} not found in tn_b", root_name))?;

            let root_tensor_a = tn_a
                .tensor(root_a_idx)
                .ok_or_else(|| anyhow::anyhow!("Root tensor not found in tn_a"))?
                .clone();
            let root_tensor_b = tn_b
                .tensor(root_b_idx)
                .ok_or_else(|| anyhow::anyhow!("Root tensor not found in tn_b"))?
                .clone();

            // Contract [R_list..., A[root], B[root]]
            let orphan_legs = orphan_identity_legs.remove(&root_name).unwrap_or_default();
            let structured_classes = identity_nodes
                .contains_key(&root_name)
                .then(|| leaves.structured_delta_classes(&root_tensor_b))
                .flatten();
            let mut root_result = if let Some(classes) = structured_classes {
                apply_structured_delta_block(
                    r_list,
                    root_tensor_a,
                    &root_tensor_b,
                    &classes,
                    &orphan_legs,
                    zipup_block_limit(&root_name, block_limit),
                    leaves,
                )?
            } else {
                let mut tensor_list = r_list;
                tensor_list.push(root_tensor_a);
                tensor_list.push(root_tensor_b);
                if let Some(limit) = block_limit {
                    let tensors: Vec<&T> = tensor_list.iter().collect();
                    check_zipup_block_entries(&root_name, &tensors, limit)?;
                }
                leaves
                    .contract_list(&tensor_list)
                    .context("Failed to contract root node tensors")?
            };
            let remaining_orphans: Vec<_> = orphan_legs
                .into_iter()
                .filter(|leg| root_result.external_indices().contains(leg))
                .collect();
            if !remaining_orphans.is_empty() {
                root_result = sum_out_identity_legs(&root_result, &remaining_orphans, leaves)?;
            }

            // Store root result (no factorization needed)
            result_tensors.insert(root_name.clone(), root_result);
        } else {
            // No intermediate tensors: root is a single node or already processed
            // Check if root tensors need to be contracted
            if !result_tensors.contains_key(&root_name) {
                let root_a_idx = tn_a.node_index(&root_name).ok_or_else(|| {
                    anyhow::anyhow!("Root node {:?} not found in tn_a", root_name)
                })?;
                let root_b_idx = tn_b.node_index(&root_name).ok_or_else(|| {
                    anyhow::anyhow!("Root node {:?} not found in tn_b", root_name)
                })?;

                let root_tensor_a = tn_a
                    .tensor(root_a_idx)
                    .ok_or_else(|| anyhow::anyhow!("Root tensor not found in tn_a"))?;
                let root_tensor_b = tn_b
                    .tensor(root_b_idx)
                    .ok_or_else(|| anyhow::anyhow!("Root tensor not found in tn_b"))?;

                let orphan_legs = orphan_identity_legs.remove(&root_name).unwrap_or_default();
                let structured_classes = identity_nodes
                    .contains_key(&root_name)
                    .then(|| leaves.structured_delta_classes(root_tensor_b))
                    .flatten();
                let mut root_result = if let Some(classes) = structured_classes {
                    apply_structured_delta_block(
                        Vec::new(),
                        root_tensor_a.clone(),
                        root_tensor_b,
                        &classes,
                        &orphan_legs,
                        zipup_block_limit(&root_name, block_limit),
                        leaves,
                    )?
                } else {
                    if let Some(limit) = block_limit {
                        check_zipup_block_entries(
                            &root_name,
                            &[root_tensor_a, root_tensor_b],
                            limit,
                        )?;
                    }
                    center_ops
                        .contract_root_pair(root_tensor_a, root_tensor_b)
                        .context("Failed to contract root node tensors")?
                };
                let remaining_orphans: Vec<_> = orphan_legs
                    .into_iter()
                    .filter(|leg| root_result.external_indices().contains(leg))
                    .collect();
                if !remaining_orphans.is_empty() {
                    root_result = sum_out_identity_legs(&root_result, &remaining_orphans, leaves)?;
                }

                result_tensors.insert(root_name.clone(), root_result);
            }
        }

        // 10. Build result TreeTN
        let mut result = TreeTN::new();

        // Add all result tensors in `tn_a`'s node order (every key of
        // `result_tensors` is a node of `tn_a`). `result_tensors` is a HashMap;
        // iterating it would make the result's node order (and with it
        // `external_indices`, `all_site_indices` and later `add` layouts) depend
        // on the hasher state.
        for node_name in tn_a.node_names() {
            if let Some(tensor) = result_tensors.remove(&node_name) {
                result.add_tensor(node_name, tensor)?;
            }
        }
        if !result_tensors.is_empty() {
            let mut stray: Vec<&V> = result_tensors.keys().collect();
            stray.sort();
            return Err(anyhow::anyhow!(
                "contract_zipup_with: internal error: result tensors for nodes {:?} are not nodes of the first operand",
                stray
            ));
        }

        // Connect nodes based on original topology
        for (source_name, destination_name) in &edges {
            if let (Some(node_a_idx), Some(node_b_idx)) = (
                result.node_index(source_name),
                result.node_index(destination_name),
            ) {
                let tensor_a = result.tensor(node_a_idx).ok_or_else(|| {
                    anyhow::anyhow!(
                        "contract_zipup_with: result tensor not found for node {:?}",
                        source_name
                    )
                })?;
                let tensor_b = result.tensor(node_b_idx).ok_or_else(|| {
                    anyhow::anyhow!(
                        "contract_zipup_with: result tensor not found for node {:?}",
                        destination_name
                    )
                })?;

                // Find the common index (should be the bond index)
                use tensor4all_core::index_ops::common_inds;
                let indices_a = tensor_a.external_indices();
                let indices_b = tensor_b.external_indices();
                let common = common_inds::<T::Index>(&indices_a, &indices_b);
                if let Some(bond_idx) = common.first() {
                    result.connect_internal(node_a_idx, bond_idx, node_b_idx, bond_idx)?;
                }
            }
        }

        // 11. Certify the canonical center and the surviving edges together.
        // As in canonicalize_impl, directions describe the selected form:
        // LU/CI left factors are unit-diagonal rather than isometric.
        if canonical_certified && result.node_index(center).is_some() {
            result.set_canonical_region(std::iter::once(center.clone()))?;
            result.set_canonical_form(Some(form));
            for (source, destination) in &edges {
                if let Some(edge) = result.edge_between(source, destination) {
                    result.set_edge_ortho_towards(edge, Some(destination.clone()))?;
                }
            }
        }

        control.finish(result)
    }

    /// Contract two TreeTNs using naive full contraction.
    ///
    /// This is a reference implementation that:
    /// 1. Replaces internal indices with fresh IDs (sim_internal_inds)
    /// 2. Converts both TreeTNs to full tensors
    /// 3. Contracts along common site indices
    ///
    /// The result is a single tensor, not a TreeTN. This is useful for:
    /// - Testing correctness of more sophisticated algorithms like `contract_zipup`
    /// - Computing exact results for small networks
    ///
    /// # Arguments
    /// * `other` - The other TreeTN to contract with (must have same topology)
    ///
    /// # Returns
    /// A tensor representing the contracted result.
    ///
    /// # Note
    /// This method is O(exp(n)) in both time and memory where n is the number of nodes.
    /// Use `contract_zipup` for efficient contraction of large networks.
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError`] when the two networks have different topologies, or when
    /// materializing either network or contracting the two dense tensors fails.
    ///
    pub fn contract_naive(&self, other: &Self) -> std::result::Result<T, TreeTNOperationError>
    where
        V: Ord,
        <T::Index as IndexLike>::Id:
            Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    {
        self.contract_naive_with_leaves(other, &GlobalLeaves)
    }

    /// The same dense-reference contraction with an explicit leaf strategy
    /// (issue #859 F7).
    pub(crate) fn contract_naive_with_leaves(
        &self,
        other: &Self,
        leaves: &dyn LeafOps<T>,
    ) -> std::result::Result<T, TreeTNOperationError>
    where
        V: Ord,
        <T::Index as IndexLike>::Id:
            Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    {
        // 1. Verify topologies are compatible
        if !self.same_topology(other) {
            return Err(
                anyhow::anyhow!("contract_naive: networks have incompatible topologies").into(),
            );
        }

        // 2. Replace internal indices with fresh IDs to avoid collision
        let tn1 = self.sim_internal_inds();
        let tn2 = other.sim_internal_inds();

        // 3. Convert both networks to full tensors
        let tensor1 = tn1
            .contract_to_tensor_with_leaves(leaves)
            .map_err(|e| anyhow::anyhow!("contract_naive: failed to contract tn1: {}", e))?;
        let tensor2 = tn2
            .contract_to_tensor_with_leaves(leaves)
            .map_err(|e| anyhow::anyhow!("contract_naive: failed to contract tn2: {}", e))?;

        // 4. Exact pairwise product over common site indices. If the caller
        // explicitly asks for a reference product with no common site indices
        // (for example partial_contract with an empty spec), this is the
        // corresponding outer product reference.
        leaves
            .contract_pair(&tensor1, &tensor2)
            .map_err(TreeTNOperationError::from)
    }

    /// Validate that `canonical_region` and edge `ortho_towards` are consistent.
    ///
    /// Rules:
    /// - If `canonical_region` is empty (not canonicalized), all indices must have `ortho_towards == None`.
    /// - If `canonical_region` is non-empty:
    ///
    ///   - It must form a connected subtree
    ///   - All edges from outside the center region must have `ortho_towards` pointing towards the center
    ///   - Edges entirely inside the center region may have `ortho_towards == None`
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError`] when `ortho_towards` is non-empty while
    /// `canonical_region` is empty, when a region node does not exist, when the
    /// region is not connected, or when an edge direction disagrees with the
    /// expected direction towards the region.
    ///
    pub fn validate_ortho_consistency(&self) -> std::result::Result<(), TreeTNOperationError> {
        // If not canonicalized, require no ortho_towards at all
        if self.canonical_region.is_empty() {
            if !self.ortho_towards.is_empty() {
                return Err(TreeTNOperationError::invalid_graph(
                    anyhow::anyhow!(
                        "Found {} ortho_towards entries but canonical_region is empty",
                        self.ortho_towards.len()
                    )
                    .context(
                        "validate_ortho_consistency: canonical_region empty implies no ortho_towards",
                    ),
                ));
            }
            return Ok(());
        }

        // Validate all canonical_region nodes exist and convert to NodeIndex
        let mut center_indices = std::collections::HashSet::new();
        for c in &self.canonical_region {
            let idx = self
                .graph
                .node_index(c)
                .ok_or_else(|| anyhow::anyhow!("canonical_region node {:?} does not exist", c))?;
            center_indices.insert(idx);
        }

        // Check canonical_region connectivity
        if !self.site_index_network.is_connected_subset(&center_indices) {
            return Err(TreeTNOperationError::invalid_graph(
                anyhow::anyhow!("canonical_region is not connected").context(
                    "validate_ortho_consistency: canonical_region must form a connected subtree",
                ),
            ));
        }

        // Get expected edges from edges_to_canonicalize_to_region
        let expected_edges = self
            .site_index_network
            .edges_to_canonicalize_to_region(&center_indices);

        // Build a set of expected (bond, expected_direction) pairs
        let mut expected_directions: FxHashMap<T::Index, V> = FxHashMap::default();
        for (src, dst) in expected_edges.iter() {
            // Find the edge between src and dst
            let edge = self
                .graph
                .graph()
                .find_edge(*src, *dst)
                .or_else(|| self.graph.graph().find_edge(*dst, *src))
                .ok_or_else(|| anyhow::anyhow!("Edge not found between {:?} and {:?}", src, dst))?;

            let bond = self
                .bond_index(edge)
                .ok_or_else(|| anyhow::anyhow!("Bond index not found for edge"))?
                .clone();

            // The expected ortho_towards direction is dst (towards center)
            let dst_name = self
                .graph
                .node_name(*dst)
                .ok_or_else(|| anyhow::anyhow!("Node name not found for {:?}", dst))?
                .clone();

            expected_directions.insert(bond, dst_name);
        }

        // Verify all expected directions are present in ortho_towards
        for (bond, expected_dir) in &expected_directions {
            match self.ortho_towards.get(bond) {
                Some(actual_dir) => {
                    if actual_dir != expected_dir {
                        return Err(TreeTNOperationError::invalid_graph(
                            anyhow::anyhow!(
                                "ortho_towards for bond {:?} points to {:?} but expected {:?}",
                                bond,
                                actual_dir,
                                expected_dir
                            )
                            .context("validate_ortho_consistency: wrong direction"),
                        ));
                    }
                }
                None => {
                    return Err(TreeTNOperationError::invalid_graph(
                        anyhow::anyhow!(
                            "ortho_towards for bond {:?} is missing, expected to point to {:?}",
                            bond,
                            expected_dir
                        )
                        .context("validate_ortho_consistency: missing ortho_towards"),
                    ));
                }
            }
        }

        // Verify no unexpected bond ortho_towards entries
        // (site index ortho_towards are allowed even if not in expected_directions)
        let bond_indices: FxHashSet<T::Index> = self
            .graph
            .graph()
            .edge_indices()
            .filter_map(|e| self.bond_index(e))
            .cloned()
            .collect();

        for idx in self.ortho_towards.keys() {
            if bond_indices.contains(idx) && !expected_directions.contains_key(idx) {
                // This is a bond inside the canonical_region - should not have ortho_towards
                return Err(TreeTNOperationError::invalid_graph(
                    anyhow::anyhow!(
                        "Unexpected ortho_towards for bond {:?} (inside canonical_region)",
                        idx
                    )
                    .context(
                        "validate_ortho_consistency: bonds inside center should not have ortho_towards",
                    ),
                ));
            }
        }

        Ok(())
    }
}

impl<V> TreeTN<tensor4all_core::IdxTensor, V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    <tensor4all_core::DynIndex as IndexLike>::Id:
        Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
{
    /// Contract two TreeTNs with the same topology using zip-up, running the
    /// contraction's numerical work in a caller-owned execution context.
    ///
    /// The same algorithm, arguments and validation as
    /// [`TreeTN::contract_zipup_with`]; what differs is the resource the
    /// per-site contractions and factorizations run in (issue #859 F7). They go
    /// through the context-scoped core entries (`contract_pair_on_session`,
    /// `factorize_in`) instead of the process-global route. The `Unitary` (SVD)
    /// form is supported; `LU` and `CI` forms have no context-scoped
    /// factorization path in core and are refused with a typed error rather
    /// than silently run on the global context. The `factorize_auto` Gram
    /// shortcut has no context-scoped twin, so the context route uses the
    /// direct truncated-SVD factorization with the same options; results agree
    /// with the plain route to tight tolerance (recorded in
    /// `docs/design/859-f7-consumer-inventory.md`).
    ///
    /// # Arguments
    /// * `other` - The other TreeTN to contract with (must have same topology)
    /// * `center` - The center node name towards which to contract
    /// * `form` - Canonical form (`Unitary` runs in `context`; `LU`/`CI` are refused)
    /// * `svd_policy` - Optional SVD truncation policy; only valid with `Unitary`.
    ///   A zero threshold and no `max_bond_dim` request an exact zip-up, which
    ///   factorizes every block by untruncated QR in `context` instead of SVD.
    /// * `max_bond_dim` - Optional positive maximum bond dimension; `None` means no cap
    /// * `context` - The caller-owned execution context the numerics run in
    ///
    /// # Returns
    /// The contracted TreeTN result.
    ///
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError`] when `form` is not [`CanonicalForm::Unitary`], when
    /// `max_bond_dim` is zero, when the networks have different topologies, when
    /// `center` is not a node, or when a contraction or factorization step fails
    /// in `context`.
    ///
    /// # Examples
    /// ```
    /// use std::sync::Arc;
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_tensorbackend::{CpuExecutionContext, ExecutionContext};
    /// use tensor4all_treetn::{CanonicalForm, TreeTN};
    /// use tensor4all_tensorbackend::CpuBackend;
    /// let site = DynIndex::new_dyn(2);
    /// let context = ExecutionContext::Cpu(Arc::new(
    ///     CpuExecutionContext::from_backend(CpuBackend::new())));
    /// let a = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense_in(&context, vec![site.clone()], vec![1.0, 2.0]).unwrap()],
    ///     vec![0]).unwrap();
    /// let b = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense_in(&context, vec![site], vec![1.0, 1.0]).unwrap()],
    ///     vec![0]).unwrap();
    /// let result = a.contract_zipup_with_in(&b, &0, CanonicalForm::Unitary, None, None, &context)?;
    /// assert_eq!(result.node_count(), 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn contract_zipup_with_in(
        &self,
        other: &Self,
        center: &V,
        form: CanonicalForm,
        svd_policy: Option<SvdTruncationPolicy>,
        max_bond_dim: Option<usize>,
        context: &tensor4all_tensorbackend::ExecutionContext,
    ) -> std::result::Result<Self, TreeTNOperationError>
    where
        V: Ord,
    {
        if form != CanonicalForm::Unitary {
            return Err(TreeTNOperationError::invalid_configuration(anyhow::anyhow!(
                "contract_zipup_with_in: the {form:?} form has no context-scoped                  factorization path; use contract_zipup_with() or the Unitary form"
            )));
        }
        self.contract_zipup_impl(
            other,
            center,
            form,
            svd_policy,
            max_bond_dim,
            ContractionTopology::PruneScalarSubtrees,
            &IdentityNodes::new(),
            &SessionLeaves(context.clone()),
        )
        .map_err(TreeTNOperationError::from)
    }
}

// ============================================================================
// Helper functions
// ============================================================================

/// Find common indices between two tensors by exact index identity.
fn find_common_indices<T: TensorLike>(a: &T, b: &T) -> Vec<T::Index>
where
    T::Index: Eq + std::hash::Hash,
{
    let a_indices: FxHashSet<_> = a.external_indices().into_iter().collect();
    b.external_indices()
        .into_iter()
        .filter(|i| a_indices.contains(i))
        .collect()
}

// ============================================================================
// Contraction Method Dispatcher
// ============================================================================

use super::fit::FitContractionOptions;

/// Contraction method for TreeTN operations.
///
/// # Examples
///
/// ```
/// use tensor4all_treetn::contraction::{ContractionMethod, ContractionOptions};
///
/// let options = ContractionOptions::new(ContractionMethod::Src)
///     .with_max_bond_dim(8);
/// assert_eq!(options.method, ContractionMethod::Src);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ContractionMethod {
    /// Zip-up contraction (faster, one-pass). Its `max_bond_dim` caps the
    /// intermediate factorizations, whose ranks can exceed the final rank;
    /// see [`TreeTN::contract_zipup`].
    #[default]
    Zipup,
    /// Fit/variational contraction (iterative optimization).
    ///
    /// Repeated calls with the same inputs are bitwise reproducible within one
    /// process: the two-site updates order their legs by position rather than
    /// by index identity.
    Fit,
    /// Generic dense/reference contraction: contract to a full tensor, then
    /// decompose back to TreeTN.
    ///
    /// Useful for small debugging cases, but O(exp(n)) in memory. This variant
    /// is not the algorithm used by `apply_linear_operator(...,
    /// ApplyOptions::naive())`, which has a dedicated local exact apply path.
    Naive,
    /// Successive randomized compression (sketch, QR, and projection).
    Src,
}

/// Options specific to successive randomized compression (SRC).
///
/// `rtol = None` selects fixed-rank mode; fixed-rank SRC requires
/// [`ContractionOptions::with_max_bond_dim`] to provide an upper bound for the
/// output rank. Each cut clamps that bound to its local row dimension and
/// opposite-side support, so a realized bond may be smaller than requested.
/// `rtol = Some(_)` selects adaptive mode and requires a finite maximum rank,
/// supplied either by [`Self::max_rank`] or by the contraction's
/// `max_bond_dim`.
///
/// # Examples
///
/// ```
/// use tensor4all_treetn::contraction::SrcOptions;
///
/// let options = SrcOptions::adaptive(1.0e-8, 32);
/// assert_eq!(options.rtol, Some(1.0e-8));
/// assert_eq!(options.max_rank, Some(32));
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct SrcOptions {
    /// Relative stopping tolerance in adaptive mode; `None` selects fixed rank.
    /// Adaptive values must be finite and non-negative.
    ///
    /// The tolerance is not an error bound: the error is estimated from the same
    /// random probes that build the sketch. A part of the result that all probes
    /// hardly see, such as a narrow peak on a long network, can be missing from
    /// the result without a warning. A larger [`Self::min_rank`] uses more probes
    /// from the start but does not remove this risk. [`Self::error_check`] turns
    /// such a failure into an error.
    ///
    /// The test applies to each cut separately and the errors of the cuts
    /// accumulate, so the total relative error can also exceed `rtol` somewhat.
    pub rtol: Option<f64>,
    /// Absolute stopping tolerance in adaptive mode. The default is zero.
    /// Fixed-rank mode requires this to remain zero because it has no stopping
    /// test.
    pub atol: f64,
    /// Minimum adaptive sketch rank before the stopping test may succeed.
    /// The default is 2.
    pub min_rank: usize,
    /// Number of columns added when adaptive SRC expands its sketch. The
    /// default is 3.
    pub rank_increment: usize,
    /// Maximum adaptive sketch rank. Fixed-rank mode leaves this as `None`.
    pub max_rank: Option<usize>,
    /// Whether to run the optional TreeTN SVD truncation sweep after the SRC
    /// projection. The default is `false`, matching the paper's core SRC
    /// algorithm; enable it explicitly when an oversampled final round is
    /// desired.
    ///
    /// Without it, an adaptive bond is about one to two times the smallest bond
    /// for the same tolerance, depending on how fast the singular values decay.
    /// The adaptive results in Fig. 4 of
    /// [arXiv:2504.06475](https://arxiv.org/abs/2504.06475) include a final
    /// truncation, so compare bonds with that figure only when this is `true`.
    /// With it and an SVD policy in the contraction options, the sketch uses
    /// `0.1 * rtol`, which makes the sampling more expensive.
    pub final_svd: bool,
    /// Seed for deterministic random probe generation. The default is zero.
    /// [`contract_src_with_rng`] ignores this field and consumes its supplied
    /// random stream directly.
    pub seed: u64,
    /// Optional check of the error of the finished result, before the final
    /// SVD truncation. The default `None` skips it at no cost. The check never
    /// changes a result; it only refuses one. See [`SrcErrorCheck`] for its
    /// cost and limits.
    pub error_check: Option<SrcErrorCheck>,
    /// Number of terms of a sum, counted from the first, that keep all their
    /// environments in memory until the sweep has used them. The default `None`
    /// keeps them for every term.
    ///
    /// Each other term keeps about the square root of the number of sites and
    /// computes the rest again at every site. This trades time for memory; the
    /// result changes at most by rounding. `Some(0)` needs the least memory.
    /// A single product is a sum of one term. See
    /// [`apply_linear_operator_sum_to_indices_on_session`](crate::apply_linear_operator_sum_to_indices_on_session).
    pub cached_terms: Option<usize>,
}

impl Default for SrcOptions {
    fn default() -> Self {
        Self {
            rtol: None,
            atol: 0.0,
            min_rank: 2,
            rank_increment: 3,
            max_rank: None,
            final_svd: false,
            seed: 0,
            error_check: None,
            cached_terms: None,
        }
    }
}

impl SrcOptions {
    /// Tightens the sketch's own adaptive `rtol` to a tenth of itself when a
    /// final SVD round with a tolerance-bearing policy will run afterward.
    /// This scales `self.rtol`, not the final truncation policy's threshold —
    /// the two tolerances are independent and are not reconciled here, so
    /// callers who set both should keep them consistent by hand.
    fn sketch_options(&self, final_truncation_has_tolerance: bool) -> Self {
        let mut options = self.clone();
        if self.final_svd && final_truncation_has_tolerance {
            if let Some(rtol) = self.rtol {
                options.rtol = Some(0.1 * rtol);
            }
        }
        options
    }

    /// Create fixed-rank SRC options.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetn::contraction::SrcOptions;
    ///
    /// let options = SrcOptions::fixed().with_seed(7);
    /// assert_eq!(options.rtol, None);
    /// assert_eq!(options.seed, 7);
    /// ```
    pub fn fixed() -> Self {
        Self::default()
    }

    /// Create adaptive SRC options.
    ///
    /// # Arguments
    /// * `rtol` - Relative stopping tolerance; not an error bound, see
    ///   [`Self::rtol`].
    /// * `max_rank` - Mandatory finite maximum sketch rank.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetn::contraction::SrcOptions;
    ///
    /// let options = SrcOptions::adaptive(1.0e-8, 32);
    /// assert_eq!(options.rtol, Some(1.0e-8));
    /// assert_eq!(options.max_rank, Some(32));
    /// ```
    pub fn adaptive(rtol: f64, max_rank: usize) -> Self {
        Self {
            rtol: Some(rtol),
            max_rank: Some(max_rank),
            ..Self::default()
        }
    }

    /// Set the adaptive relative tolerance, selecting adaptive mode.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetn::contraction::SrcOptions;
    ///
    /// let options = SrcOptions::fixed().with_rtol(1.0e-7);
    /// assert_eq!(options.rtol, Some(1.0e-7));
    /// ```
    pub fn with_rtol(mut self, rtol: f64) -> Self {
        self.rtol = Some(rtol);
        self
    }

    /// Set the adaptive absolute tolerance.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetn::contraction::SrcOptions;
    ///
    /// let options = SrcOptions::adaptive(1.0e-7, 16).with_atol(1.0e-10);
    /// assert_eq!(options.atol, 1.0e-10);
    /// ```
    pub fn with_atol(mut self, atol: f64) -> Self {
        self.atol = atol;
        self
    }

    /// Set the minimum adaptive sketch rank.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetn::contraction::SrcOptions;
    ///
    /// let options = SrcOptions::adaptive(1.0e-7, 16).with_min_rank(4);
    /// assert_eq!(options.min_rank, 4);
    /// ```
    pub fn with_min_rank(mut self, min_rank: usize) -> Self {
        self.min_rank = min_rank;
        self
    }

    /// Set the adaptive sketch expansion size.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetn::contraction::SrcOptions;
    ///
    /// let options = SrcOptions::adaptive(1.0e-7, 16).with_rank_increment(4);
    /// assert_eq!(options.rank_increment, 4);
    /// ```
    pub fn with_rank_increment(mut self, rank_increment: usize) -> Self {
        self.rank_increment = rank_increment;
        self
    }

    /// Set the maximum adaptive sketch rank.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetn::contraction::SrcOptions;
    ///
    /// let options = SrcOptions::fixed().with_rtol(1.0e-7).with_max_rank(16);
    /// assert_eq!(options.max_rank, Some(16));
    /// ```
    pub fn with_max_rank(mut self, max_rank: usize) -> Self {
        self.max_rank = Some(max_rank);
        self
    }

    /// Set whether final SVD truncation is applied after SRC projection.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetn::contraction::SrcOptions;
    ///
    /// let options = SrcOptions::fixed().with_final_svd(false);
    /// assert!(!options.final_svd);
    /// ```
    pub fn with_final_svd(mut self, final_svd: bool) -> Self {
        self.final_svd = final_svd;
        self
    }

    /// Set the deterministic random probe seed.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetn::contraction::SrcOptions;
    ///
    /// let options = SrcOptions::fixed().with_seed(123);
    /// assert_eq!(options.seed, 123);
    /// ```
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Fail when the error of the finished result is above a limit.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetn::contraction::{SrcErrorCheck, SrcOptions};
    ///
    /// // An operator that keeps the norm, applied to a state of norm 1.
    /// let check = SrcErrorCheck::given(1.0e-6, 1.0);
    /// let options = SrcOptions::adaptive(1.0e-7, 16).with_error_check(check);
    /// assert_eq!(options.error_check, Some(check));
    /// ```
    pub fn with_error_check(mut self, check: SrcErrorCheck) -> Self {
        self.error_check = Some(check);
        self
    }

    /// Set how many terms of a sum keep all their environments in memory.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetn::contraction::SrcOptions;
    ///
    /// let options = SrcOptions::adaptive(1.0e-7, 16).with_cached_terms(8);
    /// assert_eq!(options.cached_terms, Some(8));
    /// ```
    pub fn with_cached_terms(mut self, cached_terms: usize) -> Self {
        self.cached_terms = Some(cached_terms);
        self
    }

    /// Validate SRC-specific options against the requested output rank.
    ///
    /// # Errors
    ///
    /// Returns an error when fixed rank has no output cap, adaptive mode has no
    /// finite maximum rank, tolerances are invalid, rank controls are zero or
    /// inconsistent, or [`Self::error_check`] has a limit below about 1.5e-8 or
    /// an invalid norm.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetn::contraction::SrcOptions;
    ///
    /// SrcOptions::adaptive(1.0e-8, 32)
    ///     .validate(Some(32))
    ///     .unwrap();
    /// assert!(SrcOptions::fixed().validate(None).is_err());
    /// ```
    pub fn validate(&self, output_max_bond_dim: Option<usize>) -> Result<()> {
        if !self.atol.is_finite() || self.atol < 0.0 {
            anyhow::bail!("SRC absolute tolerance must be finite and non-negative");
        }
        if self.min_rank == 0 {
            anyhow::bail!("SRC minimum rank must be at least 1");
        }
        if self.rank_increment == 0 {
            anyhow::bail!("SRC rank increment must be at least 1");
        }
        if let Some(check) = &self.error_check {
            check.validate()?;
        }

        match self.rtol {
            None => {
                if self.atol != 0.0 {
                    anyhow::bail!("SRC absolute tolerance is only valid in adaptive mode");
                }
                if self.max_rank.is_some() {
                    anyhow::bail!("SRC maximum rank is only valid in adaptive mode");
                }
                if output_max_bond_dim.is_none() {
                    anyhow::bail!("fixed-rank SRC requires an explicit max_bond_dim output rank");
                }
            }
            Some(rtol) => {
                if !rtol.is_finite() || rtol < 0.0 {
                    anyhow::bail!("SRC relative tolerance must be finite and non-negative");
                }
                let max_rank = self.max_rank.or(output_max_bond_dim).ok_or_else(|| {
                    anyhow::anyhow!("adaptive SRC requires an explicit maximum rank")
                })?;
                if max_rank == 0 {
                    anyhow::bail!("adaptive SRC maximum rank must be at least 1");
                }
                if self.min_rank > max_rank {
                    anyhow::bail!(
                        "adaptive SRC minimum rank {} exceeds maximum rank {}",
                        self.min_rank,
                        max_rank
                    );
                }
                if !self.final_svd
                    && output_max_bond_dim.is_some_and(|output_max| max_rank > output_max)
                {
                    anyhow::bail!(
                        "adaptive SRC max_rank exceeds max_bond_dim when final_svd is disabled"
                    );
                }
            }
        }
        Ok(())
    }
}

/// Options for the generic contract function.
#[derive(Debug, Clone)]
pub struct ContractionOptions {
    /// Contraction method to use.
    pub method: ContractionMethod,
    /// Upper bound on the bond dimension. SRC additionally clamps this bound
    /// at each cut to the local row dimension and opposite-side support.
    pub max_bond_dim: Option<usize>,
    /// Maximum number of entries in any exact zip-up contraction block.
    ///
    /// The limit is checked from the block's output indices before the block
    /// is allocated. It applies only when zip-up is exact (a zero-threshold
    /// SVD policy and no `max_bond_dim`); other methods and truncating zip-up
    /// ignore it. `None` keeps the existing behavior.
    pub max_block_entries: Option<usize>,
    /// Explicit SVD truncation policy (optional).
    pub svd_policy: Option<SvdTruncationPolicy>,
    /// QR-specific relative tolerance (optional).
    pub qr_rtol: Option<f64>,
    /// Number of full sweeps for Fit method.
    ///
    /// A full sweep visits each edge twice (forward and backward) using an Euler tour.
    pub nfullsweeps: usize,
    /// Convergence tolerance for Fit method (None = fixed sweeps).
    pub convergence_tol: Option<f64>,
    /// Factorization algorithm for Fit method.
    pub factorize_alg: FactorizeAlg,
    /// RSVD oversampling and power iterations; deterministic methods ignore these.
    pub randomized: tensor4all_core::RangeOptions,
    /// Seed for RSVD convenience calls; caller-RNG entries ignore this field.
    pub rsvd_seed: u64,

    /// Maximum dense elements allowed for generic Naive dense/reference
    /// contraction.
    ///
    /// `None` rejects the generic dense/reference path. Set this only for
    /// small debugging or reference cases where full dense materialization of
    /// both inputs and the contracted result is expected and bounded.
    pub dense_reference_limit: Option<usize>,
    /// Maximum dense elements allowed for explicit mismatched-topology
    /// reference fallback in `partial_contract`.
    ///
    /// `None` rejects the fallback; compatible tree-union mismatches are first
    /// handled by structural dimension-1 topology alignment without dense
    /// materialization. Set this only for small reference/debug cases where
    /// full dense materialization is acceptable if structural alignment fails.
    pub mismatched_topology_dense_limit: Option<usize>,
    /// SRC-specific rank, tolerance, probe, and finalization controls.
    pub src_options: SrcOptions,
    /// Fit only: bond cap of the zip-up start (see [`FitContractionOptions::initial_max_bond_dim`]); `None`
    /// (default) uses `max_bond_dim`. Other methods ignore it, but every entry point rejects `0`.
    pub initial_max_bond_dim: Option<usize>,
    /// Fit only: residual check after the sweeps (see [`FitContractionOptions::residual_check`]);
    /// [`ResidualCheck::Off`](crate::ResidualCheck::Off) (default) runs none. A failed check makes the
    /// contraction return [`TreeTNOperationError::FitResidualCheckFailed`]. Any other method refuses an enabled
    /// check rather than ignore it.
    pub residual_check: crate::ResidualCheck,
}

impl Default for ContractionOptions {
    fn default() -> Self {
        Self {
            method: ContractionMethod::default(),
            max_bond_dim: None,
            max_block_entries: None,
            svd_policy: None,
            qr_rtol: None,
            nfullsweeps: 1,
            convergence_tol: None,
            factorize_alg: FactorizeAlg::default(),
            randomized: tensor4all_core::RangeOptions::default(),
            rsvd_seed: 0,

            dense_reference_limit: None,
            mismatched_topology_dense_limit: None,
            src_options: SrcOptions::default(),
            initial_max_bond_dim: None,
            residual_check: crate::ResidualCheck::Off,
        }
    }
}

impl ContractionOptions {
    /// Validate truncation, initialization, and method-specific factorization options.
    ///
    /// Call this before choosing an exact shortcut that bypasses [`contract`].
    /// It checks option consistency without accessing tensors or running kernels.
    ///
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError::InvalidConfiguration`] for a zero bond
    /// cap, an invalid SVD threshold, inconsistent RSVD parameters, invalid
    /// SRC rank/tolerance settings, or a residual check that Fit cannot run
    /// (`ResidualCheck::Full`, invalid probe parameters, or any check with a
    /// method other than Fit). Tensor topology and dense reference limits
    /// are checked separately when the contraction runs.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetn::contraction::ContractionOptions;
    ///
    /// let options = ContractionOptions::default();
    /// options.validate()?;
    /// assert!(options.with_initial_max_bond_dim(0).validate().is_err());
    /// # Ok::<(), tensor4all_treetn::TreeTNOperationError>(())
    /// ```
    pub fn validate(&self) -> std::result::Result<(), TreeTNOperationError> {
        validate_contract_options(self).map_err(TreeTNOperationError::invalid_configuration)
    }

    /// Create options with specified method.
    pub fn new(method: ContractionMethod) -> Self {
        Self {
            method,
            ..Default::default()
        }
    }

    /// Create options for zipup contraction.
    pub fn zipup() -> Self {
        Self::new(ContractionMethod::Zipup)
    }

    /// Create options for fit contraction.
    pub fn fit() -> Self {
        Self::new(ContractionMethod::Fit)
    }

    /// Create options for successive randomized compression.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetn::contraction::{ContractionMethod, ContractionOptions};
    ///
    /// let options = ContractionOptions::src().with_max_bond_dim(16);
    /// assert_eq!(options.method, ContractionMethod::Src);
    /// ```
    pub fn src() -> Self {
        Self::new(ContractionMethod::Src)
    }

    /// Replace the SRC-specific options.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetn::contraction::{ContractionOptions, SrcOptions};
    ///
    /// let options = ContractionOptions::src()
    ///     .with_max_bond_dim(16)
    ///     .with_src_options(SrcOptions::adaptive(1.0e-8, 16));
    /// assert_eq!(options.src_options.rtol, Some(1.0e-8));
    /// ```
    pub fn with_src_options(mut self, src_options: SrcOptions) -> Self {
        self.src_options = src_options;
        self
    }

    /// Set the upper bound on bond dimensions.
    ///
    /// Fixed-rank SRC may realize smaller bonds when a cut has less row-space
    /// or opposite-side support than this bound.
    pub fn with_max_bond_dim(mut self, max_bond_dim: usize) -> Self {
        self.max_bond_dim = Some(max_bond_dim);
        self
    }

    /// Limit each exact zip-up block to at most `max_entries` entries.
    ///
    /// The entry count is checked before allocating the block. The limit is
    /// active only with a zero-threshold SVD policy and no `max_bond_dim`;
    /// other methods and truncating zip-up ignore it.
    pub fn with_max_block_entries(mut self, max_entries: usize) -> Self {
        self.max_block_entries = Some(max_entries);
        self
    }

    /// Fit only: cap the bond dimension of the zip-up start (see [`Self::initial_max_bond_dim`]); `0` is rejected
    /// when the contraction runs. The sweeps grow the bonds beyond the start only as far as `svd_policy` or
    /// `max_bond_dim` allows; without either they keep the start's bond dimensions.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::SvdTruncationPolicy;
    /// use tensor4all_treetn::contraction::ContractionOptions;
    ///
    /// // A cheap start of bond dimension 16; the tolerance lets the sweep grow the bonds beyond it.
    /// let options = ContractionOptions::fit()
    ///     .with_svd_policy(SvdTruncationPolicy::new(1e-10))
    ///     .with_initial_max_bond_dim(16);
    /// assert_eq!(options.initial_max_bond_dim, Some(16));
    /// assert_eq!(options.max_bond_dim, None);
    /// ```
    pub fn with_initial_max_bond_dim(mut self, max_bond_dim: usize) -> Self {
        self.initial_max_bond_dim = Some(max_bond_dim);
        self
    }

    /// Set the SVD truncation policy.
    pub fn with_svd_policy(mut self, policy: SvdTruncationPolicy) -> Self {
        self.svd_policy = Some(policy);
        self
    }

    /// Set the QR-specific relative tolerance.
    pub fn with_qr_rtol(mut self, rtol: f64) -> Self {
        self.qr_rtol = Some(rtol);
        self
    }

    /// Set number of full sweeps for Fit method.
    pub fn with_nfullsweeps(mut self, nfullsweeps: usize) -> Self {
        self.nfullsweeps = nfullsweeps;
        self
    }

    /// Set convergence tolerance for Fit method.
    pub fn with_convergence_tol(mut self, tol: f64) -> Self {
        self.convergence_tol = Some(tol);
        self
    }

    /// Check the Fit result after the sweeps (see [`Self::residual_check`]).
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetn::contraction::ContractionOptions;
    /// use tensor4all_treetn::ResidualCheck;
    ///
    /// let probe = ResidualCheck::random_probe(2, 4, 7, 1.0e-6);
    /// assert!(ContractionOptions::fit().with_residual_check(probe.clone()).validate().is_ok());
    /// // Only Fit runs the check; another method refuses it.
    /// assert!(ContractionOptions::zipup().with_residual_check(probe).validate().is_err());
    /// ```
    pub fn with_residual_check(mut self, check: crate::ResidualCheck) -> Self {
        self.residual_check = check;
        self
    }

    /// Set the Fit factorization algorithm, or select RSVD for Fit and Zipup.
    pub fn with_factorize_alg(mut self, alg: FactorizeAlg) -> Self {
        self.factorize_alg = alg;
        self
    }

    /// Allow generic Naive dense/reference contraction using a shared
    /// [`DenseElementBudget`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::DenseElementBudget;
    /// use tensor4all_treetn::contraction::ContractionOptions;
    ///
    /// let options = ContractionOptions::default()
    ///     .with_dense_reference_budget(DenseElementBudget::new(1024));
    /// assert_eq!(options.dense_reference_limit, Some(1024));
    /// ```
    pub fn with_dense_reference_budget(mut self, budget: DenseElementBudget) -> Self {
        self.dense_reference_limit = Some(budget.max_elements());
        self
    }

    /// Allow generic Naive dense/reference contraction up to `max_elements`.
    ///
    /// # Arguments
    /// * `max_elements` - Maximum number of elements allowed in each full dense
    ///
    ///   input tensor and in the dense contracted result. Typical values should
    ///   remain small and test-sized.
    ///
    /// # Returns
    /// Updated options with the dense/reference contraction limit enabled.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetn::contraction::ContractionOptions;
    ///
    /// let options = ContractionOptions::default().with_dense_reference_limit(1024);
    /// assert_eq!(options.dense_reference_limit, Some(1024));
    /// ```
    pub fn with_dense_reference_limit(self, max_elements: usize) -> Self {
        self.with_dense_reference_budget(DenseElementBudget::new(max_elements))
    }

    /// Allow `partial_contract` to use its mismatched-topology dense reference
    /// fallback under a shared [`DenseElementBudget`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::DenseElementBudget;
    /// use tensor4all_treetn::contraction::ContractionOptions;
    ///
    /// let options = ContractionOptions::default()
    ///     .with_mismatched_topology_dense_budget(DenseElementBudget::new(1024));
    /// assert_eq!(options.mismatched_topology_dense_limit, Some(1024));
    /// ```
    pub fn with_mismatched_topology_dense_budget(mut self, budget: DenseElementBudget) -> Self {
        self.mismatched_topology_dense_limit = Some(budget.max_elements());
        self
    }

    /// Allow `partial_contract` to use its mismatched-topology dense reference
    /// fallback up to `max_elements` elements if structural alignment fails.
    ///
    /// # Arguments
    /// * `max_elements` - Maximum number of elements allowed in each dense
    ///
    ///   intermediate and in the dense contracted result. Typical values should
    ///   remain small and test-sized.
    ///
    /// # Returns
    /// Updated options with the dense/reference fallback limit enabled. This
    /// does not force dense materialization; compatible tree-union topology
    /// mismatches are handled by structural dimension-1 alignment first.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetn::contraction::ContractionOptions;
    ///
    /// let options = ContractionOptions::default()
    ///     .with_mismatched_topology_dense_limit(1024);
    /// assert_eq!(options.mismatched_topology_dense_limit, Some(1024));
    /// ```
    pub fn with_mismatched_topology_dense_limit(self, max_elements: usize) -> Self {
        self.with_mismatched_topology_dense_budget(DenseElementBudget::new(max_elements))
    }
}

pub(super) fn dense_contract_output_indices<I: IndexLike>(
    a_indices: &[I],
    b_indices: &[I],
) -> Vec<I> {
    let mut b_remaining = b_indices.to_vec();
    let mut output = Vec::new();

    for idx_a in a_indices {
        if let Some(position) = b_remaining
            .iter()
            .position(|idx_b| idx_a.is_contractable(idx_b))
        {
            b_remaining.remove(position);
        } else {
            output.push(idx_a.clone());
        }
    }

    output.extend(b_remaining);
    output
}

pub(super) fn check_dense_reference_budget<I: IndexLike>(
    context: &str,
    mode: &str,
    label: &'static str,
    indices: &[I],
    budget: DenseElementBudget,
) -> Result<()> {
    let dims: Vec<usize> = indices.iter().map(IndexLike::dim).collect();
    budget.check_dims(label, &dims).map_err(|err| match err {
        DenseBudgetError::Overflow { .. } => anyhow::anyhow!(
            "{context}: dense/reference element count overflowed while checking limit ({err})"
        ),
        DenseBudgetError::Exceeded {
            elements,
            max_elements,
            ..
        } => anyhow::anyhow!(
            "{context}: {mode} would materialize {label} with {elements} elements, exceeding limit {max_elements}"
        ),
        other => anyhow::Error::new(other),
    })?;
    Ok(())
}

fn validate_naive_dense_reference_limit<T, V>(
    tn_a: &TreeTN<T, V>,
    tn_b: &TreeTN<T, V>,
    options: &ContractionOptions,
) -> Result<()>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let Some(max_elements) = options.dense_reference_limit else {
        anyhow::bail!(
            "contract: Naive dense/reference contraction requires an explicit dense/reference limit; call ContractionOptions::with_dense_reference_limit(max_elements) for small reference cases"
        );
    };

    let budget = DenseElementBudget::new(max_elements);
    let a_external = tn_a.external_indices();
    let b_external = tn_b.external_indices();
    let output = dense_contract_output_indices(&a_external, &b_external);

    check_dense_reference_budget(
        "contract",
        "Naive dense/reference contraction",
        "first TreeTN",
        &a_external,
        budget,
    )?;
    check_dense_reference_budget(
        "contract",
        "Naive dense/reference contraction",
        "second TreeTN",
        &b_external,
        budget,
    )?;
    check_dense_reference_budget(
        "contract",
        "Naive dense/reference contraction",
        "contracted result",
        &output,
        budget,
    )
}

/// Shared entry validation for every contraction dispatch ([`contract`] and
/// [`contract_in`]): invalid truncation options or an invalid SRC
/// configuration are rejected on every method, including the single-node and
/// zero-sweep short-cuts, so the sibling entries cannot drift.
pub(crate) fn validate_contract_options(options: &ContractionOptions) -> Result<()> {
    if options.factorize_alg == FactorizeAlg::RSVD {
        if !matches!(
            options.method,
            ContractionMethod::Fit | ContractionMethod::Zipup
        ) {
            anyhow::bail!("RSVD factorization is supported by Fit and Zipup only");
        }
        let mut factorization = FactorizeOptions::rsvd(options.max_bond_dim.unwrap_or(0));
        factorization.svd_policy = options.svd_policy;
        factorization.qr_rtol = options.qr_rtol;
        factorization.randomized = options.randomized;
        factorization.validate()?;
    }
    validate_svd_truncation_options(options.max_bond_dim, options.svd_policy)
        .context("invalid contraction options")?;
    validate_svd_truncation_options(options.initial_max_bond_dim, None)
        .context("invalid contraction options: initial_max_bond_dim")?;
    if options.method == ContractionMethod::Src {
        options
            .src_options
            .validate(options.max_bond_dim)
            .context("invalid SRC options")?;
    }
    // Both refusals stay `InvalidConfiguration` through the `anyhow` chain of the contraction entries.
    if options.residual_check.is_enabled() && options.method != ContractionMethod::Fit {
        return Err(TreeTNOperationError::invalid_configuration(anyhow::anyhow!(
            "a residual check is run by ContractionMethod::Fit only, not by {:?}",
            options.method
        ))
        .into());
    }
    super::fit::validate_fit_residual_check(&options.residual_check)?;
    Ok(())
}

/// The Fit options a [`ContractionOptions`] stands for: its sweep count, truncation, factorization, RSVD,
/// convergence and zip-up start settings. [`contract`] runs [`ContractionMethod::Fit`] with these, and a caller of
/// [`contract_fit_from_initial`](crate::contract_fit_from_initial) or
/// [`contract_fit_from_initial_on_session`](crate::contract_fit_from_initial_on_session) that holds a
/// [`ContractionOptions`] gets the same Fit settings from it. The `method` field is not read.
///
/// # Examples
///
/// ```
/// use tensor4all_treetn::contraction::ContractionOptions;
/// use tensor4all_treetn::FitOptions;
///
/// let options = ContractionOptions::fit().with_nfullsweeps(3).with_max_bond_dim(8);
/// let fit = FitOptions::from(&options);
/// assert_eq!((fit.nfullsweeps, fit.max_bond_dim), (3, Some(8)));
/// ```
impl From<&ContractionOptions> for FitContractionOptions {
    fn from(options: &ContractionOptions) -> Self {
        fit_options_from(options)
    }
}

/// Assemble the fit contraction options from the shared contraction options.
fn fit_options_from(options: &ContractionOptions) -> FitContractionOptions {
    let mut fit_options =
        FitContractionOptions::new(options.nfullsweeps).with_factorize_alg(options.factorize_alg);
    fit_options.randomized = options.randomized;
    fit_options.rsvd_seed = options.rsvd_seed;
    if let Some(max_bond_dim) = options.max_bond_dim {
        fit_options = fit_options.with_max_bond_dim(max_bond_dim);
    }
    if let Some(policy) = options.svd_policy {
        fit_options = fit_options.with_svd_policy(policy);
    }
    if let Some(qr_rtol) = options.qr_rtol {
        fit_options = fit_options.with_qr_rtol(qr_rtol);
    }
    if let Some(tol) = options.convergence_tol {
        fit_options = fit_options.with_convergence_tol(tol);
    }
    if let Some(start) = options.initial_max_bond_dim {
        fit_options = fit_options.with_initial_max_bond_dim(start);
    }
    fit_options.with_residual_check(options.residual_check.clone())
}

/// Contract two `IdxTensor` TreeTNs with the shared contraction options, in a
/// caller-owned execution context (issue #859 F7).
///
/// The same validation and method dispatch as [`contract`]; what differs is
/// the resource each method's numerical work runs in. Zip-up, Fit and SRC go
/// through their context-scoped twins (`contract_zipup_with_in`,
/// `contract_fit_in`, `contract_src_with_rng_in`); the Naive dense reference
/// also runs in `context` (its dense product, the pairwise product and the
/// decomposition's factorizations go through the session leaves).
///
/// # Arguments
/// * `tn_a` - The first TreeTN
/// * `tn_b` - The second TreeTN
/// * `center` - The center node name towards which to contract
/// * `options` - Contraction options (method, cap, policy, sweeps)
/// * `context` - The caller-owned execution context the numerics run in
///
/// # Returns
/// The contracted TreeTN.
///
/// # Errors
///
/// Returns [`TreeTNOperationError`] when the options are invalid (the shared
/// truncation, SRC and residual-check validation), when an operand does not validate against
/// `context`, when the selected method's context-scoped twin refuses a
/// contraction or factorization, or for the Naive method, which has no
/// caller-owned route.
/// Returns [`TreeTNOperationError::SrcErrorAboveLimit`] when the SRC error is above
/// the limit of [`SrcOptions::error_check`], and
/// [`TreeTNOperationError::FitResidualCheckFailed`] when a Fit's
/// [`ContractionOptions::residual_check`] probe reaches its `tol`.
pub fn contract_in<V>(
    tn_a: &TreeTN<tensor4all_core::IdxTensor, V>,
    tn_b: &TreeTN<tensor4all_core::IdxTensor, V>,
    center: &V,
    options: ContractionOptions,
    context: &tensor4all_tensorbackend::ExecutionContext,
) -> std::result::Result<TreeTN<tensor4all_core::IdxTensor, V>, TreeTNOperationError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    <tensor4all_core::DynIndex as IndexLike>::Id:
        Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
{
    validate_contract_options(&options)?;
    if options.factorize_alg == FactorizeAlg::RSVD {
        let mut rng = ChaCha8Rng::seed_from_u64(options.rsvd_seed);
        return contract_with_rng_in(tn_a, tn_b, center, options, &mut rng, context);
    }

    tn_a.validate_context(context)?;
    tn_b.validate_context(context)?;

    match options.method {
        ContractionMethod::Zipup => {
            let leaves = SessionLeaves(context.clone());
            tn_a.contract_zipup_controlled_with(
                tn_b,
                center,
                CanonicalForm::Unitary,
                options.svd_policy,
                options.max_bond_dim,
                options.max_block_entries,
                ContractionTopology::PruneScalarSubtrees,
                &IdentityNodes::new(),
                &leaves,
                &GlobalZipupCenterOps,
                zipup_control::Complete,
            )
            .map_err(TreeTNOperationError::from)
        }
        ContractionMethod::Fit => {
            super::fit::contract_fit_in(tn_a, tn_b, center, fit_options_from(&options), context)
        }
        ContractionMethod::Src => {
            let mut rng = ChaCha8Rng::seed_from_u64(options.src_options.seed);
            contract_src_with_rng_in(tn_a, tn_b, center, options, &mut rng, context)
        }
        ContractionMethod::Naive => {
            validate_naive_dense_reference_limit(tn_a, tn_b, &options)?;
            contract_naive_to_treetn_with_leaves(
                tn_a,
                tn_b,
                center,
                options.max_bond_dim,
                options.svd_policy,
                options.qr_rtol,
                &SessionLeaves(context.clone()),
            )
        }
    }
}
/// Contract two `IdxTensor` [`TreeTN`]s on a caller-owned explicit
/// [`Session`](tensor4all_tensorbackend::explicit::Session).
///
/// Mirrors [`contract`] while routing every contraction, conjugation,
/// canonicalization, factorization, and convergence norm evaluation through
/// `session`, so no stage enters the process-global execution backend.
///
/// Supports [`ContractionMethod::Zipup`] and [`ContractionMethod::Fit`]
/// (including [`FactorizeAlg::RSVD`]). [`ContractionMethod::Src`] supports
/// chains and rooted trees with untracked dense host tensors.
///
/// # Arguments
///
/// * `tn_a` - First TreeTN operand.
/// * `tn_b` - Second TreeTN operand with matching topology.
/// * `center` - Existing node used as the contraction and truncation center.
/// * `options` - Contraction method, truncation policy, and solver options.
/// * `session` - Caller-owned explicit execution session.
///
/// # Errors
///
/// Returns [`TreeTNOperationError::InvalidConfiguration`] for
/// [`ContractionMethod::Naive`]. Propagates option validation and errors in
/// topology, operand admission, contraction, or factorization on `session`.
/// Returns [`TreeTNOperationError::SrcErrorAboveLimit`] when the SRC error is above
/// the limit of [`SrcOptions::error_check`], and
/// [`TreeTNOperationError::FitResidualCheckFailed`] when a Fit's
/// [`ContractionOptions::residual_check`] probe reaches its `tol`.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
/// use tensor4all_treetn::contraction::{contract_on_session, ContractionOptions};
/// use tensor4all_treetn::TreeTN;
///
/// let shared = DynIndex::new_dyn(2);
/// let out_a = DynIndex::new_dyn(2);
/// let out_b = DynIndex::new_dyn(2);
/// let a = TreeTN::from_tensors(
///     vec![IdxTensor::from_dense(vec![out_a.clone(), shared.clone()], vec![1.0_f64, 2.0, 3.0, 4.0])?],
///     vec![0usize],
/// )?;
/// let b = TreeTN::from_tensors(
///     vec![IdxTensor::from_dense(vec![shared, out_b.clone()], vec![1.0_f64, 0.0, 0.0, 1.0])?],
///     vec![0usize],
/// )?;
/// let mut backend = CpuBackend::with_threads(1)?;
/// let mut session = Session::new(backend.engine_mut());
/// let res = contract_on_session(&a, &b, &0, ContractionOptions::zipup(), &mut session)?;
/// assert_eq!(res.to_dense()?.to_vec::<f64>()?, vec![1.0, 2.0, 3.0, 4.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn contract_on_session<V>(
    tn_a: &TreeTN<tensor4all_core::IdxTensor, V>,
    tn_b: &TreeTN<tensor4all_core::IdxTensor, V>,
    center: &V,
    options: ContractionOptions,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
) -> std::result::Result<TreeTN<tensor4all_core::IdxTensor, V>, TreeTNOperationError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    validate_contract_options(&options)?;
    if options.factorize_alg == FactorizeAlg::RSVD {
        let mut rng = ChaCha8Rng::seed_from_u64(options.rsvd_seed);
        return randomized::contract_with_rng_on_session(
            tn_a, tn_b, center, options, &mut rng, session,
        );
    }

    match options.method {
        ContractionMethod::Zipup => tn_a
            .contract_zipup_on_session(
                tn_b,
                center,
                CanonicalForm::Unitary,
                options.svd_policy,
                options.max_bond_dim,
                options.max_block_entries,
                ContractionTopology::PruneScalarSubtrees,
                &IdentityNodes::new(),
                session,
            )
            .map_err(TreeTNOperationError::from),
        ContractionMethod::Fit => super::fit::contract_fit_on_session(
            tn_a,
            tn_b,
            center,
            fit_options_from(&options),
            session,
        ),
        ContractionMethod::Src => {
            contract_src_sum_on_session(&[tn_a], tn_b, center, &options, session)
        }
        ContractionMethod::Naive => Err(TreeTNOperationError::invalid_configuration(anyhow::anyhow!(
            "contract_on_session does not support ContractionMethod::Naive; use ContractionMethod::Zipup or ContractionMethod::Fit"
        ))),
    }
}

/// Compress `sum_p X_p A` for the `states` `X_p` and one `operator` `A` with SRC.
///
/// The caller has checked that `options` select SRC and that all states have
/// the same topology and site indices.
pub(crate) fn contract_src_sum_on_session<V>(
    states: &[&TreeTN<tensor4all_core::IdxTensor, V>],
    operator: &TreeTN<tensor4all_core::IdxTensor, V>,
    center: &V,
    options: &ContractionOptions,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
) -> std::result::Result<TreeTN<tensor4all_core::IdxTensor, V>, TreeTNOperationError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    validate_contract_options(options)?;
    let rank = options
        .max_bond_dim
        .or(options.src_options.max_rank)
        .ok_or_else(|| anyhow::anyhow!("contract: SRC requires a finite output rank"))?;
    src_tree::contract_terms_using(
        states,
        operator,
        center,
        options.svd_policy,
        rank,
        &options.src_options,
        ChaCha8Rng::seed_from_u64(options.src_options.seed),
        &SessionViewLeaves::new(session),
    )
    .map_err(TreeTNOperationError::from)
}

/// Fit `tn_a` times `tn_b` and also return `<C | A B>` for the fitted `C`.
///
/// See [`super::fit::contract_fit_on_session_with_identity_nodes_and_overlap`].
pub(crate) fn contract_fit_on_session_with_identity_nodes_and_overlap<V>(
    tn_a: &TreeTN<tensor4all_core::IdxTensor, V>,
    tn_b: &TreeTN<tensor4all_core::IdxTensor, V>,
    center: &V,
    options: ContractionOptions,
    identity_nodes: &IdentityNodes<tensor4all_core::DynIndex, V>,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
) -> std::result::Result<
    (
        TreeTN<tensor4all_core::IdxTensor, V>,
        tensor4all_core::AnyScalar,
    ),
    TreeTNOperationError,
>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    validate_contract_options(&options)?;
    if options.method != ContractionMethod::Fit {
        return Err(TreeTNOperationError::invalid_configuration(
            anyhow::anyhow!(
                "contract_fit_on_session_with_identity_nodes_and_overlap requires ContractionMethod::Fit"
            ),
        ));
    }
    super::fit::contract_fit_on_session_with_identity_nodes_and_overlap(
        tn_a,
        tn_b,
        center,
        fit_options_from(&options),
        identity_nodes,
        session,
    )
}

pub(crate) fn contract_fit_on_session_with_identity_nodes<V>(
    tn_a: &TreeTN<tensor4all_core::IdxTensor, V>,
    tn_b: &TreeTN<tensor4all_core::IdxTensor, V>,
    center: &V,
    options: ContractionOptions,
    identity_nodes: &IdentityNodes<tensor4all_core::DynIndex, V>,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
) -> std::result::Result<TreeTN<tensor4all_core::IdxTensor, V>, TreeTNOperationError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    validate_contract_options(&options)?;
    if options.method != ContractionMethod::Fit {
        return Err(TreeTNOperationError::invalid_configuration(
            anyhow::anyhow!(
                "contract_fit_on_session_with_identity_nodes requires ContractionMethod::Fit"
            ),
        ));
    }
    super::fit::contract_fit_on_session_with_identity_nodes(
        tn_a,
        tn_b,
        center,
        fit_options_from(&options),
        identity_nodes,
        session,
    )
}

/// Contract two TreeTNs using the specified method.
///
/// This is the main entry point for TreeTN contraction. It dispatches to the
/// appropriate algorithm based on the options.
/// # Errors
///
/// Returns [`TreeTNOperationError`] when `options` fails validation (for example a zero bond cap
/// or an invalid SRC configuration), or when the selected method's context
/// validation, contraction, or factorization fails. With
/// [`SrcOptions::error_check`] set, returns
/// [`TreeTNOperationError::SrcErrorAboveLimit`] when the SRC error is above its
/// limit. With [`ContractionMethod::Fit`] and a
/// [`ContractionOptions::residual_check`] probe whose estimate reaches its
/// `tol`, returns [`TreeTNOperationError::FitResidualCheckFailed`].
/// With an exact zip-up and [`ContractionOptions::max_block_entries`] set,
/// returns [`TreeTNOperationError::ZipupBlockEntriesLimitExceeded`] before
/// allocating a block that exceeds the limit, or
/// [`TreeTNOperationError::ZipupBlockEntriesOverflow`] if its entry count
/// overflows `usize`.
///
pub fn contract<T, V>(
    tn_a: &TreeTN<T, V>,
    tn_b: &TreeTN<T, V>,
    center: &V,
    options: ContractionOptions,
) -> std::result::Result<TreeTN<T, V>, TreeTNOperationError>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    validate_contract_options(&options)?;
    if options.factorize_alg == FactorizeAlg::RSVD {
        let mut rng = ChaCha8Rng::seed_from_u64(options.rsvd_seed);
        return contract_with_rng(tn_a, tn_b, center, options, &mut rng);
    }

    match options.method {
        ContractionMethod::Zipup => tn_a
            .contract_zipup_controlled(
                tn_b,
                center,
                CanonicalForm::Unitary,
                options.svd_policy,
                options.max_bond_dim,
                options.max_block_entries,
                ContractionTopology::PruneScalarSubtrees,
                &IdentityNodes::new(),
                &GlobalLeaves,
                zipup_control::Complete,
            )
            .map_err(TreeTNOperationError::from),
        ContractionMethod::Fit => {
            super::fit::contract_fit(tn_a, tn_b, center, fit_options_from(&options))
        }
        ContractionMethod::Naive => {
            validate_naive_dense_reference_limit(tn_a, tn_b, &options)?;
            contract_naive_to_treetn(
                tn_a,
                tn_b,
                center,
                options.max_bond_dim,
                options.svd_policy,
                options.qr_rtol,
            )
        }
        ContractionMethod::Src => {
            let mut rng = ChaCha8Rng::seed_from_u64(options.src_options.seed);
            // Legacy CPU-global compatibility boundary: host tensors built
            // through the global default validate against this exact context.
            // CUDA-resident inputs fail validation with a typed error. Without
            // `tensor4all-core/global-defaults` there is no such context and
            // the arm refuses before any RNG draw; use `contract_in`.
            let context = ExecutionContext::Cpu(
                default_cpu_execution_context()
                    .map_err(anyhow::Error::new)
                    .context("contract: the SRC method needs an execution context")?,
            );
            contract_src_with_rng_impl(tn_a, tn_b, center, &options, &mut rng, &context)
        }
    }
}

/// Contract two TreeTNs with SRC using a caller-owned random number generator.
///
/// This is the low-level counterpart of [`contract`]. It consumes
/// probe randomness directly from `rng`; [`SrcOptions::seed`] is ignored.
///
/// # Errors
///
/// Returns an error when `options` does not select [`ContractionMethod::Src`],
/// an SRC rank or tolerance is invalid, the network topologies are incompatible,
/// or probe generation, tensor contraction, or factorization fails.
/// Returns [`TreeTNOperationError::SrcErrorAboveLimit`] when the SRC error is above
/// the limit of [`SrcOptions::error_check`].
///
/// # Examples
///
/// ```
/// use rand::SeedableRng;
/// use rand_chacha::ChaCha8Rng;
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_treetn::{
///     contraction::{contract_src_with_rng, ContractionOptions, SrcOptions},
///     TreeTN,
/// };
///
/// let shared = DynIndex::new_dyn(2);
/// let output_a = DynIndex::new_dyn(2);
/// let output_b = DynIndex::new_dyn(2);
/// let tensor_a = IdxTensor::from_dense(
///     vec![shared.clone(), output_a],
///     vec![1.0, 0.0, 0.0, 1.0],
/// )?;
/// let tensor_b = IdxTensor::from_dense(
///     vec![shared, output_b],
///     vec![2.0, 0.0, 0.0, 3.0],
/// )?;
/// let tn_a = TreeTN::from_tensors(vec![tensor_a], vec![0])?;
/// let tn_b = TreeTN::from_tensors(vec![tensor_b], vec![0])?;
/// let options = ContractionOptions::src()
///     .with_max_bond_dim(1)
///     .with_src_options(SrcOptions::fixed());
/// let mut rng = ChaCha8Rng::seed_from_u64(7);
/// let result = contract_src_with_rng(&tn_a, &tn_b, &0, options, &mut rng)?;
/// assert_eq!(result.node_count(), 1);
/// # Ok::<(), anyhow::Error>(())
/// ```
pub fn contract_src_with_rng<T, V, R>(
    tn_a: &TreeTN<T, V>,
    tn_b: &TreeTN<T, V>,
    center: &V,
    options: ContractionOptions,
    rng: &mut R,
) -> std::result::Result<TreeTN<T, V>, TreeTNOperationError>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    R: Rng + ?Sized,
{
    if options.method != ContractionMethod::Src {
        return Err(TreeTNOperationError::invalid_configuration(
            anyhow::anyhow!("contract_src_with_rng requires ContractionMethod::Src"),
        ));
    }
    validate_svd_truncation_options(options.max_bond_dim, options.svd_policy)
        .context("contract_src_with_rng: invalid contraction options")?;
    validate_svd_truncation_options(options.initial_max_bond_dim, None)
        .context("contract_src_with_rng: invalid initial_max_bond_dim")?;
    options
        .src_options
        .validate(options.max_bond_dim)
        .context("contract_src_with_rng: invalid SRC options")?;
    // Legacy CPU-global compatibility boundary (see `contract` Src arm).
    let context = ExecutionContext::Cpu(
        default_cpu_execution_context()
            .map_err(anyhow::Error::new)
            .context("contract_src_with_rng: the SRC method needs an execution context")?,
    );
    contract_src_with_rng_impl(tn_a, tn_b, center, &options, rng, &context)
}

/// Contract two TreeTNs with SRC in a caller-owned execution context.
///
/// This is the context-scoped counterpart of [`contract_src_with_rng`]: both
/// input trees, every probe/cap tensor, all intermediates, and the result
/// belong to `context`, with only bounded decision payloads crossing the
/// explicit readback boundary on CUDA. Mixed host/CUDA inputs and foreign
/// CUDA contexts fail validation before RNG advancement or contraction.
///
/// # Arguments
/// * `tn_a`, `tn_b` - Input trees, both belonging to `context`.
/// * `center` - Canonical center of the result.
/// * `options` - Contraction options selecting [`ContractionMethod::Src`].
/// * `rng` - Caller-owned RNG consumed for probe randomness.
/// * `context` - Caller-owned execution context owning inputs and results.
///
/// # Examples
///
/// ```
/// use std::sync::Arc;
/// use rand::SeedableRng;
/// use rand_chacha::ChaCha8Rng;
/// use tensor4all_core::{DynIndex, ExecutionContext, TensorConstructionLike};
/// use tensor4all_core::IdxTensor;
/// use tensor4all_tensorbackend::CpuExecutionContext;
/// use tensor4all_treetn::{
///     contraction::{contract_src_with_rng_in, ContractionOptions, SrcOptions},
///     TreeTN,
/// };
/// use tensor4all_tensorbackend::CpuBackend;
///
/// let context = ExecutionContext::Cpu(Arc::new(
///     CpuExecutionContext::from_backend(CpuBackend::new()),
/// ));
/// let shared = DynIndex::new_dyn(2);
/// let output_a = DynIndex::new_dyn(2);
/// let output_b = DynIndex::new_dyn(2);
/// let tensor_a = <IdxTensor as TensorConstructionLike>::from_dense_in(
///     &context,
///     vec![shared.clone(), output_a],
///     vec![1.0, 0.0, 0.0, 1.0],
/// )?;
/// let tensor_b = <IdxTensor as TensorConstructionLike>::from_dense_in(
///     &context,
///     vec![shared, output_b],
///     vec![2.0, 0.0, 0.0, 3.0],
/// )?;
/// let tn_a = TreeTN::from_tensors(vec![tensor_a], vec![0])?;
/// let tn_b = TreeTN::from_tensors(vec![tensor_b], vec![0])?;
/// let options = ContractionOptions::src()
///     .with_max_bond_dim(1)
///     .with_src_options(SrcOptions::fixed());
/// let mut rng = ChaCha8Rng::seed_from_u64(7);
/// let result = contract_src_with_rng_in(&tn_a, &tn_b, &0, options, &mut rng, &context)?;
/// assert_eq!(result.node_count(), 1);
/// # Ok::<(), anyhow::Error>(())
/// ```
///
/// # Errors
/// Returns [`TreeTNOperationError`] when `options` does not select [`ContractionMethod::Src`],
/// an option is invalid, the networks have incompatible topologies, either input
/// fails context validation (missing tensor or foreign placement), or probe
/// generation, contraction, or factorization fails.
/// Returns [`TreeTNOperationError::SrcErrorAboveLimit`] when the SRC error is above
/// the limit of [`SrcOptions::error_check`].
pub fn contract_src_with_rng_in<T, V, R>(
    tn_a: &TreeTN<T, V>,
    tn_b: &TreeTN<T, V>,
    center: &V,
    options: ContractionOptions,
    rng: &mut R,
    context: &ExecutionContext,
) -> std::result::Result<TreeTN<T, V>, TreeTNOperationError>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    R: Rng + ?Sized,
{
    if options.method != ContractionMethod::Src {
        return Err(TreeTNOperationError::invalid_configuration(
            anyhow::anyhow!("contract_src_with_rng_in requires ContractionMethod::Src"),
        ));
    }
    validate_svd_truncation_options(options.max_bond_dim, options.svd_policy)
        .context("contract_src_with_rng_in: invalid contraction options")?;
    validate_svd_truncation_options(options.initial_max_bond_dim, None)
        .context("contract_src_with_rng_in: invalid initial_max_bond_dim")?;
    options
        .src_options
        .validate(options.max_bond_dim)
        .context("contract_src_with_rng_in: invalid SRC options")?;
    contract_src_with_rng_impl(tn_a, tn_b, center, &options, rng, context)
}

fn contract_src_with_rng_impl<T, V, R>(
    tn_a: &TreeTN<T, V>,
    tn_b: &TreeTN<T, V>,
    center: &V,
    options: &ContractionOptions,
    rng: R,
    context: &ExecutionContext,
) -> std::result::Result<TreeTN<T, V>, TreeTNOperationError>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    R: Rng,
{
    // Validate both complete input trees against the caller-owned context
    // before RNG advancement or contraction: mixed host/CUDA inputs and
    // foreign CUDA contexts fail here with the offending node identified.
    tn_a.validate_context(context).map_err(|error| {
        // A rejected context can be an unsupported runtime rather than a graph
        // problem, so this stays in the catch-all with its cause.
        TreeTNOperationError::from(
            anyhow::Error::new(error).context("contract_src: input A validation failed"),
        )
    })?;
    tn_b.validate_context(context).map_err(|error| {
        // A rejected context can be an unsupported runtime rather than a graph
        // problem, so this stays in the catch-all with its cause.
        TreeTNOperationError::from(
            anyhow::Error::new(error).context("contract_src: input B validation failed"),
        )
    })?;
    let output_rank = options
        .max_bond_dim
        .or(options.src_options.max_rank)
        .ok_or_else(|| anyhow::anyhow!("contract: SRC requires a finite output rank"))?;
    src_tree::contract(
        tn_a,
        tn_b,
        center,
        options.svd_policy,
        output_rank,
        &options.src_options,
        rng,
        context,
    )
    .map_err(TreeTNOperationError::from)
}

/// Contract two TreeTNs using naive contraction, then decompose back to TreeTN.
///
/// This method:
/// 1. Contracts both networks to full tensors
/// 2. Contracts the tensors along common (site) indices
/// 3. Decomposes the result back to a TreeTN using the original topology
///
/// The decomposition is an SVD, so `max_bond_dim` and `svd_policy` bound and
/// truncate the resulting bond dimensions. `qr_rtol` is QR-specific and is
/// rejected instead of silently ignored; `ContractionMethod::Fit` with
/// [`FactorizeAlg::QR`](tensor4all_core::FactorizeAlg::QR) is the QR-based
/// decomposition path.
///
/// This is O(exp(n)) in memory and is primarily useful for debugging and testing.
#[allow(clippy::too_many_arguments)]
/// # Errors
///
/// Returns [`TreeTNOperationError`] when `qr_rtol` is set, when `max_bond_dim` or `svd_policy`
/// fail validation, when the naive dense contraction fails, or when decomposing
/// the contracted tensor back to a [`TreeTN`] fails.
///
pub fn contract_naive_to_treetn<T, V>(
    tn_a: &TreeTN<T, V>,
    tn_b: &TreeTN<T, V>,
    center: &V,
    max_bond_dim: Option<usize>,
    svd_policy: Option<SvdTruncationPolicy>,
    qr_rtol: Option<f64>,
) -> std::result::Result<TreeTN<T, V>, TreeTNOperationError>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    contract_naive_to_treetn_with_leaves(
        tn_a,
        tn_b,
        center,
        max_bond_dim,
        svd_policy,
        qr_rtol,
        &GlobalLeaves,
    )
}

/// The same dense-reference contraction-to-TreeTN with an explicit leaf
/// strategy (issue #859 F7; used by the caller-owned `contract_in` Naive
/// branch).
pub(crate) fn contract_naive_to_treetn_with_leaves<T, V>(
    tn_a: &TreeTN<T, V>,
    tn_b: &TreeTN<T, V>,
    center: &V,
    max_bond_dim: Option<usize>,
    svd_policy: Option<SvdTruncationPolicy>,
    qr_rtol: Option<f64>,
    leaves: &dyn LeafOps<T>,
) -> std::result::Result<TreeTN<T, V>, TreeTNOperationError>
where
    T: TensorLike + tensor4all_core::TensorFactorizationLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    // Validate the truncation request before any dense work, so the scalar and
    // single-node shortcuts below cannot accept invalid options either.
    if qr_rtol.is_some() {
        return Err(anyhow::anyhow!(
            "contract_naive_to_treetn decomposes with SVD and does not accept qr_rtol; \
             use ContractionMethod::Fit with FactorizeAlg::QR for QR-based truncation"
        )
        .into());
    }
    let mut factorize_options = FactorizeOptions::svd();
    if let Some(max_bond_dim) = max_bond_dim {
        factorize_options = factorize_options.with_max_bond_dim(max_bond_dim);
    }
    if let Some(policy) = svd_policy {
        factorize_options = factorize_options.with_svd_policy(policy);
    }
    factorize_options
        .validate()
        .context("contract_naive_to_treetn: invalid truncation options")?;

    // 1. Contract to full tensor using the shared dense-reference path
    let contracted_tensor = tn_a.contract_naive_with_leaves(tn_b, leaves)?;

    // Handle rank-0 (scalar) result: wrap directly in a single-node TreeTN
    if contracted_tensor.external_indices().is_empty() {
        let mut tn = TreeTN::<T, V>::new();
        tn.add_tensor(center.clone(), contracted_tensor)?;
        tn.set_canonical_region([center.clone()])?;
        return Ok(tn);
    }

    // 2. Build topology from tn_a's structure and decompose
    use super::decompose::factorize_tensor_to_treetn_with_leaves;

    // Build topology using full indices (not positions).
    // Consider site indices from BOTH tn_a and tn_b, since the contracted result
    // may contain indices from either network (non-contracted ones remain).
    let mut nodes: std::collections::HashMap<V, Vec<T::Index>> = std::collections::HashMap::new();
    let contracted_indices = contracted_tensor.external_indices();
    let contracted_index_set: FxHashSet<_> = contracted_indices.iter().cloned().collect();

    // Collect node names in sorted order for deterministic assignment
    let mut node_names: Vec<_> = tn_a.node_names();
    node_names.sort();

    for node_name in &node_names {
        let mut indices: Vec<T::Index> = Vec::new();

        // Collect remaining site indices from tn_a at this node
        if let Some(site_space_a) = tn_a.site_index_network.site_space(node_name) {
            for site_idx in site_space_a {
                if contracted_index_set.contains(site_idx) {
                    indices.push(site_idx.clone());
                }
            }
        }

        // Also collect remaining site indices from tn_b at the same node
        if let Some(site_space_b) = tn_b.site_index_network.site_space(node_name) {
            for site_idx in site_space_b {
                if contracted_index_set.contains(site_idx) && !indices.contains(site_idx) {
                    indices.push(site_idx.clone());
                }
            }
        }

        nodes.insert(node_name.clone(), indices);
    }

    // Get edges from the graph
    let edges: Vec<(V, V)> = tn_a
        .graph
        .graph()
        .edge_indices()
        .filter_map(|e| {
            let (src, dst) = tn_a.graph.graph().edge_endpoints(e)?;
            let src_name = tn_a.graph.node_name(src)?;
            let dst_name = tn_a.graph.node_name(dst)?;
            Some((src_name.clone(), dst_name.clone()))
        })
        .collect();

    let topology = super::decompose::TreeTopology::new(nodes, edges);

    // 3. Decompose back to TreeTN, honoring the caller's truncation options.
    let result = factorize_tensor_to_treetn_with_leaves(
        &contracted_tensor,
        &topology,
        factorize_options,
        center,
        leaves,
    )?;

    Ok(result)
}

impl<V> TreeTN<tensor4all_core::IdxTensor, V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    // INVARIANT: mirrors `contract_zipup_impl` with `&mut Session<'_>` so
    // session-scoped callers reuse the exact zip-up schedule without global backend entry.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn contract_zipup_on_session(
        &self,
        other: &Self,
        center: &V,
        form: CanonicalForm,
        svd_policy: Option<SvdTruncationPolicy>,
        max_bond_dim: Option<usize>,
        max_block_entries: Option<usize>,
        topology_mode: ContractionTopology,
        identity_nodes: &IdentityNodes<tensor4all_core::DynIndex, V>,
        session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    ) -> Result<Self> {
        let leaves = SessionViewLeaves::new(session);
        self.contract_zipup_controlled_with(
            other,
            center,
            form,
            svd_policy,
            max_bond_dim,
            max_block_entries,
            topology_mode,
            identity_nodes,
            &leaves,
            &leaves,
            zipup_control::Complete,
        )
    }
}

#[cfg(test)]
mod tests;
