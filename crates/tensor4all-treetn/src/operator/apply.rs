//! Apply LinearOperator to TreeTN state.
//!
//! This module provides the `apply_linear_operator` function for computing `A|x⟩`
//! where A is a LinearOperator (MPO with index mappings) and |x⟩ is a TreeTN state.
//!
//! # Algorithm
//!
//! The application works as follows:
//! 1. **Partial Site Handling**: If the operator only covers some nodes of the state,
//!    use `compose_exclusive_linear_operators` to fill gaps with identity operators.
//! 2. **Index Transformation**: Replace state's site indices with operator's input indices.
//! 3. **Application**: Apply the operator using ZipUp, Fit, SRC, or local exact naive
//!    apply depending on options. Zip-up passes the filled-in identity nodes through
//!    instead of contracting and factorizing them: it emits each such node's state
//!    tensor with the operator's output site indices, so the nodes the operator does
//!    not act on keep their tensors and bond dimensions unchanged (issue #1186).
//! 4. **Output Transformation**: Replace operator's output indices with true output indices.
//!
//! # Example
//!
//! ```
//! use std::collections::HashMap;
//!
//! use tensor4all_core::{DynIndex, IdxTensor, TensorLike};
//! use tensor4all_treetn::{apply_linear_operator, ApplyOptions, IndexMapping, LinearOperator, TreeTN};
//!
//! # fn main() -> anyhow::Result<()> {
//! let site = DynIndex::new_dyn(2);
//! let state_tensor = IdxTensor::from_dense(vec![site.clone()], vec![1.0, 2.0])?;
//! let state = TreeTN::<IdxTensor, usize>::from_tensors(vec![state_tensor], vec![0])?;
//!
//! let input_internal = DynIndex::new_dyn(2);
//! let output_internal = DynIndex::new_dyn(2);
//! let mpo_tensor = IdxTensor::from_dense(
//!     vec![input_internal.clone(), output_internal.clone()],
//!     vec![1.0, 0.0, 0.0, 1.0],
//! )?;
//! let mpo = TreeTN::<IdxTensor, usize>::from_tensors(vec![mpo_tensor], vec![0])?;
//!
//! let mut input_mapping = HashMap::new();
//! input_mapping.insert(
//!     0usize,
//!     IndexMapping {
//!         true_index: site.clone(),
//!         internal_index: input_internal,
//!     },
//! );
//! let mut output_mapping = HashMap::new();
//! output_mapping.insert(
//!     0usize,
//!     IndexMapping {
//!         true_index: site.clone(),
//!         internal_index: output_internal,
//!     },
//! );
//!
//! let operator = LinearOperator::new(mpo, input_mapping, output_mapping)?;
//! let result = apply_linear_operator(&operator, &state, ApplyOptions::default())?;
//! assert_eq!(result.node_count(), 1);
//!
//! // Applying identity preserves the state
//! let result_dense = result.to_dense()?;
//! let state_dense = state.to_dense()?;
//! assert!(result_dense.distance(&state_dense).unwrap() < 1e-12);
//! # Ok(())
//! # }
//! ```

use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use std::sync::Arc;

use anyhow::{Context, Result};

use tensor4all_core::{
    AnyScalar, DynIndex, IdxTensor, IndexLike, SvdTruncationPolicy, TensorErrorType, TensorIndex,
    TensorLike,
};

use super::index_mapping::IndexMapping;
use super::linear_operator::LinearOperator;
use super::mapping_check::check_operator_inputs;
use super::Operator;
use crate::error::TreeTNOperationError;
use crate::error::{
    format_anyhow_error, LinearOperatorIndexApplyError, LinearOperatorIndexBindingError,
    LinearOperatorTaggedApplyError,
};
#[cfg(test)]
use crate::operator::compose::compose_exclusive_linear_operators;
use crate::operator::compose::{
    any_complex_operator, compose_exclusive_linear_operators_unchecked_with,
    compose_exclusive_linear_operators_with, ComposeOps, GlobalComposeOps, SessionComposeOps,
};
use crate::treetn::contraction::{
    contract, contract_local_exact, ContractionMethod, ContractionOptions, ContractionTopology,
    IdentityNodes, SrcOptions,
};
use crate::treetn::TreeTN;

/// Options for [`apply_linear_operator`].
///
/// Controls the apply algorithm, truncation parameters, and
/// iterative sweep settings.
///
/// [`ApplyOptions::naive`] uses a dedicated local exact apply path: it contracts
/// each state tensor with the corresponding operator tensor and fuses each
/// state/operator link pair into one product link. It does not materialize the
/// full state or operator tensor. Truncation fields such as `max_bond_dim`,
/// `svd_policy`, and `qr_rtol` are ignored by the naive path.
/// No orthogonal gauge is established: the result has no canonical region or
/// form. Canonicalize it explicitly when a certified center is needed.
///
/// # Defaults
///
/// - `method`: [`ContractionMethod::Zipup`] (single-sweep, no iteration)
/// - `max_bond_dim`: `None` (no rank limit)
/// - `initial_max_bond_dim`: `None` (Fit starts from a zip-up capped by `max_bond_dim`)
/// - `svd_policy`: `None` (uses the SVD global default policy)
/// - `qr_rtol`: `None` (uses the QR global default tolerance)
/// - `nfullsweeps`: `1` (only used by Fit method)
/// - `convergence_tol`: `None` (only used by Fit method)
/// - `src_options`: [`SrcOptions::default`] (only used by SRC method)
/// - `center`: `None` (the smaller-named chain endpoint on a chain, otherwise the smallest node name)
///
/// # Examples
///
/// ```
/// use tensor4all_treetn::ApplyOptions;
/// use tensor4all_core::SvdTruncationPolicy;
///
/// // Default: Zipup with no truncation
/// let opts = ApplyOptions::<String>::default();
/// assert_eq!(opts.max_bond_dim, None);
/// assert_eq!(opts.center, None);
///
/// // Zipup with rank and tolerance limits
/// let opts = ApplyOptions::<String>::zipup()
///     .with_max_bond_dim(50)
///     .with_svd_policy(SvdTruncationPolicy::new(1e-8));
/// assert_eq!(opts.max_bond_dim, Some(50));
/// assert_eq!(opts.svd_policy, Some(SvdTruncationPolicy::new(1e-8)));
///
/// // Fit method with sweep control
/// let opts = ApplyOptions::<String>::fit()
///     .with_nfullsweeps(3)
///     .with_max_bond_dim(20);
/// assert_eq!(opts.nfullsweeps, 3);
///
/// // Local exact naive apply: no truncation and no full dense tensor.
/// let opts = ApplyOptions::<String>::naive();
/// assert_eq!(opts.max_bond_dim, None);
///
/// // Pin the contraction centre explicitly; the node names are caller-chosen.
/// let opts = ApplyOptions {
///     center: Some("hub".to_string()),
///     ..ApplyOptions::zipup()
/// };
/// assert_eq!(opts.center.as_deref(), Some("hub"));
/// ```
#[derive(Debug, Clone)]
pub struct ApplyOptions<V> {
    /// Contraction method to use.
    pub method: ContractionMethod,
    /// Maximum bond dimension for truncation.
    pub max_bond_dim: Option<usize>,
    /// Fit only: bond cap of the zip-up that starts the fit.
    ///
    /// `None` starts from a zip-up capped by [`Self::max_bond_dim`]. A small
    /// value (for example 8) makes the start cheap; the two-site sweeps that
    /// follow are bounded by `max_bond_dim` and `svd_policy` only, so they can
    /// grow the bond past this cap. Ignored by the other methods. `Some(0)` is
    /// rejected by the fit.
    pub initial_max_bond_dim: Option<usize>,
    /// Explicit SVD truncation policy.
    pub svd_policy: Option<SvdTruncationPolicy>,
    /// QR-specific relative tolerance.
    pub qr_rtol: Option<f64>,
    /// Number of full sweeps for Fit method.
    ///
    /// A full sweep visits each edge twice (forward and backward) using an Euler tour.
    pub nfullsweeps: usize,
    /// Convergence tolerance for Fit method.
    pub convergence_tol: Option<f64>,
    /// SRC-specific rank, tolerance, probe, and finalization controls.
    pub src_options: SrcOptions,
    /// Node whose canonical region the contraction is centred on.
    ///
    /// `None` keeps the default centre: the smaller-named
    /// chain endpoint on a chain, otherwise the smallest node name. Set it to an
    /// interior node (for example the one with the largest bonds) to keep the
    /// result canonical there and to start zip-up from that side. Naive local
    /// apply only validates the center and returns an uncertified gauge; it
    /// does not factorize tensors. A centre that is not a node of the state is
    /// rejected before any contraction work.
    pub center: Option<V>,
}

impl<V> Default for ApplyOptions<V> {
    fn default() -> Self {
        Self {
            method: ContractionMethod::Zipup,
            max_bond_dim: None,
            initial_max_bond_dim: None,
            svd_policy: None,
            qr_rtol: None,
            nfullsweeps: 1,
            convergence_tol: None,
            src_options: SrcOptions::default(),
            center: None,
        }
    }
}

impl<V> ApplyOptions<V> {
    fn into_contraction_options(self) -> ContractionOptions {
        self.contraction_options()
    }

    fn contraction_options(&self) -> ContractionOptions {
        ContractionOptions {
            method: self.method,
            max_bond_dim: self.max_bond_dim,
            initial_max_bond_dim: self.initial_max_bond_dim,
            svd_policy: self.svd_policy,
            qr_rtol: self.qr_rtol,
            nfullsweeps: self.nfullsweeps,
            convergence_tol: self.convergence_tol,
            src_options: self.src_options.clone(),
            ..ContractionOptions::default()
        }
    }

    /// Check the truncation and method settings without applying anything.
    ///
    /// These are the checks the contraction runs before tensor work: a zero
    /// `max_bond_dim` or `initial_max_bond_dim`, a negative or non-finite
    /// `svd_policy` threshold, and invalid SRC settings. The `center` is
    /// checked against a state only when the application runs.
    ///
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError::InvalidConfiguration`] naming the
    /// rejected setting.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetn::ApplyOptions;
    ///
    /// ApplyOptions::<usize>::fit().with_max_bond_dim(8).validate()?;
    /// assert!(ApplyOptions::<usize>::fit()
    ///     .with_initial_max_bond_dim(0)
    ///     .validate()
    ///     .is_err());
    /// # Ok::<(), tensor4all_treetn::TreeTNOperationError>(())
    /// ```
    pub fn validate(&self) -> std::result::Result<(), TreeTNOperationError> {
        self.contraction_options().validate()
    }

    /// Create options with ZipUp method (default).
    pub fn zipup() -> Self {
        Self::default()
    }

    /// Create options with Fit method.
    pub fn fit() -> Self {
        Self {
            method: ContractionMethod::Fit,
            ..Default::default()
        }
    }

    /// Create options with the local exact Naive apply method.
    ///
    /// For [`apply_linear_operator`], this method contracts matching state and
    /// operator site tensors locally, then fuses each state/operator bond pair
    /// into a product link. It preserves exactness without full dense
    /// materialization, but output bond dimensions can grow as products of the
    /// input state and operator bond dimensions.
    pub fn naive() -> Self {
        Self {
            method: ContractionMethod::Naive,
            ..Default::default()
        }
    }

    /// Create options for successive randomized compression (SRC).
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetn::{ApplyOptions, SrcOptions};
    /// use tensor4all_treetn::contraction::ContractionMethod;
    ///
    /// let options = ApplyOptions::<usize>::src().with_max_bond_dim(16);
    /// assert_eq!(options.method, ContractionMethod::Src);
    /// ```
    pub fn src() -> Self {
        Self {
            method: ContractionMethod::Src,
            ..Default::default()
        }
    }

    /// Set maximum bond dimension.
    pub fn with_max_bond_dim(mut self, max_bond_dim: usize) -> Self {
        self.max_bond_dim = Some(max_bond_dim);
        self
    }

    /// Set the bond cap of the zip-up that starts a Fit application.
    ///
    /// See [`Self::initial_max_bond_dim`]; the later two-site sweeps are not
    /// bound by it.
    ///
    /// # Examples
    /// ```
    /// use tensor4all_treetn::ApplyOptions;
    ///
    /// let options = ApplyOptions::<usize>::fit().with_initial_max_bond_dim(8);
    /// assert_eq!(options.initial_max_bond_dim, Some(8));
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

    /// Set the QR-specific truncation tolerance.
    pub fn with_qr_rtol(mut self, rtol: f64) -> Self {
        self.qr_rtol = Some(rtol);
        self
    }

    /// Set number of full sweeps for Fit method.
    pub fn with_nfullsweeps(mut self, nfullsweeps: usize) -> Self {
        self.nfullsweeps = nfullsweeps;
        self
    }

    /// Replace the SRC-specific options.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetn::{ApplyOptions, SrcOptions};
    ///
    /// let options = ApplyOptions::<usize>::src()
    ///     .with_max_bond_dim(16)
    ///     .with_src_options(SrcOptions::adaptive(1.0e-8, 16));
    /// assert_eq!(options.src_options.rtol, Some(1.0e-8));
    /// ```
    pub fn with_src_options(mut self, src_options: SrcOptions) -> Self {
        self.src_options = src_options;
        self
    }
}

/// Apply a LinearOperator to a TreeTN state: compute `A|x⟩`.
///
/// This function handles:
/// - Partial operators (fills gaps with identity via compose_exclusive_linear_operators)
/// - Index transformations (input/output mappings)
/// - Multiple apply algorithms (ZipUp, Fit, local exact Naive)
///
/// With [`ApplyOptions::naive`], this function uses a dedicated local exact
/// apply path instead of the generic dense [`ContractionMethod::Naive`] TreeTN
/// contraction. No full state/operator tensor is materialized; bonds may grow
/// as state/operator product links. Local contraction does not establish an
/// orthogonal gauge, so the result has no canonical region or form.
///
/// # Partial operators
///
/// A node the operator does not cover is filled in with an identity, and the
/// filled-in node contributes nothing to `A|x⟩`: it only maps the operator's
/// input site index of that node to its output index. `Zipup` therefore passes
/// such a node through (`TreeTN::contract_zipup_skipping_identity_nodes`): its
/// state tensor is emitted with the operator's output site indices and its bond
/// dimensions are the ones it came in with, with no contraction and no
/// factorization, with ordinary real-to-complex promotion when the identity is
/// complex. An identity factor adds no rank, so factorizing such a node
/// emits the bond the state already has there; the skip keeps that bond instead
/// of rebuilding it.
///
/// The pass-through fires in two cases on the general tree schedule:
///
/// - **Exact request**: `options.svd_policy` is `Some(policy)` with
///   `policy.threshold == 0.0` (so no factorization in the zip-up can drop a
///   direction) and `options.max_bond_dim` is `None`; a zero threshold under
///   either scaling qualifies. An absent policy does **not** qualify as exact:
///   it resolves to the process-wide default cutoff, which is a mutable global.
///   The same exact request also makes the zip-up factorize every node it does
///   not pass through by untruncated QR instead of SVD, on both schedules.
/// - **Untouched subtrees hanging directly on `center`**: for any `svd_policy`
///   and any `max_bond_dim`, any child of the zip-up `center` (in the
///   center-rooted orientation) whose entire subtree consists of identity gap
///   nodes is passed through. Because every node in the marked subtree is
///   emitted unchanged without factorization, the untouched region keeps its
///   input bond dimensions — including bonds a truncating zip-up would
///   otherwise have cut or capped (such as under a gap `center` or inside a
///   marked subtree with multiple bonds leaving it), while the operator's
///   region keeps its ordinary factorization (#1682). An untouched subtree
///   under a factorized non-center node still requires an exact request.
///
/// A passed-through tensor retains its input canonical certificate only when
/// the state records the unitary form and its bond points towards the requested
/// centre. If any skipped tensor lacks that certificate, the result has an empty
/// canonical region, no canonical form, and no edge orientations. Its values are
/// still exact; canonicalize the result to establish a canonical centre.
///
/// Consequently the untouched region is left at its input bond dimensions, which
/// is what "exact" means here; compress the result afterwards if that region
/// should be smaller. On a chain-shaped state, exact zip-up with spectator
/// identity nodes falls through to the general tree schedule so untouched
/// spectator subtrees pass through; truncated chain zip-up keeps the chain
/// schedule, which conditions both operands up front and shrinks at the centre
/// afterwards, and factorizes every node. The `Fit`, `Src` and `Naive` methods
/// contract every filled-in node too.
///
/// # Arguments
///
/// * `operator` - The LinearOperator to apply
/// * `state` - The input state |x⟩
/// * `options` - Options controlling the contraction algorithm
///
/// # Returns
///
/// The result `A|x⟩` as a TreeTN, or an error if application fails.
///
/// # Errors
///
/// Returns [`TreeTNOperationError::InvalidGraph`] when an operator node is not a
/// node of the state, or an input mapping's true index is not a site index of the
/// state at that mapping's node (the message names both nodes), and
/// [`TreeTNOperationError::InvalidConfiguration`] when the state holds that
/// index there with another dimension (the message names both dimensions);
/// this is checked before any index is rebound. Returns [`TreeTNOperationError`] when the state
/// is empty, or when extending/embedding the operator,
/// transforming the state's site indices, contracting the two networks, or
/// transforming the output indices fails.
/// Returns [`TreeTNOperationError::SrcErrorAboveLimit`] when the SRC error is above
/// the limit of [`SrcOptions::error_check`].
///
/// # Example
///
/// ```
/// use std::collections::HashMap;
///
/// use tensor4all_core::{DynIndex, IdxTensor, TensorLike};
/// use tensor4all_treetn::{apply_linear_operator, ApplyOptions, IndexMapping, LinearOperator, TreeTN};
///
/// # fn main() -> anyhow::Result<()> {
/// let site = DynIndex::new_dyn(2);
/// let state_tensor = IdxTensor::from_dense(vec![site.clone()], vec![1.0, 2.0])?;
/// let state = TreeTN::<IdxTensor, usize>::from_tensors(vec![state_tensor], vec![0])?;
///
/// let input_internal = DynIndex::new_dyn(2);
/// let output_internal = DynIndex::new_dyn(2);
/// let mpo_tensor = IdxTensor::from_dense(
///     vec![input_internal.clone(), output_internal.clone()],
///     vec![1.0, 0.0, 0.0, 1.0],
/// )?;
/// let mpo = TreeTN::<IdxTensor, usize>::from_tensors(vec![mpo_tensor], vec![0])?;
///
/// let mut input_mapping = HashMap::new();
/// input_mapping.insert(
///     0usize,
///     IndexMapping {
///         true_index: site.clone(),
///         internal_index: input_internal,
///     },
/// );
/// let mut output_mapping = HashMap::new();
/// output_mapping.insert(
///     0usize,
///     IndexMapping {
///         true_index: site.clone(),
///         internal_index: output_internal,
///     },
/// );
///
/// let operator = LinearOperator::new(mpo, input_mapping, output_mapping)?;
///
/// let result = apply_linear_operator(&operator, &state, ApplyOptions::default())?;
/// assert_eq!(result.node_count(), 1);
///
/// // Applying identity preserves the state
/// let result_dense = result.to_dense()?;
/// let state_dense = state.to_dense()?;
/// assert!(result_dense.distance(&state_dense).unwrap() < 1e-12);
///
/// let truncated = apply_linear_operator(
///     &operator,
///     &state,
///     ApplyOptions::zipup()
///         .with_max_bond_dim(4)
///         .with_svd_policy(tensor4all_core::SvdTruncationPolicy::new(1e-10)),
/// )?;
/// assert_eq!(truncated.node_count(), 1);
/// # Ok(())
/// # }
/// ```
pub fn apply_linear_operator<T, V>(
    operator: &LinearOperator<T, V>,
    state: &TreeTN<T, V>,
    options: ApplyOptions<V>,
) -> std::result::Result<TreeTN<T, V>, TreeTNOperationError>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq + std::fmt::Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    // Choose a center node first so that an invalid caller center is rejected
    // before any operator embedding, index transformation or contraction work.
    // An explicit center wins; otherwise use an actual chain endpoint when the
    // topology is chain-shaped (so SRC's fast chain path stays eligible),
    // falling back to the smallest node name. See
    // `TreeTN::preferred_contraction_center`'s doc comment.
    let center: V = match options.center.as_ref() {
        Some(center) => {
            if state.node_index(center).is_none() {
                return Err(TreeTNOperationError::invalid_graph(anyhow::anyhow!(
                    "apply_linear_operator: contraction center {center:?} is not a node of the state"
                )));
            }
            center.clone()
        }
        None => state.preferred_contraction_center().ok_or_else(|| {
            TreeTNOperationError::invalid_configuration(anyhow::anyhow!(
                "apply_linear_operator: empty state"
            ))
        })?,
    };

    // 1. Each input is a site index of the state at its own node.
    check_operator_inputs(
        operator.mpo().site_index_network(),
        operator.input_mappings(),
        state.site_index_network(),
    )?;

    // 2. Check if operator covers all state nodes
    let state_nodes: HashSet<V> = state.node_names().into_iter().collect();
    let op_nodes: HashSet<V> = operator.node_names();

    // Nodes the operator does not cover come back as `identity_nodes`, where the
    // extension fills in an identity on the state's site space: a zip-up has
    // nothing to do at such a node.
    let (full_operator, identity_nodes) = if op_nodes == state_nodes {
        let operator = if options.method == ContractionMethod::Naive {
            embed_full_operator_on_state_topology_for_naive(operator, state)?
        } else {
            // Operator covers all nodes - use directly
            operator.clone()
        };
        (operator, IdentityNodes::new())
    } else {
        // Partial operator - compose with identity on the gaps. Step 1 refused
        // every operator node that is not a state node.
        extend_operator_to_full_space(operator, state)?
    };

    // 3. Transform state's site indices to operator's input indices
    let transformed_state = transform_state_to_input(&full_operator, state)?;

    // 4. Contract state with operator MPO

    let contracted = if options.method == ContractionMethod::Naive {
        contract_local_exact(
            &transformed_state,
            full_operator.mpo(),
            &center,
            ContractionTopology::PreserveInputTopology,
        )
        .context("Failed to locally apply state with operator")?
    } else if options.method == ContractionMethod::Zipup {
        transformed_state
            .contract_zipup_skipping_identity_nodes(
                full_operator.mpo(),
                &center,
                options.svd_policy,
                options.max_bond_dim,
                &identity_nodes,
            )
            .context("Failed to contract state with operator")?
    } else {
        contract(
            &transformed_state,
            full_operator.mpo(),
            &center,
            options.into_contraction_options(),
        )
        .context("Failed to contract state with operator")?
    };

    // 5. Transform operator's output indices to true output indices
    let result = transform_output_to_true(&full_operator, contracted)?;

    Ok(result)
}

pub(crate) fn apply_linear_operator_on_session<V>(
    operator: &LinearOperator<IdxTensor, V>,
    state: &TreeTN<IdxTensor, V>,
    options: ApplyOptions<V>,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
) -> std::result::Result<TreeTN<IdxTensor, V>, TreeTNOperationError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let PreparedSessionApplication {
        center,
        full_operator,
        identity_nodes,
        transformed_state,
    } = prepare_session_application(
        operator,
        state,
        options.method,
        options.center.as_ref(),
        "apply_linear_operator_on_session",
        session,
    )?;

    let contracted = match options.method {
        ContractionMethod::Naive => crate::treetn::contraction::contract_local_exact_on_session(
            &transformed_state,
            full_operator.mpo(),
            &center,
            ContractionTopology::PreserveInputTopology,
            session,
        )
        .context("Failed to locally apply state with operator on session")?,
        ContractionMethod::Zipup => transformed_state
            .contract_zipup_on_session(
                full_operator.mpo(),
                &center,
                crate::CanonicalForm::Unitary,
                options.svd_policy,
                options.max_bond_dim,
                None,
                ContractionTopology::PruneScalarSubtrees,
                &identity_nodes,
                session,
            )
            .context("Failed to contract state with operator on session")?,
        ContractionMethod::Fit => {
            crate::treetn::contraction::contract_fit_on_session_with_identity_nodes(
                &transformed_state,
                full_operator.mpo(),
                &center,
                options.into_contraction_options(),
                &identity_nodes,
                session,
            )?
        }
        ContractionMethod::Src => crate::treetn::contraction::contract_src_sum_on_session(
            &[&transformed_state],
            full_operator.mpo(),
            &center,
            &src_contraction_options(options),
            session,
        )?,
    };

    let result = transform_output_to_true(&full_operator, contracted)?;
    Ok(result)
}

fn src_contraction_options<V>(options: ApplyOptions<V>) -> ContractionOptions {
    ContractionOptions {
        method: options.method,
        max_bond_dim: options.max_bond_dim,
        svd_policy: options.svd_policy,
        qr_rtol: options.qr_rtol,
        src_options: options.src_options,
        ..ContractionOptions::default()
    }
}

/// Compress `sum_p A X_p` for one `operator` `A` and the `states` `X_p`.
fn apply_linear_operator_sum_on_session<V>(
    operator: &LinearOperator<IdxTensor, V>,
    states: &[&TreeTN<IdxTensor, V>],
    options: ApplyOptions<V>,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
) -> std::result::Result<TreeTN<IdxTensor, V>, TreeTNOperationError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    const OPERATION: &str = "apply_linear_operator_sum_to_indices_on_session";
    if options.method != ContractionMethod::Src {
        return Err(TreeTNOperationError::invalid_configuration(
            anyhow::anyhow!("{OPERATION} requires ContractionMethod::Src"),
        ));
    }
    let Some((_, rest)) = states.split_first() else {
        return Err(TreeTNOperationError::invalid_configuration(
            anyhow::anyhow!("{OPERATION} requires at least one state"),
        ));
    };
    let first = TreeTN::ensure_summable(states).map_err(|error| error.with_context(OPERATION))?;
    let PreparedSessionApplication {
        center,
        full_operator,
        identity_nodes: _,
        transformed_state,
    } = prepare_session_application(
        operator,
        first,
        options.method,
        options.center.as_ref(),
        OPERATION,
        session,
    )?;
    // The states have the same topology and site indices, so the operator
    // prepared for the first one fits all of them.
    let rest = rest
        .iter()
        .map(|state| transform_state_to_input(&full_operator, state))
        .collect::<Result<Vec<_>>>()?;
    let terms = std::iter::once(&transformed_state)
        .chain(&rest)
        .collect::<Vec<_>>();
    let contracted = crate::treetn::contraction::contract_src_sum_on_session(
        &terms,
        full_operator.mpo(),
        &center,
        &src_contraction_options(options),
        session,
    )?;
    Ok(transform_output_to_true(&full_operator, contracted)?)
}

/// The state-side preparation shared by the session applications: the
/// contraction centre, the operator extended to every state node, and the
/// state rebound to the operator's internal input indices.
struct PreparedSessionApplication<V>
where
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    center: V,
    full_operator: LinearOperator<IdxTensor, V>,
    identity_nodes: IdentityNodes<DynIndex, V>,
    transformed_state: TreeTN<IdxTensor, V>,
}

fn prepare_session_application<V>(
    operator: &LinearOperator<IdxTensor, V>,
    state: &TreeTN<IdxTensor, V>,
    method: ContractionMethod,
    center: Option<&V>,
    operation: &str,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
) -> std::result::Result<PreparedSessionApplication<V>, TreeTNOperationError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let center: V = match center {
        Some(center) => {
            if state.node_index(center).is_none() {
                return Err(TreeTNOperationError::invalid_graph(anyhow::anyhow!(
                    "{operation}: contraction center {center:?} is not a node of the state"
                )));
            }
            center.clone()
        }
        None => state.preferred_contraction_center().ok_or_else(|| {
            TreeTNOperationError::invalid_configuration(anyhow::anyhow!("{operation}: empty state"))
        })?,
    };

    check_operator_inputs(
        operator.mpo().site_index_network(),
        operator.input_mappings(),
        state.site_index_network(),
    )?;

    let state_nodes: HashSet<V> = state.node_names().into_iter().collect();
    let op_nodes: HashSet<V> = operator.node_names();

    let (full_operator, identity_nodes) = if op_nodes == state_nodes {
        let operator = if method == ContractionMethod::Naive {
            embed_full_operator_on_state_topology_for_naive(operator, state)?
        } else {
            operator.clone()
        };
        (operator, IdentityNodes::new())
    } else {
        // `check_operator_inputs` refused every operator node that is not a
        // state node, so the operator covers a subset of the state.
        extend_operator_to_full_space_on_session(operator, state, session)?
    };

    let transformed_state = transform_state_to_input(&full_operator, state)?;
    Ok(PreparedSessionApplication {
        center,
        full_operator,
        identity_nodes,
        transformed_state,
    })
}

/// Return a copy of `operator` with selected true indices rebound explicitly.
///
/// This rewrites only the external true-index side of the operator mappings.
/// The internal MPO tensors and their internal indices are left unchanged.
/// Each pair is `(current_operator_true_index, desired_true_index)`.
///
/// # Arguments
/// * `operator` - Operator whose true input/output mappings should be rebound.
/// * `input_pairs` - Explicit replacements for input true indices.
/// * `output_pairs` - Explicit replacements for output true indices.
///
/// # Returns
/// A new operator with the requested true-index bindings.
///
/// # Errors
///
/// Returns [`LinearOperatorIndexBindingError::DimensionMismatch`] when a pair
/// changes an index dimension, [`LinearOperatorIndexBindingError::DuplicateSourceIndex`]
/// when a source index is repeated or matches more than one mapping, and
/// [`LinearOperatorIndexBindingError::MissingSourceIndex`] when a source index
/// is absent from the input or output mappings.
///
/// # Examples
/// ```
/// use std::collections::HashMap;
/// use tensor4all_core::{DynIndex, IndexLike, IdxTensor};
/// use tensor4all_treetn::{
///     bind_linear_operator_indices, IndexMapping, LinearOperator, TreeTN,
/// };
///
/// let op_input = DynIndex::new_dyn(2);
/// let op_output = DynIndex::new_dyn(2);
/// let input_internal = DynIndex::new_dyn(2);
/// let output_internal = DynIndex::new_dyn(2);
/// let mpo_tensor = IdxTensor::from_dense(
///     vec![input_internal.clone(), output_internal.clone()],
///     vec![1.0, 0.0, 0.0, 1.0],
/// ).unwrap();
/// let mpo = TreeTN::<IdxTensor, usize>::from_tensors(vec![mpo_tensor], vec![0]).unwrap();
///
/// let mut input_mapping = HashMap::new();
/// input_mapping.insert(0usize, IndexMapping { true_index: op_input.clone(), internal_index: input_internal });
/// let mut output_mapping = HashMap::new();
/// output_mapping.insert(0usize, IndexMapping { true_index: op_output.clone(), internal_index: output_internal });
/// let operator = LinearOperator::new(mpo, input_mapping, output_mapping)?;
///
/// let state_index = DynIndex::new_dyn(2);
/// let rebound = bind_linear_operator_indices(
///     &operator,
///     &[(op_input, state_index.clone())],
///     &[(op_output, state_index.clone())],
/// ).unwrap();
/// assert_eq!(rebound.get_input_mapping(&0).unwrap().true_index, state_index);
/// assert_eq!(rebound.get_output_mapping(&0).unwrap().true_index, state_index);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn bind_linear_operator_indices<T, V>(
    operator: &LinearOperator<T, V>,
    input_pairs: &[(T::Index, T::Index)],
    output_pairs: &[(T::Index, T::Index)],
) -> std::result::Result<LinearOperator<T, V>, LinearOperatorIndexBindingError>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq + std::fmt::Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let mut rebound = operator.clone();
    replace_mapping_true_indices(&mut rebound.input_mapping, input_pairs, "input")?;
    replace_mapping_true_indices(&mut rebound.output_mapping, output_pairs, "output")?;
    Ok(rebound)
}

/// Apply a linear operator after explicitly binding selected external indices.
///
/// This is a convenience wrapper around [`bind_linear_operator_indices`] followed
/// by [`apply_linear_operator`]. It is useful when an operator was constructed
/// with its own input/output index IDs but should act on selected indices of a
/// target state.
///
/// # Arguments
/// * `operator` - Operator to apply.
/// * `state` - State to which the rebound operator is applied.
/// * `input_pairs` - `(operator_true_input, state_input)` replacements.
/// * `output_pairs` - `(operator_true_output, desired_output)` replacements.
/// * `options` - Apply algorithm and truncation options.
///
/// # Returns
/// The result of applying the explicitly rebound operator to `state`.
///
/// # Errors
///
/// Returns [`LinearOperatorIndexApplyError::BindIndices`] when rebinding the
/// true indices fails (see [`bind_linear_operator_indices`]), and
/// [`LinearOperatorIndexApplyError::ApplyFailed`] when the rebound operator
/// cannot be applied to `state`. When the SRC error check
/// ([`SrcOptions::error_check`]) refuses the result, the error is
/// [`LinearOperatorIndexApplyError::SrcErrorAboveLimit`].
///
/// # Examples
/// ```
/// use std::collections::HashMap;
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_treetn::{
///     apply_linear_operator_to_indices, ApplyOptions, IndexMapping, LinearOperator, TreeTN,
/// };
///
/// let state_index = DynIndex::new_dyn(2);
/// let state_tensor = IdxTensor::from_dense(vec![state_index.clone()], vec![3.0, 5.0]).unwrap();
/// let state = TreeTN::<IdxTensor, usize>::from_tensors(vec![state_tensor], vec![0]).unwrap();
///
/// let op_input = DynIndex::new_dyn(2);
/// let op_output = DynIndex::new_dyn(2);
/// let input_internal = DynIndex::new_dyn(2);
/// let output_internal = DynIndex::new_dyn(2);
/// let mpo_tensor = IdxTensor::from_dense(
///     vec![input_internal.clone(), output_internal.clone()],
///     vec![1.0, 0.0, 0.0, 1.0],
/// ).unwrap();
/// let mpo = TreeTN::<IdxTensor, usize>::from_tensors(vec![mpo_tensor], vec![0]).unwrap();
///
/// let mut input_mapping = HashMap::new();
/// input_mapping.insert(0usize, IndexMapping { true_index: op_input.clone(), internal_index: input_internal });
/// let mut output_mapping = HashMap::new();
/// output_mapping.insert(0usize, IndexMapping { true_index: op_output.clone(), internal_index: output_internal });
/// let operator = LinearOperator::new(mpo, input_mapping, output_mapping)?;
///
/// let result = apply_linear_operator_to_indices(
///     &operator,
///     &state,
///     &[(op_input, state_index.clone())],
///     &[(op_output, state_index.clone())],
///     ApplyOptions::naive(),
/// ).unwrap();
/// assert!(result.to_dense().unwrap().distance(&state.to_dense().unwrap()).unwrap() < 1.0e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn apply_linear_operator_to_indices<T, V>(
    operator: &LinearOperator<T, V>,
    state: &TreeTN<T, V>,
    input_pairs: &[(T::Index, T::Index)],
    output_pairs: &[(T::Index, T::Index)],
    options: ApplyOptions<V>,
) -> std::result::Result<TreeTN<T, V>, LinearOperatorIndexApplyError>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq + std::fmt::Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let rebound = bind_linear_operator_indices(operator, input_pairs, output_pairs)?;
    apply_linear_operator(&rebound, state, options)
        .map_err(LinearOperatorIndexApplyError::from_application)
}

/// Apply `operator` to `state` with explicit external index bindings on a
/// caller-owned explicit [`Session`](tensor4all_tensorbackend::explicit::Session).
///
/// Mirrors [`apply_linear_operator_to_indices`] without entering the
/// process-global execution backend. Supports `ApplyOptions::naive()`,
/// `ApplyOptions::zipup()`, `ApplyOptions::fit()` and `ApplyOptions::src()`,
/// including operators that cover only part of the state: the compact
/// identities filling spectator and gap nodes are applied exactly, by index
/// renaming. Other compact (diagonal or structured) tensors in the operator
/// or the state are refused rather than densified. SRC uses the dense host
/// operand contract of
/// [`contract_on_session`](crate::contraction::contract_on_session).
///
/// # Arguments
/// * `operator` - Operator to rebind and apply.
/// * `state` - State network to apply the operator to.
/// * `input_pairs` - `(operator_true_input, state_input)` replacements.
/// * `output_pairs` - `(operator_true_output, desired_output)` replacements.
/// * `options` - Apply algorithm and truncation options.
/// * `session` - Caller-owned explicit execution session.
///
/// # Errors
///
/// Returns [`LinearOperatorIndexApplyError::BindIndices`] when rebinding the
/// true indices fails (see [`bind_linear_operator_indices`]), and
/// [`LinearOperatorIndexApplyError::ApplyFailed`] when the rebound operator
/// cannot be applied to `state` on `session`, including when the operator or
/// the state holds a compact tensor other than a spectator or gap identity.
/// When the SRC error check
/// ([`SrcOptions::error_check`]) refuses the result, the error is
/// [`LinearOperatorIndexApplyError::SrcErrorAboveLimit`].
///
/// # Examples
/// ```
/// use std::collections::HashMap;
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_tensorbackend::{explicit::Session, CpuEngine};
/// use tensor4all_treetn::{
///     apply_linear_operator_to_indices_on_session, ApplyOptions, IndexMapping, LinearOperator,
///     TreeTN,
/// };
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mut engine = CpuEngine::serial();
/// let mut session = Session::new(&mut engine);
/// let state_index = DynIndex::new_dyn(2);
/// let state_tensor = IdxTensor::from_dense_compact(vec![state_index.clone()], vec![3.0, 5.0])?;
/// let state = TreeTN::<IdxTensor, usize>::from_tensors(vec![state_tensor], vec![0])?;
///
/// let op_input = DynIndex::new_dyn(2);
/// let op_output = DynIndex::new_dyn(2);
/// let input_internal = DynIndex::new_dyn(2);
/// let output_internal = DynIndex::new_dyn(2);
/// let mpo_tensor = IdxTensor::from_dense_compact(
///     vec![input_internal.clone(), output_internal.clone()],
///     vec![1.0, 0.0, 0.0, 1.0],
/// )?;
/// let mpo = TreeTN::<IdxTensor, usize>::from_tensors(vec![mpo_tensor], vec![0])?;
///
/// let mut input_mapping = HashMap::new();
/// input_mapping.insert(0usize, IndexMapping { true_index: op_input.clone(), internal_index: input_internal });
/// let mut output_mapping = HashMap::new();
/// output_mapping.insert(0usize, IndexMapping { true_index: op_output.clone(), internal_index: output_internal });
/// let operator = LinearOperator::new(mpo, input_mapping, output_mapping)?;
///
/// let result = apply_linear_operator_to_indices_on_session(
///     &operator,
///     &state,
///     &[(op_input, state_index.clone())],
///     &[(op_output, state_index)],
///     ApplyOptions::src().with_max_bond_dim(1),
///     &mut session,
/// )?;
/// let node = result.node_index(&0).ok_or("missing node")?;
/// assert_eq!(result.tensor(node).ok_or("missing tensor")?.dense_host_values::<f64>()?, vec![3.0, 5.0]);
/// # Ok(())
/// # }
/// ```
pub fn apply_linear_operator_to_indices_on_session<V>(
    operator: &LinearOperator<IdxTensor, V>,
    state: &TreeTN<IdxTensor, V>,
    input_pairs: &[(DynIndex, DynIndex)],
    output_pairs: &[(DynIndex, DynIndex)],
    options: ApplyOptions<V>,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
) -> std::result::Result<TreeTN<IdxTensor, V>, LinearOperatorIndexApplyError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let rebound = bind_linear_operator_indices(operator, input_pairs, output_pairs)?;
    apply_linear_operator_on_session(&rebound, state, options, session)
        .map_err(LinearOperatorIndexApplyError::from_application)
}

/// Apply one `operator` to several `states` and compress the sum of the images,
/// `sum_p A X_p`, into one network on a caller-owned explicit
/// [`Session`](tensor4all_tensorbackend::explicit::Session).
///
/// Use this when one input is split into parts, for example patches, and only
/// the image of the whole is needed. Neither the sum of the states nor the full
/// product of a state is formed: successive randomized compression (SRC) adds
/// small sketches of the images. For a single state the result equals the one of
/// [`apply_linear_operator_to_indices_on_session`] with the same options.
///
/// The cost grows linearly with the number of states, so a few states work
/// best. Combine many small patches into a few larger states first and sum
/// those: in a Fourier transform benchmark, summing 8 states was faster than
/// combining them into one, and summing 64 was slower.
///
/// The adaptive tolerance refers to the norm of the sum. If the images cancel,
/// a rounding error relative to the images remains; the call fails when that
/// error is above the tolerance.
///
/// # Arguments
/// * `operator` - Operator to rebind and apply.
/// * `states` - At least one network, all with the same topology and the same
///   site indices. Bond dimensions may differ. The order fixes the order of the
///   additions, so another order changes the result by rounding.
/// * `input_pairs` - `(operator_true_input, state_input)` replacements.
/// * `output_pairs` - `(operator_true_output, desired_output)` replacements.
/// * `options` - Options of [`ApplyOptions::src`]. The rank cap applies to the
///   sum. [`SrcOptions::cached_terms`] trades time for memory.
/// * `session` - Caller-owned explicit execution session.
///
/// # Returns
/// The compressed sum, canonical towards the contraction center.
///
/// # Errors
///
/// Returns [`LinearOperatorIndexApplyError::BindIndices`] when rebinding the
/// true indices fails, and [`LinearOperatorIndexApplyError::ApplyFailed`] when
/// `states` is empty, when the states differ in topology or site indices, when
/// `options` select another method than SRC, or when the application fails. The
/// error is [`LinearOperatorIndexApplyError::SrcSumBelowRounding`] when the
/// images cancel so much that rounding exceeds the adaptive tolerance, and
/// [`LinearOperatorIndexApplyError::SrcErrorAboveLimit`] when the SRC error
/// check ([`SrcOptions::error_check`]) refuses the result. For more than one
/// state that check needs a given norm, that of the sum.
///
/// # Examples
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_tensorbackend::{explicit::Session, CpuEngine};
/// use tensor4all_treetn::{
///     apply_linear_operator_sum_to_indices_on_session, ApplyOptions, IndexMapping,
///     LinearOperator, TreeTN,
/// };
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let site = DynIndex::new_dyn(2);
/// let state = |values: Vec<f64>| -> Result<_, Box<dyn std::error::Error>> {
///     let tensor = IdxTensor::from_dense(vec![site.clone()], values)?;
///     Ok(TreeTN::<IdxTensor, usize>::from_tensors(vec![tensor], vec![0])?)
/// };
/// // A swap of the two basis states.
/// let (input, output) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
/// let mpo = TreeTN::<IdxTensor, usize>::from_tensors(
///     vec![IdxTensor::from_dense(
///         vec![input.clone(), output.clone()],
///         vec![0.0, 1.0, 1.0, 0.0],
///     )?],
///     vec![0],
/// )?;
/// let (true_in, true_out) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
/// let operator = LinearOperator::new(
///     mpo,
///     [(0, IndexMapping { true_index: true_in.clone(), internal_index: input })].into(),
///     [(0, IndexMapping { true_index: true_out.clone(), internal_index: output })].into(),
/// )?;
/// let (left, right) = (state(vec![3.0, 0.0])?, state(vec![0.0, 4.0])?);
/// let mut engine = CpuEngine::serial();
/// let mut session = Session::new(&mut engine);
/// let image = apply_linear_operator_sum_to_indices_on_session(
///     &operator,
///     &[&left, &right],
///     &[(true_in, site.clone())],
///     &[(true_out, site.clone())],
///     ApplyOptions::src().with_max_bond_dim(1),
///     &mut session,
/// )?;
/// let expected = IdxTensor::from_dense(vec![site], vec![4.0, 3.0])?;
/// assert!(image.to_dense()?.distance(&expected)? < 1e-12);
/// # Ok(())
/// # }
/// ```
pub fn apply_linear_operator_sum_to_indices_on_session<V>(
    operator: &LinearOperator<IdxTensor, V>,
    states: &[&TreeTN<IdxTensor, V>],
    input_pairs: &[(DynIndex, DynIndex)],
    output_pairs: &[(DynIndex, DynIndex)],
    options: ApplyOptions<V>,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
) -> std::result::Result<TreeTN<IdxTensor, V>, LinearOperatorIndexApplyError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let rebound = bind_linear_operator_indices(operator, input_pairs, output_pairs)?;
    apply_linear_operator_sum_on_session(&rebound, states, options, session)
        .map_err(LinearOperatorIndexApplyError::from_application)
}

/// Fit `operator` applied to `state` and return the fitted image `y` together
/// with the overlap `<y | A | x>`, without forming the exact image `A x`.
///
/// The fit runs exactly as [`apply_linear_operator_to_indices_on_session`] with
/// [`ApplyOptions::fit`] options. The overlap is then contracted from the
/// three networks (`y`, the operator and `x`), one environment per node, at
/// about the cost of one fit sweep. When the caller knows that `A` is an
/// isometry (`A^H A = I`), the squared application error follows from it:
/// `||A x - y||^2 = ||x||^2 + ||y||^2 - 2 Re <y | A | x>`. The overlap is exact
/// for the stored operator up to floating-point roundoff; how far a compressed
/// operator is from an isometry is outside it. The subtraction cancels, so the
/// error it yields is resolved only down to about `sqrt(f64::EPSILON) * ||x||`.
///
/// # Arguments
/// * `operator` - Operator to apply.
/// * `state` - Input network `x`.
/// * `input_pairs` - `(operator true input index, state index)` bindings.
/// * `output_pairs` - `(operator true output index, desired output index)` bindings.
/// * `options` - Fit options; `method` must be [`ContractionMethod::Fit`].
/// * `session` - Caller-owned execution session used for every contraction.
///
/// # Returns
/// The fitted image `y` and the scalar `<y | A | x>`.
///
/// # Errors
/// Returns [`LinearOperatorIndexApplyError::BindIndices`] for invalid bindings
/// and [`LinearOperatorIndexApplyError::ApplyFailed`] when `options.method` is
/// not [`ContractionMethod::Fit`], or when the fit or the overlap contraction
/// fails.
///
/// # Examples
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_tensorbackend::{explicit::Session, CpuEngine};
/// use tensor4all_treetn::{
///     apply_linear_operator_to_indices_with_overlap_on_session, ApplyOptions,
///     IndexMapping, LinearOperator, TreeTN,
/// };
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let site = DynIndex::new_dyn(2);
/// let state = TreeTN::<IdxTensor, usize>::from_tensors(
///     vec![IdxTensor::from_dense(vec![site.clone()], vec![3.0, 4.0])?],
///     vec![0],
/// )?;
/// // A swap of the two basis states: an isometry.
/// let (input, output) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
/// let mpo = TreeTN::<IdxTensor, usize>::from_tensors(
///     vec![IdxTensor::from_dense(
///         vec![input.clone(), output.clone()],
///         vec![0.0, 1.0, 1.0, 0.0],
///     )?],
///     vec![0],
/// )?;
/// let (true_in, true_out) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
/// let operator = LinearOperator::new(
///     mpo,
///     [(0, IndexMapping { true_index: true_in.clone(), internal_index: input })].into(),
///     [(0, IndexMapping { true_index: true_out.clone(), internal_index: output })].into(),
/// )?;
/// let mut engine = CpuEngine::serial();
/// let mut session = Session::new(&mut engine);
/// let (image, overlap) = apply_linear_operator_to_indices_with_overlap_on_session(
///     &operator,
///     &state,
///     &[(true_in, site.clone())],
///     &[(true_out, site.clone())],
///     ApplyOptions::fit(),
///     &mut session,
/// )?;
/// // The image is (4, 3), so <y | A | x> = ||x||^2 = 25 and the error is zero.
/// assert!((overlap.real() - 25.0).abs() < 1e-12);
/// let dense = image.to_dense()?;
/// let expected = IdxTensor::from_dense(vec![site], vec![4.0, 3.0])?;
/// assert!(dense.distance(&expected)? < 1e-12);
/// # Ok(())
/// # }
/// ```
pub fn apply_linear_operator_to_indices_with_overlap_on_session<V>(
    operator: &LinearOperator<IdxTensor, V>,
    state: &TreeTN<IdxTensor, V>,
    input_pairs: &[(DynIndex, DynIndex)],
    output_pairs: &[(DynIndex, DynIndex)],
    options: ApplyOptions<V>,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
) -> std::result::Result<(TreeTN<IdxTensor, V>, AnyScalar), LinearOperatorIndexApplyError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let rebound = bind_linear_operator_indices(operator, input_pairs, output_pairs)?;
    let failed = |error: TreeTNOperationError| LinearOperatorIndexApplyError::ApplyFailed {
        message: format_anyhow_error(anyhow::Error::new(error)),
    };
    if options.method != ContractionMethod::Fit {
        return Err(failed(TreeTNOperationError::invalid_configuration(
            anyhow::anyhow!(
                "apply_linear_operator_to_indices_with_overlap_on_session requires ContractionMethod::Fit"
            ),
        )));
    }
    let PreparedSessionApplication {
        center,
        full_operator,
        identity_nodes,
        transformed_state,
    } = prepare_session_application(
        &rebound,
        state,
        options.method,
        options.center.as_ref(),
        "apply_linear_operator_to_indices_with_overlap_on_session",
        session,
    )
    .map_err(failed)?;
    let (contracted, overlap) =
        crate::treetn::contraction::contract_fit_on_session_with_identity_nodes_and_overlap(
            &transformed_state,
            full_operator.mpo(),
            &center,
            options.into_contraction_options(),
            &identity_nodes,
            session,
        )
        .map_err(failed)?;
    let image = transform_output_to_true(&full_operator, contracted).map_err(|error| {
        LinearOperatorIndexApplyError::ApplyFailed {
            message: format_anyhow_error(error),
        }
    })?;
    Ok((image, overlap))
}

/// Apply a linear operator to state indices selected by numbered tags.
///
/// The selected state indices are resolved with
/// [`TreeTN::external_indices_with_numbered_tag`]. For example,
/// `tag_prefix = "k"` and `start_index = 1` selects `"k=1"`, `"k=2"`, ...
/// in ascending numeric tag order. The number of selected tags is inferred
/// from the operator's true input mappings, so this helper works for any
/// operator whose input and output mapping counts match.
///
/// Each selected state index is bound to the operator mapping declared on the
/// **same state node** that holds the index. The operator's MPO node names must
/// therefore match the state's node names; rename the operator otherwise. A
/// selected index on a node without an operator mapping is rejected. When one
/// node holds several selected tags, the tags are paired, in ascending numeric
/// order, with that node's mapping vector order (the order returned by
/// [`LinearOperator::get_input_mappings`] and
/// [`LinearOperator::get_output_mappings`]).
///
/// The result keeps the selected state indices as the operator output indices.
/// If a transform should write to different output indices, use
/// [`apply_linear_operator_to_indices`] and pass explicit output bindings.
///
/// # Arguments
/// * `operator` - Operator to apply. Its node names and per-node mapping counts
///   define the binding for each selected state leg.
/// * `state` - State containing numbered-tagged external indices.
/// * `tag_prefix` - Prefix before the equals sign, such as `"k"` or `"x"`.
/// * `start_index` - First numbered tag to select. Use `1` for Quantics.jl-style
///
///   tags such as `"k=1"`, `"k=2"`, ...
/// * `options` - Apply algorithm and truncation options.
///
/// # Returns
/// The result of applying `operator` to the selected state indices.
///
/// # Errors
///
/// Returns [`LinearOperatorTaggedApplyError::SelectTaggedIndices`] when a
/// numbered tag is ambiguous or missing,
/// [`LinearOperatorTaggedApplyError::MappingCountMismatch`] when the total input
/// and output mapping counts differ,
/// [`LinearOperatorTaggedApplyError::MissingNodeMapping`] when a selected
/// index's node has no operator input or output mapping, and
/// [`LinearOperatorTaggedApplyError::SelectedTagCountMismatch`] when a node's
/// selected tag count differs from that node's input or output mapping count.
/// Failures inside the underlying application are returned through
/// [`LinearOperatorTaggedApplyError::ApplyToIndices`], including
/// [`LinearOperatorIndexApplyError::SrcErrorAboveLimit`] from
/// [`SrcOptions::error_check`].
///
/// # Examples
/// ```
/// use std::collections::HashMap;
/// use tensor4all_core::{DynIndex, TagSet, IdxTensor, TensorLike};
/// use tensor4all_treetn::{
///     apply_linear_operator_to_numbered_tags, ApplyOptions, IndexMapping,
///     LinearOperator, TreeTN,
/// };
///
/// let k1 = DynIndex::new_dyn_with_tags(2, TagSet::from_str("Qubit,k=1").unwrap());
/// let state = TreeTN::<IdxTensor, usize>::from_tensors(
///     vec![IdxTensor::from_dense(vec![k1.clone()], vec![1.0, 2.0]).unwrap()],
///     vec![0],
/// ).unwrap();
///
/// let true_input = DynIndex::new_dyn(2);
/// let true_output = DynIndex::new_dyn(2);
/// let internal_input = DynIndex::new_dyn(2);
/// let internal_output = DynIndex::new_dyn(2);
/// let mpo_tensor = IdxTensor::from_dense(
///     vec![internal_output.clone(), internal_input.clone()],
///     vec![1.0, 0.0, 0.0, 1.0],
/// ).unwrap();
/// let mpo = TreeTN::<IdxTensor, usize>::from_tensors(vec![mpo_tensor], vec![0]).unwrap();
/// let mut input_mapping = HashMap::new();
/// input_mapping.insert(0, IndexMapping {
///     true_index: true_input,
///     internal_index: internal_input,
/// });
/// let mut output_mapping = HashMap::new();
/// output_mapping.insert(0, IndexMapping {
///     true_index: true_output,
///     internal_index: internal_output,
/// });
/// let operator = LinearOperator::new(mpo, input_mapping, output_mapping)?;
///
/// let result = apply_linear_operator_to_numbered_tags(
///     &operator,
///     &state,
///     "k",
///     1,
///     ApplyOptions::naive(),
/// ).unwrap();
/// assert!(result.to_dense().unwrap().distance(&state.to_dense().unwrap()).unwrap() < 1.0e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn apply_linear_operator_to_numbered_tags<V>(
    operator: &LinearOperator<IdxTensor, V>,
    state: &TreeTN<IdxTensor, V>,
    tag_prefix: &str,
    start_index: usize,
    options: ApplyOptions<V>,
) -> std::result::Result<TreeTN<IdxTensor, V>, LinearOperatorTaggedApplyError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let (input_pairs, output_pairs) =
        bind_numbered_tags_to_operator_nodes(operator, state, tag_prefix, start_index)?;

    Ok(apply_linear_operator_to_indices(
        operator,
        state,
        &input_pairs,
        &output_pairs,
        options,
    )?)
}

/// Bind numbered-tagged state indices to operator mappings by node identity.
///
/// Each selected state index is matched to its owning state node and bound to
/// that node's operator input/output mapping at the same within-node position
/// as the tag's position in the node's selected-tag group. Selected tags are
/// grouped in ascending numeric tag order, which is the only order available
/// for the node's mapping vector.
#[allow(clippy::type_complexity)]
fn bind_numbered_tags_to_operator_nodes<V>(
    operator: &LinearOperator<IdxTensor, V>,
    state: &TreeTN<IdxTensor, V>,
    tag_prefix: &str,
    start_index: usize,
) -> std::result::Result<
    (Vec<(DynIndex, DynIndex)>, Vec<(DynIndex, DynIndex)>),
    LinearOperatorTaggedApplyError,
>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let input_count: usize = operator.input_mappings().values().map(Vec::len).sum();
    let output_count: usize = operator.output_mappings().values().map(Vec::len).sum();
    if input_count != output_count {
        return Err(LinearOperatorTaggedApplyError::MappingCountMismatch {
            input_count,
            output_count,
        });
    }

    let state_indices =
        state.external_indices_with_numbered_tag(tag_prefix, start_index, input_count)?;

    // The k-th selected index carries the tag `start_index + k`. Group the
    // selected indices by the state node whose site space holds them, in
    // ascending tag order within each node, and order the groups by their
    // first tag so errors are reported deterministically.
    let positions: HashMap<&DynIndex, usize> = state_indices
        .iter()
        .enumerate()
        .map(|(position, index)| (index, position))
        .collect();
    let mut groups: Vec<(usize, V, Vec<usize>)> = Vec::new();
    for node in state.node_names() {
        let Some(space) = state.site_space(&node) else {
            continue;
        };
        let mut group: Vec<usize> = space
            .iter()
            .filter_map(|index| positions.get(index).copied())
            .collect();
        group.sort_unstable();
        if let Some(&first) = group.first() {
            groups.push((first, node, group));
        }
    }
    groups.sort_unstable_by_key(|(first, _, _)| *first);

    let mut input_pairs = Vec::with_capacity(input_count);
    let mut output_pairs = Vec::with_capacity(output_count);
    let mut selected_by_node: HashMap<V, usize> = HashMap::with_capacity(groups.len());
    for (first, node, group) in groups {
        let missing = |role| LinearOperatorTaggedApplyError::MissingNodeMapping {
            role,
            tag: format!("{tag_prefix}={}", start_index + first),
            node: format!("{node:?}"),
        };
        let inputs = operator
            .input_mappings()
            .get(&node)
            .ok_or_else(|| missing("input"))?;
        let outputs = operator
            .output_mappings()
            .get(&node)
            .ok_or_else(|| missing("output"))?;
        // Per-node counts are validated below; a short zip only happens on a
        // mismatch, whose pairs are then discarded with the error.
        for ((position, input), output) in group.iter().zip(inputs).zip(outputs) {
            let index = &state_indices[*position];
            input_pairs.push((input.true_index.clone(), index.clone()));
            output_pairs.push((output.true_index.clone(), index.clone()));
        }
        selected_by_node.insert(node, group.len());
    }

    validate_selected_tag_counts(operator.input_mappings(), &selected_by_node, "input")?;
    validate_selected_tag_counts(operator.output_mappings(), &selected_by_node, "output")?;

    Ok((input_pairs, output_pairs))
}

/// Reject a node whose number of selected tags differs from its mapping count.
fn validate_selected_tag_counts<V>(
    mappings_by_node: &HashMap<V, Vec<IndexMapping<DynIndex>>>,
    selected_by_node: &HashMap<V, usize>,
    role: &'static str,
) -> std::result::Result<(), LinearOperatorTaggedApplyError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    for (node, mappings) in mappings_by_node {
        let selected = selected_by_node.get(node).copied().unwrap_or(0);
        if selected != mappings.len() {
            return Err(LinearOperatorTaggedApplyError::SelectedTagCountMismatch {
                role,
                node: format!("{node:?}"),
                selected,
                mappings: mappings.len(),
            });
        }
    }
    Ok(())
}

fn replace_mapping_true_indices<I, V>(
    mappings_by_node: &mut HashMap<V, Vec<IndexMapping<I>>>,
    pairs: &[(I, I)],
    role: &'static str,
) -> std::result::Result<(), LinearOperatorIndexBindingError>
where
    I: IndexLike + Clone + Hash + Eq + std::fmt::Debug,
    <I as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let mut seen = HashSet::new();
    for (old_index, new_index) in pairs {
        if old_index.dim() != new_index.dim() {
            return Err(LinearOperatorIndexBindingError::DimensionMismatch {
                role,
                old_dim: old_index.dim(),
                new_dim: new_index.dim(),
            });
        }
        if !seen.insert(old_index.clone()) {
            return Err(LinearOperatorIndexBindingError::DuplicateSourceIndex {
                role,
                index: format!("{old_index:?}"),
            });
        }

        let mut hits = 0usize;
        for mappings in mappings_by_node.values_mut() {
            for mapping in mappings {
                if mapping.true_index == *old_index {
                    mapping.true_index = new_index.clone();
                    hits += 1;
                }
            }
        }

        match hits {
            0 => {
                return Err(LinearOperatorIndexBindingError::MissingSourceIndex {
                    role,
                    index: format!("{old_index:?}"),
                });
            }
            1 => {}
            _ => {
                return Err(LinearOperatorIndexBindingError::DuplicateSourceIndex {
                    role,
                    index: format!("{old_index:?}"),
                });
            }
        }
    }
    Ok(())
}

/// Embed a full-coverage operator MPO on the state's topology for local exact apply.
///
/// The local naive apply fuses one state bond and one MPO bond per state edge, so
/// full-coverage product operators still need dimension-1 structural MPO links.
fn embed_full_operator_on_state_topology_for_naive<T, V>(
    operator: &LinearOperator<T, V>,
    state: &TreeTN<T, V>,
) -> Result<LinearOperator<T, V>>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq + std::fmt::Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    if operator.mpo().same_topology(state) {
        return Ok(operator.clone());
    }

    let gap_site_indices = HashMap::new();
    let normalized = compose_operator_along_state_paths(
        operator,
        state.site_index_network(),
        &gap_site_indices,
        operator.input_mapping.clone(),
        operator.output_mapping.clone(),
    )
    .context(
        "ApplyOptions::naive could not embed the full-coverage operator MPO on the state topology",
    )?;

    if !normalized.mpo().same_topology(state) {
        return Err(anyhow::anyhow!(
            "ApplyOptions::naive requires an operator MPO topology that can be represented on the state topology for local exact apply (state: {} nodes, {} edges; normalized operator: {} nodes, {} edges)",
            state.node_count(),
            state.edge_count(),
            normalized.mpo().node_count(),
            normalized.mpo().edge_count()
        ));
    }

    Ok(normalized)
}

/// Extend a partial operator to cover the full state space.
///
/// Uses the operator support's Steiner tree to detect disconnected regions and
/// fills all missing nodes with identity operators.
/// For gap nodes, creates proper index mappings where:
/// - True indices = state's actual site indices
/// - Internal indices = new simulated indices for the MPO tensor
///
/// Returns the extended operator together with the gap nodes' site index pairs,
/// so a zip-up can skip the nodes whose operator factor is that identity.
#[allow(clippy::type_complexity)]
pub(super) fn extend_operator_to_full_space<T, V>(
    operator: &LinearOperator<T, V>,
    state: &TreeTN<T, V>,
) -> Result<(LinearOperator<T, V>, IdentityNodes<T::Index, V>)>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq + std::fmt::Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    extend_operator_on_network_with(
        operator,
        state.site_index_network(),
        &|name: &V| state.node_site_indices(name),
        &mut GlobalComposeOps,
    )
}

// INVARIANT: matches `extend_operator_to_full_space`'s return tuple `(LinearOperator, IdentityNodes)`.
#[allow(clippy::type_complexity)]
pub(super) fn extend_operator_to_full_space_on_session<V>(
    operator: &LinearOperator<tensor4all_core::IdxTensor, V>,
    state: &TreeTN<tensor4all_core::IdxTensor, V>,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
) -> Result<(
    LinearOperator<tensor4all_core::IdxTensor, V>,
    IdentityNodes<tensor4all_core::DynIndex, V>,
)>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let mut ops = SessionComposeOps::new(session);
    extend_operator_on_network_with(
        operator,
        state.site_index_network(),
        &|name: &V| state.node_site_indices(name),
        &mut ops,
    )
}

/// [`extend_operator_to_full_space`] on a site index network.
///
/// `site_order` lists a node's site indices in the order the gap identity at
/// that node stores its legs; it must return every index of the node's site
/// space.
#[allow(clippy::type_complexity)]
pub(crate) fn extend_operator_on_network<T, V>(
    operator: &LinearOperator<T, V>,
    state_network: &crate::site_index_network::SiteIndexNetwork<V, T::Index>,
    site_order: &dyn Fn(&V) -> Option<Vec<T::Index>>,
) -> Result<(LinearOperator<T, V>, IdentityNodes<T::Index, V>)>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq + std::fmt::Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    extend_operator_on_network_with(operator, state_network, site_order, &mut GlobalComposeOps)
}

// INVARIANT: matches `extend_operator_on_network`'s return tuple `(LinearOperator, IdentityNodes)`.
#[allow(clippy::type_complexity)]
fn extend_operator_on_network_with<T, V>(
    operator: &LinearOperator<T, V>,
    state_network: &crate::site_index_network::SiteIndexNetwork<V, T::Index>,
    site_order: &dyn Fn(&V) -> Option<Vec<T::Index>>,
    ops: &mut impl ComposeOps<T>,
) -> Result<(LinearOperator<T, V>, IdentityNodes<T::Index, V>)>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq + std::fmt::Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let op_nodes: HashSet<V> = operator.node_names();
    let state_nodes: HashSet<V> = state_network.node_names().into_iter().cloned().collect();
    let mut op_node_indices: HashSet<petgraph::stable_graph::NodeIndex> = HashSet::new();
    for name in &op_nodes {
        let node_index = state_network.node_index(name).ok_or_else(|| {
            anyhow::anyhow!("Operator node {:?} is missing from the state network", name)
        })?;
        op_node_indices.insert(node_index);
    }

    let steiner_tree_nodes = state_network.steiner_tree_nodes(&op_node_indices);
    let steiner_gap_nodes: HashSet<_> = steiner_tree_nodes
        .difference(&op_node_indices)
        .copied()
        .collect();
    let gap_nodes: Vec<V> = state_nodes.difference(&op_nodes).cloned().collect();

    // Build gap site indices: for each gap node, create internal indices for the identity tensor.
    // The (input_internal, output_internal) pairs are used to build the delta tensor.
    #[allow(clippy::type_complexity)]
    let mut gap_site_indices: HashMap<V, Vec<(T::Index, T::Index)>> = HashMap::new();

    // Also track true<->internal mappings for gap nodes
    #[allow(clippy::type_complexity)]
    let mut gap_input_mappings: HashMap<V, Vec<IndexMapping<T::Index>>> = HashMap::new();
    #[allow(clippy::type_complexity)]
    let mut gap_output_mappings: HashMap<V, Vec<IndexMapping<T::Index>>> = HashMap::new();

    for gap_name in &gap_nodes {
        // Site legs in the state tensor's leg order, so the identity tensor's
        // layout does not depend on hash-set iteration order.
        let site_space = site_order(gap_name)
            .ok_or_else(|| anyhow::anyhow!("Gap node {:?} has no site space", gap_name))?;

        // For identity at gap nodes:
        // - True indices = state's site indices (what apply_linear_operator maps from/to)
        // - Internal indices = new simulated indices for the MPO tensor
        let mut pairs: Vec<(T::Index, T::Index)> = Vec::new();

        for true_idx in &site_space {
            let input_internal = true_idx.sim();
            let output_internal = true_idx.sim();
            pairs.push((input_internal.clone(), output_internal.clone()));

            gap_input_mappings
                .entry(gap_name.clone())
                .or_insert_with(Vec::new)
                .push(IndexMapping {
                    true_index: true_idx.clone(),
                    internal_index: input_internal,
                });
            gap_output_mappings
                .entry(gap_name.clone())
                .or_insert_with(Vec::new)
                .push(IndexMapping {
                    true_index: true_idx.clone(),
                    internal_index: output_internal,
                });
        }

        gap_site_indices.insert(gap_name.clone(), pairs);
    }

    let mut composed = if operator.mpo.edge_count() == 0 {
        compose_exclusive_linear_operators_unchecked_with(
            state_network,
            &[operator],
            &gap_site_indices,
            ops,
        )
        .context("Failed to compose operator with identity gaps")?
    } else if steiner_gap_nodes.is_empty() {
        compose_exclusive_linear_operators_with(state_network, &[operator], &gap_site_indices, ops)
            .context("Failed to compose operator with identity gaps")?
    } else {
        let mut input_mappings = operator.input_mapping.clone();
        input_mappings.extend(gap_input_mappings.clone());
        let mut output_mappings = operator.output_mapping.clone();
        output_mappings.extend(gap_output_mappings.clone());
        compose_operator_along_state_paths_with(
            operator,
            state_network,
            &gap_site_indices,
            input_mappings,
            output_mappings,
            ops,
        )
        .context("Failed to compose operator along state paths")?
    };

    // Override the mappings for gap nodes to use the correct true indices
    // (compose_exclusive_linear_operators uses the internal indices as true indices for gaps)
    for (gap_name, mapping) in gap_input_mappings {
        composed.input_mapping.insert(gap_name, mapping);
    }
    for (gap_name, mapping) in gap_output_mappings {
        composed.output_mapping.insert(gap_name, mapping);
    }

    // `gap_site_indices` pairs are `Index::sim` copies of the state's site
    // indices, so each pair has one dimension: that is what lets a zip-up emit a
    // gap node as its state tensor with the output legs.
    Ok((composed, gap_site_indices))
}

#[allow(clippy::type_complexity)]
#[cfg_attr(not(test), allow(dead_code))]
fn compose_operator_along_state_paths<T, V>(
    operator: &LinearOperator<T, V>,
    state_network: &crate::site_index_network::SiteIndexNetwork<V, T::Index>,
    gap_site_indices: &HashMap<V, Vec<(T::Index, T::Index)>>,
    input_mappings: HashMap<V, Vec<IndexMapping<T::Index>>>,
    output_mappings: HashMap<V, Vec<IndexMapping<T::Index>>>,
) -> Result<LinearOperator<T, V>>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq + std::fmt::Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    compose_operator_along_state_paths_with(
        operator,
        state_network,
        gap_site_indices,
        input_mappings,
        output_mappings,
        &mut GlobalComposeOps,
    )
}

// INVARIANT: matches `compose_operator_along_state_paths`'s `gap_site_indices` map signature.
#[allow(clippy::type_complexity)]
fn compose_operator_along_state_paths_with<T, V>(
    operator: &LinearOperator<T, V>,
    state_network: &crate::site_index_network::SiteIndexNetwork<V, T::Index>,
    gap_site_indices: &HashMap<V, Vec<(T::Index, T::Index)>>,
    input_mappings: HashMap<V, Vec<IndexMapping<T::Index>>>,
    output_mappings: HashMap<V, Vec<IndexMapping<T::Index>>>,
    ops: &mut impl ComposeOps<T>,
) -> Result<LinearOperator<T, V>>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq + std::fmt::Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let op_nodes: HashSet<V> = operator.node_names();
    let mut tensors_by_node: HashMap<V, T> = HashMap::new();
    // The composed network takes the operator's common scalar type.
    let complex = any_complex_operator(&[operator]);

    let mut state_node_names: Vec<V> = state_network.node_names().into_iter().cloned().collect();
    state_node_names.sort();

    for node in &state_node_names {
        if op_nodes.contains(node) {
            let node_idx = operator.mpo.node_index(node).ok_or_else(|| {
                anyhow::anyhow!(
                    "compose_operator_along_state_paths: missing node {:?}",
                    node
                )
            })?;
            let tensor = operator.mpo.tensor(node_idx).ok_or_else(|| {
                anyhow::anyhow!(
                    "compose_operator_along_state_paths: missing tensor for {:?}",
                    node
                )
            })?;
            tensors_by_node.insert(node.clone(), ops.in_common_dtype(tensor.clone(), complex)?);
        } else {
            let index_pairs = gap_site_indices.get(node).ok_or_else(|| {
                anyhow::anyhow!(
                    "compose_operator_along_state_paths: missing gap indices for {:?}",
                    node
                )
            })?;
            let input_indices: Vec<T::Index> = index_pairs.iter().map(|(i, _)| i.clone()).collect();
            let output_indices: Vec<T::Index> =
                index_pairs.iter().map(|(_, o)| o.clone()).collect();
            let tensor = ops
                .identity_factor(&input_indices, &output_indices, complex)
                .with_context(|| {
                    format!(
                        "compose_operator_along_state_paths: failed to build identity for gap {:?}",
                        node
                    )
                })?;
            tensors_by_node.insert(node.clone(), tensor);
        }
    }

    let mut op_edges: Vec<(V, V)> = operator.mpo.site_index_network().edges().collect();
    op_edges.sort();
    let mut used_state_edges: HashSet<(V, V)> = HashSet::new();

    for (node_a, node_b) in op_edges {
        let idx_a = state_network.node_index(&node_a).ok_or_else(|| {
            anyhow::anyhow!(
                "compose_operator_along_state_paths: missing state node {:?}",
                node_a
            )
        })?;
        let idx_b = state_network.node_index(&node_b).ok_or_else(|| {
            anyhow::anyhow!(
                "compose_operator_along_state_paths: missing state node {:?}",
                node_b
            )
        })?;
        let path = state_network.path_between(idx_a, idx_b).ok_or_else(|| {
            anyhow::anyhow!(
                "compose_operator_along_state_paths: no path between {:?} and {:?}",
                node_a,
                node_b
            )
        })?;
        if path.len() < 2 {
            continue;
        }

        let edge = operator.mpo.edge_between(&node_a, &node_b).ok_or_else(|| {
            anyhow::anyhow!(
                "compose_operator_along_state_paths: missing operator edge between {:?} and {:?}",
                node_a,
                node_b
            )
        })?;
        let bond = operator
            .mpo
            .bond_index(edge)
            .ok_or_else(|| {
                anyhow::anyhow!("compose_operator_along_state_paths: missing bond index")
            })?
            .clone();

        let mut chain_bonds = Vec::with_capacity(path.len() - 1);
        chain_bonds.push(bond.sim());
        for _ in 1..(path.len() - 1) {
            let next = chain_bonds[chain_bonds.len() - 1].sim();
            chain_bonds.push(next);
        }

        let start_name = state_network
            .node_name(path[0])
            .ok_or_else(|| anyhow::anyhow!("compose_operator_along_state_paths: missing start"))?
            .clone();
        let end_name = state_network
            .node_name(path[path.len() - 1])
            .ok_or_else(|| anyhow::anyhow!("compose_operator_along_state_paths: missing end"))?
            .clone();

        {
            let tensor = tensors_by_node.get_mut(&start_name).ok_or_else(|| {
                anyhow::anyhow!(
                    "compose_operator_along_state_paths: missing tensor for {:?}",
                    start_name
                )
            })?;
            *tensor = tensor.replaceind(&bond, &chain_bonds[0]).with_context(|| {
                format!(
                    "compose_operator_along_state_paths: failed to reroute bond at {:?}",
                    start_name
                )
            })?;
        }
        {
            let tensor = tensors_by_node.get_mut(&end_name).ok_or_else(|| {
                anyhow::anyhow!(
                    "compose_operator_along_state_paths: missing tensor for {:?}",
                    end_name
                )
            })?;
            let last_bond = &chain_bonds[chain_bonds.len() - 1];
            *tensor = tensor.replaceind(&bond, last_bond).with_context(|| {
                format!(
                    "compose_operator_along_state_paths: failed to reroute bond at {:?}",
                    end_name
                )
            })?;
        }

        for i in 1..(path.len() - 1) {
            let mid_name = state_network
                .node_name(path[i])
                .ok_or_else(|| anyhow::anyhow!("compose_operator_along_state_paths: missing mid"))?
                .clone();
            let delta = ops
                .identity_factor(
                    std::slice::from_ref(&chain_bonds[i - 1]),
                    std::slice::from_ref(&chain_bonds[i]),
                    complex,
                )
                .with_context(|| {
                    format!(
                        "compose_operator_along_state_paths: failed to build bridge at {:?}",
                        mid_name
                    )
                })?;
            let tensor = tensors_by_node.get_mut(&mid_name).ok_or_else(|| {
                anyhow::anyhow!(
                    "compose_operator_along_state_paths: missing tensor for {:?}",
                    mid_name
                )
            })?;
            *tensor = ops.outer_product(tensor, &delta).with_context(|| {
                format!(
                    "compose_operator_along_state_paths: failed to attach bridge at {:?}",
                    mid_name
                )
            })?;
        }

        for window in path.windows(2) {
            let a = state_network
                .node_name(window[0])
                .ok_or_else(|| {
                    anyhow::anyhow!("compose_operator_along_state_paths: missing path node")
                })?
                .clone();
            let b = state_network
                .node_name(window[1])
                .ok_or_else(|| {
                    anyhow::anyhow!("compose_operator_along_state_paths: missing path node")
                })?
                .clone();
            let edge_key = if a <= b { (a, b) } else { (b, a) };
            used_state_edges.insert(edge_key);
        }
    }

    let mut state_edges: Vec<(V, V)> = state_network.edges().collect();
    state_edges.sort();
    for (node_a, node_b) in state_edges {
        let edge_key = if node_a <= node_b {
            (node_a.clone(), node_b.clone())
        } else {
            (node_b.clone(), node_a.clone())
        };
        if used_state_edges.contains(&edge_key) {
            continue;
        }
        let (link_a, link_b) = T::Index::create_dummy_link_pair();
        let ones_a = ops.ones(std::slice::from_ref(&link_a)).with_context(|| {
            format!(
                "compose_operator_along_state_paths: failed to create dummy link tensor for {:?}",
                node_a
            )
        })?;
        let ones_b = ops.ones(std::slice::from_ref(&link_b)).with_context(|| {
            format!(
                "compose_operator_along_state_paths: failed to create dummy link tensor for {:?}",
                node_b
            )
        })?;

        let tensor_a = tensors_by_node.get_mut(&node_a).ok_or_else(|| {
            anyhow::anyhow!(
                "compose_operator_along_state_paths: missing tensor for {:?}",
                node_a
            )
        })?;
        *tensor_a = ops.outer_product(tensor_a, &ones_a).with_context(|| {
            format!(
                "compose_operator_along_state_paths: failed to attach dummy link at {:?}",
                node_a
            )
        })?;

        let tensor_b = tensors_by_node.get_mut(&node_b).ok_or_else(|| {
            anyhow::anyhow!(
                "compose_operator_along_state_paths: missing tensor for {:?}",
                node_b
            )
        })?;
        *tensor_b = ops.outer_product(tensor_b, &ones_b).with_context(|| {
            format!(
                "compose_operator_along_state_paths: failed to attach dummy link at {:?}",
                node_b
            )
        })?;
    }

    let tensors: Vec<T> = state_node_names
        .iter()
        .map(|node| {
            tensors_by_node.get(node).cloned().ok_or_else(|| {
                anyhow::anyhow!(
                    "compose_operator_along_state_paths: missing tensor for {:?}",
                    node
                )
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let mpo = TreeTN::from_tensors(tensors, state_node_names.clone())
        .context("compose_operator_along_state_paths: failed to create TreeTN")?;

    Ok(LinearOperator::new_multi(
        mpo,
        input_mappings,
        output_mappings,
    )?)
}

/// Transform state's site indices to operator's input indices.
pub(super) fn transform_state_to_input<T, V>(
    operator: &LinearOperator<T, V>,
    state: &TreeTN<T, V>,
) -> Result<TreeTN<T, V>>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let mut result = state.clone();

    for (node, mappings) in operator.input_mappings() {
        for mapping in mappings {
            // Replace true_index with internal_index in the state
            result = result
                .replaceind(&mapping.true_index, &mapping.internal_index)
                .with_context(|| format!("Failed to transform input index at node {:?}", node))?;
        }
    }

    Ok(result)
}

/// Transform operator's output indices to true output indices.
pub(super) fn transform_output_to_true<T, V>(
    operator: &LinearOperator<T, V>,
    mut result: TreeTN<T, V>,
) -> Result<TreeTN<T, V>>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    for (node, mappings) in operator.output_mappings() {
        for mapping in mappings {
            // Replace internal_index with true_index in the result
            result = result
                .replaceind(&mapping.internal_index, &mapping.true_index)
                .with_context(|| format!("Failed to transform output index at node {:?}", node))?;
        }
    }

    Ok(result)
}

// ============================================================================
// TensorIndex implementation for LinearOperator
// ============================================================================

impl<T, V> TensorErrorType for LinearOperator<T, V>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq + std::fmt::Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    type Error = crate::TreeTNOperationError;
}

impl<T, V> TensorIndex for LinearOperator<T, V>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq + std::fmt::Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    type Index = T::Index;

    /// Return all external indices (true input and output indices).
    fn external_indices(&self) -> Vec<Self::Index> {
        let mut result: Vec<Self::Index> = self
            .input_mapping
            .values()
            .flat_map(|mappings| mappings.iter().map(|m| m.true_index.clone()))
            .collect();
        result.extend(
            self.output_mapping
                .values()
                .flat_map(|mappings| mappings.iter().map(|m| m.true_index.clone())),
        );
        result
    }

    fn num_external_indices(&self) -> usize {
        self.input_mapping.values().map(Vec::len).sum::<usize>()
            + self.output_mapping.values().map(Vec::len).sum::<usize>()
    }

    /// Replace an external index (true index) in this operator.
    ///
    /// This updates the mapping but does NOT modify the internal MPO tensors.
    fn replaceind(
        &self,
        old_index: &Self::Index,
        new_index: &Self::Index,
    ) -> std::result::Result<Self, Self::Error> {
        // Validate dimension match
        if old_index.dim() != new_index.dim() {
            return Err(anyhow::anyhow!(
                "Index space mismatch: cannot replace index with dimension {} with index of dimension {}",
                old_index.dim(),
                new_index.dim()
            )
            .into());
        }

        let mut result = self.clone();
        let mut found = false;

        // Check input mappings
        for mappings in result.input_mapping.values_mut() {
            for mapping in mappings {
                if mapping.true_index == *old_index && mapping.true_index.dim() == old_index.dim() {
                    mapping.true_index = new_index.clone();
                    found = true;
                }
            }
        }

        // Check output mappings
        for mappings in result.output_mapping.values_mut() {
            for mapping in mappings {
                if mapping.true_index == *old_index && mapping.true_index.dim() == old_index.dim() {
                    mapping.true_index = new_index.clone();
                    found = true;
                }
            }
        }

        if found {
            return Ok(result);
        }

        Err(anyhow::anyhow!(
            "Index {:?} not found in LinearOperator mappings",
            old_index.id()
        )
        .into())
    }

    /// Replace multiple external indices as one simultaneous batch.
    ///
    /// Every mapping is matched against a single old-to-new map built from the
    /// whole batch, so `[a, b] -> [b, a]` swaps the two true indices instead of
    /// collapsing both onto `a`.
    ///
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError`] when the slices differ in length, when a
    /// source is repeated, when a pair changes the dimension, when a source is
    /// absent from both the input and the output mappings, when a target is
    /// repeated, or when a target is already a true index of this operator and is
    /// not itself replaced by this batch. The whole batch is validated before
    /// anything is renamed.
    fn replace_indices(
        &self,
        old_indices: &[Self::Index],
        new_indices: &[Self::Index],
    ) -> std::result::Result<Self, Self::Error> {
        if old_indices.len() != new_indices.len() {
            return Err(anyhow::anyhow!(
                "Length mismatch: {} old indices, {} new indices",
                old_indices.len(),
                new_indices.len()
            )
            .into());
        }
        let present: Vec<Self::Index> = self
            .input_mapping
            .values()
            .chain(self.output_mapping.values())
            .flatten()
            .map(|mapping| mapping.true_index.clone())
            .collect();
        // Index equality ignores `dim`, so every membership test below also
        // compares dimensions, as `replaceind` does.
        let holds = |index: &Self::Index| {
            present
                .iter()
                .any(|other| other == index && other.dim() == index.dim())
        };
        let mut replacement_map = HashMap::with_capacity(old_indices.len());
        for (old, new) in old_indices.iter().zip(new_indices.iter()) {
            if old.dim() != new.dim() {
                return Err(anyhow::anyhow!(
                    "Index space mismatch: cannot replace index with dimension {} with index of dimension {}",
                    old.dim(),
                    new.dim()
                )
                .into());
            }
            if replacement_map.insert(old.clone(), new.clone()).is_some() {
                return Err(anyhow::anyhow!(
                    "Duplicate old index {:?} in LinearOperator::replace_indices",
                    old.id()
                )
                .into());
            }
            if !holds(old) {
                return Err(anyhow::anyhow!(
                    "Index {:?} not found in LinearOperator mappings",
                    old.id()
                )
                .into());
            }
        }
        let mut target_set = HashSet::with_capacity(new_indices.len());
        for new in new_indices {
            if !target_set.insert(new) {
                return Err(anyhow::anyhow!(
                    "Duplicate target index {:?} in LinearOperator::replace_indices",
                    new.id()
                )
                .into());
            }
            if holds(new) && !replacement_map.contains_key(new) {
                return Err(anyhow::anyhow!(
                    "Target index {:?} is already a true index of this LinearOperator and is not replaced by this batch",
                    new.id()
                )
                .into());
            }
        }

        let mut result = self.clone();
        for mappings in result
            .input_mapping
            .values_mut()
            .chain(result.output_mapping.values_mut())
        {
            for mapping in mappings {
                if let Some((source, new_index)) =
                    replacement_map.get_key_value(&mapping.true_index)
                {
                    // Index equality ignores `dim`, so keep `replaceind`'s guard.
                    if source.dim() != mapping.true_index.dim() {
                        continue;
                    }
                    mapping.true_index = new_index.clone();
                }
            }
        }

        Ok(result)
    }
}

// ============================================================================
// Arc-based CoW wrapper for LinearOperator
// ============================================================================

/// LinearOperator with Arc-based Copy-on-Write semantics.
///
/// This wrapper uses `Arc` for the internal MPO to enable cheap cloning
/// and efficient sharing. When mutation is needed, `make_mut` performs
/// a clone only if there are other references.
#[derive(Debug, Clone)]
pub struct ArcLinearOperator<T, V>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    /// The MPO with internal index IDs (wrapped in Arc for CoW)
    pub mpo: Arc<TreeTN<T, V>>,
    /// Input index mappings: node -> [(true s_in, internal s_in_tmp)].
    pub input_mapping: HashMap<V, Vec<IndexMapping<T::Index>>>,
    /// Output index mappings: node -> [(true s_out, internal s_out_tmp)].
    pub output_mapping: HashMap<V, Vec<IndexMapping<T::Index>>>,
}

impl<T, V> ArcLinearOperator<T, V>
where
    T: TensorLike,
    T::Index: IndexLike + Clone,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    /// Create from an existing LinearOperator.
    pub fn from_linear_operator(op: LinearOperator<T, V>) -> Self {
        Self {
            mpo: Arc::new(op.mpo),
            input_mapping: op.input_mapping,
            output_mapping: op.output_mapping,
        }
    }

    /// Create a new ArcLinearOperator.
    pub fn new(
        mpo: TreeTN<T, V>,
        input_mapping: HashMap<V, IndexMapping<T::Index>>,
        output_mapping: HashMap<V, IndexMapping<T::Index>>,
    ) -> Self {
        let input_mapping = input_mapping
            .into_iter()
            .map(|(node, mapping)| (node, vec![mapping]))
            .collect();
        let output_mapping = output_mapping
            .into_iter()
            .map(|(node, mapping)| (node, vec![mapping]))
            .collect();
        Self {
            mpo: Arc::new(mpo),
            input_mapping,
            output_mapping,
        }
    }

    /// Create a new ArcLinearOperator with possibly multiple mappings per node.
    pub fn new_multi(
        mpo: TreeTN<T, V>,
        input_mapping: HashMap<V, Vec<IndexMapping<T::Index>>>,
        output_mapping: HashMap<V, Vec<IndexMapping<T::Index>>>,
    ) -> Self {
        Self {
            mpo: Arc::new(mpo),
            input_mapping,
            output_mapping,
        }
    }

    /// Get a mutable reference to the MPO, cloning if necessary.
    ///
    /// This implements Copy-on-Write semantics: if this is the only reference,
    /// no copy is made. If there are other references, the MPO is cloned first.
    pub fn mpo_mut(&mut self) -> &mut TreeTN<T, V> {
        Arc::make_mut(&mut self.mpo)
    }

    /// Get an immutable reference to the MPO.
    pub fn mpo(&self) -> &TreeTN<T, V> {
        &self.mpo
    }

    /// Convert back to a LinearOperator (unwraps Arc if possible).
    pub fn into_linear_operator(self) -> LinearOperator<T, V> {
        LinearOperator {
            mpo: Arc::try_unwrap(self.mpo).unwrap_or_else(|arc| (*arc).clone()),
            input_mapping: self.input_mapping,
            output_mapping: self.output_mapping,
        }
    }

    /// Get input mapping for a node.
    pub fn get_input_mapping(&self, node: &V) -> Option<&IndexMapping<T::Index>> {
        self.input_mapping
            .get(node)
            .and_then(|mappings| mappings.first())
    }

    /// Get output mapping for a node.
    pub fn get_output_mapping(&self, node: &V) -> Option<&IndexMapping<T::Index>> {
        self.output_mapping
            .get(node)
            .and_then(|mappings| mappings.first())
    }

    /// Get all input mappings for a node.
    pub fn get_input_mappings(&self, node: &V) -> Option<&[IndexMapping<T::Index>]> {
        self.input_mapping.get(node).map(Vec::as_slice)
    }

    /// Get all output mappings for a node.
    pub fn get_output_mappings(&self, node: &V) -> Option<&[IndexMapping<T::Index>]> {
        self.output_mapping.get(node).map(Vec::as_slice)
    }

    /// Get all input mappings.
    pub fn input_mappings(&self) -> &HashMap<V, Vec<IndexMapping<T::Index>>> {
        &self.input_mapping
    }

    /// Get all output mappings.
    pub fn output_mappings(&self) -> &HashMap<V, Vec<IndexMapping<T::Index>>> {
        &self.output_mapping
    }

    /// Get node names covered by this operator.
    pub fn node_names(&self) -> HashSet<V> {
        self.mpo
            .site_index_network()
            .node_names()
            .into_iter()
            .cloned()
            .collect()
    }
}

mod image_norm;
pub use image_norm::linear_operator_image_norm_squared_on_session;

#[cfg(test)]
mod tests;
