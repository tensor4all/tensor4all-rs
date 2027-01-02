#![warn(missing_docs)]
//! Tree Tensor Network (TreeTN) library for tensor4all.
//!
//! This crate provides data structures and algorithms for working with tree tensor networks,
//! a generalization of matrix product states (MPS) to tree-shaped graphs. Tree tensor networks
//! are useful for representing quantum states and operators on systems with tree-like connectivity.
//!
//! # Key Types
//!
//! - [`TreeTN`]: The main tree tensor network type, parameterized by tensor and node name types.
//! - [`DefaultTreeTN`]: A convenient alias for `TreeTN<IdxTensor, NodeIndex>`.
//! - [`NamedGraph`]: A graph wrapper that maps node names to internal graph indices.
//! - [`interpolation`]: The engine-independent contract for interpolating a
//!   function on a tree ([`interpolation::TreeInterpolator`]).
//!
//! # Features
//!
//! - **Canonicalization**: Transform networks into canonical forms (unitary, LU, CI).
//! - **Truncation**: Compress networks using SVD-based truncation.
//! - **Contraction**: Contract two networks using zip-up, fit, or SRC algorithms.
//! - **Linear operators**: Apply and compose linear operators on tree tensor networks.
//! - **Linear solvers**: Solve linear systems involving tree tensor network operators.
//!
//! # Cargo features
//!
//! The default build has no features and no SimpleTT dependency.
//! Enable `simplett-bridge` explicitly for legacy SimpleTT conversions and the
//! chain insertion/removal helpers. Native chain construction and compression
//! are available without the bridge.

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

pub mod prelude;

mod algorithm;
#[cfg(feature = "tenferro-cuda")]
mod cuda;
// dyn_treetn.rs has been removed.
// TreeTN uses the `T: TensorLike` pattern, making a separate dyn wrapper unnecessary.
mod dmrg;
mod error;
mod gse;
pub mod interpolation;
mod link_index_network;
mod linsolve;
mod local_update_support;
mod named_graph;
mod node_name_network;
mod operator;
mod options;
mod random;
#[cfg(feature = "simplett-bridge")]
mod simplett_bridge;
mod site_index_network;
mod tdvp;
mod treetn;

pub use algorithm::{CanonicalForm, CompressionAlgorithm, ContractionAlgorithm};
#[cfg(feature = "tenferro-cuda")]
pub use cuda::{CudaTreeTNError, CudaTreeTNPendingDownload};
pub use dmrg::{dmrg, dmrg_with_treetn_operator, DmrgError, DmrgOptions, DmrgResult};
pub use error::{
    CertifiedApplyError, LinearOperatorIndexApplyError, LinearOperatorIndexBindingError,
    LinearOperatorTaggedApplyError, NumberedTagSelectionError, SelectedIndexContractionError,
    SrcErrorAboveLimit, SrcSumBelowRounding, TreeTNOperationError,
};
pub use gse::{
    global_subspace_expand, global_subspace_expand_with_references, gse_tdvp, GseError, GseOptions,
    GseResult, GseTdvpOptions, GseTdvpResult,
};
pub use treetn::contraction;
pub use treetn::contraction::{
    contract_in, contract_src_with_rng, contract_src_with_rng_in, SrcErrorCheck, SrcImageNorm,
    SrcOptions,
};

// dyn_treetn exports removed - use TreeTN<IdxTensor, V> directly
pub use link_index_network::LinkIndexNetwork;
pub use named_graph::NamedGraph;
pub use node_name_network::{CanonicalizeEdges, NodeNameNetwork};
pub use operator::{
    apply_linear_operator, apply_linear_operator_certified,
    apply_linear_operator_certified_to_indices,
    apply_linear_operator_certified_to_indices_on_session,
    apply_linear_operator_sum_to_indices_on_session, apply_linear_operator_to_indices,
    apply_linear_operator_to_indices_on_session,
    apply_linear_operator_to_indices_with_overlap_on_session,
    apply_linear_operator_to_numbered_tags, are_exclusive_operators, bind_linear_operator_indices,
    build_identity_operator_tensor, compose_exclusive_linear_operators,
    compose_exclusive_linear_operators_on_session, linear_operator_image_norm_squared_on_session,
    ApplyOptions, ArcLinearOperator, CertifiedApplication, CertifiedApplyOptions, IndexMapping,
    LinearOperator, Operator, OutputPlacement, StateOperatorNetwork,
};
pub use options::{CanonicalizationOptions, RestructureOptions, SplitOptions, TruncationOptions};
pub use random::{random_treetn, LinkSpace};
#[cfg(feature = "simplett-bridge")]
pub use simplett_bridge::{
    insert_onehot_site_in_treetn_chain, tensor_train_to_treetn, tensor_train_to_treetn_with_names,
    tensor_train_to_treetn_with_names_and_site_indices, treetn_to_tensor_train,
    weighted_remove_site_from_treetn_chain,
};
pub use site_index_network::SiteIndexNetwork;
pub use tdvp::{tdvp, tdvp_with_treetn_operator, TdvpError, TdvpOptions, TdvpResult};
#[cfg(feature = "diagnostics")]
pub use treetn::diagnostics;
pub use treetn::{
    // Local update
    apply_local_update_sweep,
    contract_fit,
    contract_fit_from_initial,
    contract_fit_from_initial_on_session,
    contract_fit_from_initial_with_report,
    contract_fit_from_initial_with_report_on_session,
    contract_fit_in,
    contract_fit_with_report,
    // Decomposition
    factorize_tensor_to_treetn,
    factorize_tensor_to_treetn_with,
    factorize_tensor_to_treetn_with_on_session,
    fit_sum,
    fit_sum_with_report,
    fit_sum_with_report_on_session,
    fix_and_remove_site,
    get_boundary_edges,
    hadamard,
    low_rank_initializer_tree_tn,
    partial_contract,
    partial_contract_to_site_network,
    sum_over_indices,
    weighted_sum_over_index_pairs,
    BoundaryEdge,
    CachedEvaluatorOptions,
    CachedEvaluatorPlan,
    CandidateEntries,
    CandidateInputError,
    CandidateSide,
    DensityMatrixSumResult,
    EvaluatedScalarKindMismatch,
    EvaluationHint,
    ExactSum,
    FitContractionReport,
    FitOptions,
    FitResidualReport,
    FitSumResult,
    FitTruncation,
    LocalTruncationReport,
    LocalTruncationStep,
    // Core type
    LocalUpdateStep,
    LocalUpdateSweepPlan,
    LocalUpdater,
    // Swap
    PairwiseSumOrder,
    PartialContractionSpec,
    PerAddCutoff,
    ScheduledSwapStep,
    SessionTruncateUpdater,
    SumEngine,
    SwapOptions,
    SwapSchedule,
    TreeTN,
    TreeTNCachedEvaluator,
    TreeTNEvaluator,
    TreeTopology,
    TruncateUpdater,
    TruncationReport,
    TruncationStep,
};

// Re-export linsolve types from new location
pub use linsolve::{
    relative_linear_system_residual, relative_linear_system_residual_on_session, square_linsolve,
    square_linsolve_on_session, EnvironmentCache, GmresToleranceMode, LinsolveOptions,
    LinsolveVerifyReport, LocalSolver, NetworkTopology, NodeVerifyDetail, ProjectedOperator,
    ProjectedState, ResidualCheck, ResidualCheckError, ResidualEnrichment,
    ResidualEnrichmentRangeError, SquareLinsolveResult, SquareLinsolveUpdater,
};

use petgraph::graph::NodeIndex;
use tensor4all_core::IdxTensor;

/// Default TreeTN type using IdxTensor as the tensor type.
///
/// This is the most common configuration for TreeTN, equivalent to:
/// ```
/// use tensor4all_treetn::DefaultTreeTN;
///
/// let tree: DefaultTreeTN = DefaultTreeTN::new();
/// assert_eq!(tree.node_count(), 0);
/// ```
///
/// Use this when you don't need custom tensor types.
pub type DefaultTreeTN<V = NodeIndex> = TreeTN<IdxTensor, V>;
