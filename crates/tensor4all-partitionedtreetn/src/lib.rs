#![warn(missing_docs)]
#![doc = include_str!("../README.md")]

//! Partitioned Tree Tensor Network subdomains for tensor4all.
//!
//! This crate provides [`Projector`], [`SubDomainTreeTN`], and
//! [`PartitionedTreeTN`] patch algebra, including TreeTN-general adaptive
//! patching. Stored patch data is eagerly masked, and partition metadata is
//! validated transactionally.
//!
//! [`adaptive_interpolation::patched_interpolate`] builds a partition directly
//! from a function: it runs any engine implementing
//! [`TreeInterpolator`](tensor4all_treetn::interpolation::TreeInterpolator)
//! (for example `tensor4all_treetci::TreeTciInterpolator`) patch by patch and
//! splits the patches that cannot be accepted. The accuracy requirement is an
//! [`ErrorNorm`] with an [`ErrorTolerance`]: by default the L2 error over the
//! whole domain, measured by the driver itself (a certificate where patches
//! are exact or measured exhaustively, up to a calibrated, not proven,
//! rounding model; a statistical estimate where they are sampled, with the
//! audit on, and otherwise only an acceptance statistic), or the M2 sampled
//! max-norm criterion of the engine. Sampled measurements, audits included,
//! can miss a localized feature that enters a patch only through a corner or
//! an edge; only a certified result is a guarantee. Optional bounds in
//! generalized bits (one per active site) set a minimum patch size, which
//! retains a failing patch reported as not meeting its tolerance, and accept
//! small patches that reach the bond cap. The crate depends on the engine
//! trait only, not on an engine crate.
//!
//! The representation follows the partitioned tensor-network approach used by
//! [PartitionedMPSs.jl](https://github.com/tensor4all/PartitionedMPSs.jl) and
//! the adaptive patching literature. The patch queue of the adaptive
//! interpolation driver derives from TCIAlgorithms.jl (MIT) through the chain
//! driver of the retired `tensor4all-partitionedtt` crate (removed in #915 D3);
//! see the notice in [`adaptive_interpolation`] and
//! `LICENSE-TCIALGORITHMS-MIT`.

pub mod adaptive_interpolation;
mod error;
mod error_norm;
mod linsolve;
mod lpt;
mod partitioned_tree_tn;
mod patching;
mod projector;
pub mod reconstruction;
mod subdomain_tree_tn;

pub use error::{PartitionedTreeTNError, Result};
pub use error_norm::{ErrorNorm, ErrorTolerance, L2Reference};
pub use linsolve::{
    linsolve_route, partitioned_linsolve, partitioned_linsolve_on_lanes,
    partitioned_linsolve_on_session, LinsolveRoute, PartitionedLinsolveResult,
};
pub use partitioned_tree_tn::{
    patch_distances_borrowed, patch_distances_borrowed_on_lanes, truncate_adaptive_on_lanes,
    truncate_adaptive_on_session, truncate_adaptive_with_budget_sites_on_lanes,
    truncate_adaptive_with_budget_sites_on_session, truncate_adaptive_with_reference_on_lanes,
    truncate_adaptive_with_report_on_lanes, truncate_adaptive_with_report_on_session,
    ApproximateGroupSum, DerivationKind, DerivedRegion, DerivedTag, GroupSum, KeySet,
    PartitionTruncationReport, PartitionedContractionOptions, PartitionedSumOptions,
    PartitionedTreeTN, PatchTruncation, AUTOMATIC_REFINEMENT_LIMIT, DEFAULT_GROUP_SUM_LIMIT_BYTES,
};
pub use patching::{
    add_with_patching, add_with_patching_with_report, contract_adaptive,
    contract_adaptive_selected, contract_adaptive_with_report, truncate_adaptive,
    truncate_adaptive_with_budget_sites, truncate_adaptive_with_reference, BudgetAllocation,
    PatchCapRecord, PatchSplitStrategy, PatchingOptions, PatchingReport,
};
pub use projector::Projector;
pub use subdomain_tree_tn::SubDomainTreeTN;

pub use hataori_tenferro::TenferroLanes;
pub use tensor4all_core::{DynIndex, IdxTensor};
pub use tensor4all_treetn::{ExactSum, PairwiseSumOrder, SiteIndexNetwork, SumEngine, TreeTN};
