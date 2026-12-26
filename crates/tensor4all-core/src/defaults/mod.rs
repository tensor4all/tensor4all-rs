//! Default concrete type implementations.
//!
//! This module provides the default concrete types for tensor network operations:
//!
//! - [`DynId`]: Runtime identity (UUID-based unique identifier)
//! - [`TagSet`]: Tag set for metadata (Arc-wrapped for cheap cloning)
//! - [`Index`]: Generic index type (`Index<Id, Tags>`)
//! - [`DynIndex`]: Default index type (`Index<DynId, TagSet>`)
//! - [`IdxTensor`]: Dense tensor with dynamic rank
//!
//! Linear algebra operations:
//! - [`svd::svd`]: Singular Value Decomposition
//! - [`qr::qr`]: QR decomposition
//! - [`factorize::factorize`]: Unified factorization interface
//! - [`direct_sum::direct_sum`]: Direct sum of tensors
//!
//! These types are suitable for most tensor network applications and provide
//! a good balance of flexibility and performance.

#[cfg(feature = "tenferro-cuda")]
mod cuda;
/// Engine selection for the implicit and context-scoped eager frontends.
pub(crate) mod eager_session;
/// Dynamic-length tensor implementation.
pub mod idx_tensor;
pub mod index;

// Contraction
pub mod contract;
mod contract_session;

// Linear algebra modules
pub mod direct_sum;
pub mod factorize;
pub mod qr;
pub mod svd;

pub use contract::{
    contract, contract_pair, contract_pair_with_options, contract_with_options, outer_product,
    print_and_reset_contract_profile, reset_contract_profile, tensordot, ContractionOptions,
};
pub use contract_session::{
    axpby_on_session, concatenate_along_index_on_session, conj_on_session,
    contract_pair_on_session, contract_with_options_on_session, dense_values_on_session,
    factorize_src_batch_on_session, fuse_indices_on_session, grow_src_batch_on_session,
    index_select_on_session, inner_product_on_session, norm_on_session, norm_squared_on_session,
    permute_indices_on_session, permute_on_session, scale_on_session, select_indices_on_session,
    src_batch_error_estimate_on_session, stack_along_new_index_on_session,
    structured_identity_tensor, structured_outer_product_ones, sum_on_session,
};
#[cfg(feature = "tenferro-cuda")]
pub use cuda::{IdxTensorCudaError, PendingCudaIdxDownload};
pub use idx_tensor::{
    compute_permutation_from_indices, diag_idx_tensor, print_and_reset_pairwise_contract_profile,
    reset_pairwise_contract_profile, unfold_split, CompactLayout, IdxTensor, IdxTensorError,
    TensorStorageError,
};
pub use index::{DefaultIndex, DefaultTagSet, DynId, DynIndex, Index, TagSet};

// Re-export linear algebra functions and types
pub use direct_sum::{
    direct_sum, direct_sum_many, direct_sum_many_on_session, direct_sum_on_session,
};
pub use factorize::{
    factorize, Canonical, FactorizeAlg, FactorizeError, FactorizeOptions, FactorizeResult,
};
pub use qr::{default_qr_rtol, qr, qr_with, set_default_qr_rtol, QrError, QrOptions};
pub use svd::{svd, svd_with, SvdError, SvdOptions};
