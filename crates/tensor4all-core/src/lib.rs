#![warn(missing_docs)]
//! Core tensor operations and types for tensor4all-rs.
//!
//! This crate provides the foundational types and operations for tensor networks:
//!
//! - **Index types**: [`DynIndex`], [`Index`], [`DynId`] for tensor indices
//! - **Tag sets**: [`TagSet`], [`TagSetLike`] for metadata tagging
//! - **Tensors**: [`IdxTensor`] for dynamic-rank dense tensors
//! - **Operations**: Contraction, SVD, QR decomposition, factorization
//!
//! # Example
//!
//! ```
//! use tensor4all_core::{Index, DynIndex, IdxTensor};
//!
//! // Create indices with dynamic identity
//! let i = Index::new_dyn(2);
//! let j = Index::new_dyn(3);
//!
//! // Create a tensor
//! let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
//! let t = IdxTensor::from_dense(vec![i.clone(), j.clone()], data).unwrap();
//! ```

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

pub mod prelude;

pub mod chain_compression;
pub use chain_compression::{
    compress_chain_cores_mut, compress_chain_lu_mut, compress_chain_lu_observed,
    compress_chain_lu_on_session, compress_chain_lu_on_session_observed, ChainCompressionError,
    ChainCore, ChainLuFactorization, ChainLuOptions, ChainSweepStep,
};

pub mod col_major_array;
pub use col_major_array::{ColMajorArray, ColMajorArrayMut, ColMajorArrayRef};

// Common (tags, utilities, scalar)
/// Dynamic scalar compatibility wrapper built on rank-0 `IdxTensor`.
pub mod any_scalar;
mod diagnostics;
pub mod global_default;
mod implicit_route;
/// Bit-packed integer keys for multi-index maps.
pub mod index_key;
pub mod index_like;
pub mod scalar;
/// Stack-allocated fixed-capacity string types for ITensors.jl compatibility.
pub mod smallstring;
/// Tag set types for tensor metadata.
pub mod tagset;
pub mod truncation;

/// Shared element-count budget for dense materialization in production paths.
pub mod dense_budget;
pub use dense_budget::{DenseBudgetError, DenseElementBudget, DEFAULT_MAX_DENSE_ELEMENTS};

// TCI substrate absorbed from tensor4all-tcicore (dissolved, #639): matrix
// cross interpolation (LU/LUCI/ACA), common scalar trait, floating-zone
// pivot search, caching, and index sets.
pub mod cached_function;
pub mod error;
pub mod floating_zone;
pub mod indexset;
mod matrix_luci;
pub mod matrixaca;
pub mod matrixlu;
pub mod matrixluci;
pub mod traits;

pub use self::matrixluci::MatrixLuciScalar;
pub use cached_function::cache_key::CacheKey;
pub use cached_function::error::CacheKeyError;
pub use cached_function::index_int::IndexInt;
pub use cached_function::multi_index_cache::{
    CachedBatchError, LeftSide, MultiIndexCache, RightSide, SideKeys, DEFAULT_RETAINED_BYTE_LIMIT,
};
pub use cached_function::CachedFunction;
pub use error::{MatrixCIError, Result};
pub use floating_zone::{
    floating_zone_walk, floating_zone_walk_with_initial_error, FloatingZoneError,
};
pub use indexset::{IndexSet, LocalIndex, MultiIndex};
#[doc(hidden)]
pub use matrix_luci::matrix_luci_factors_from_blocks_seeded;
pub use matrix_luci::{
    matrix_luci_factors_from_blocks, matrix_luci_factors_from_matrix,
    matrix_luci_factors_from_matrix_owned, matrix_luci_factors_from_matrix_owned_in,
    matrix_luci_factors_from_matrix_owned_on_session,
    matrix_luci_factors_from_matrix_owned_with_rank_selection,
    matrix_luci_factors_from_matrix_owned_with_rank_selection_on_session,
    matrix_luci_factors_working_bytes, matrix_luci_row_interpolation_owned_in,
    matrix_luci_row_interpolation_owned_on_session, MatrixLUCI, MatrixLuciFactors,
    MatrixLuciRowInterpolation,
};
pub use matrixaca::MatrixACA;
pub use matrixlu::{rrlu, rrlu_mut, rrlu_pivots, RrLU, RrLUOptions, RrLUPivots};
pub use scalar::Scalar;
pub use traits::AbstractMatrixCI;

pub use scalar::Scalar as CommonScalar;

// Default concrete type implementations (index, tensor, linalg, etc.)
pub mod defaults;

// Backwards compatibility: re-export defaults submodules as top-level modules
// This allows `tensor4all_core::index::...` to work
pub use defaults::index;

pub use defaults::{DefaultIndex, DefaultTagSet, DynId, DynIndex, Index, TagSet};
pub use index_like::{sort_indices_deterministic, ConjState, IndexLike};

/// Index operations (replacement, set operations, contraction preparation).
pub mod index_ops;
pub use index_ops::{
    check_unique_indices, common_ind_positions, common_inds, has_common_inds, has_inds, hasind,
    noncommon_inds, replace_indices, replace_indices_mut, union_inds, unique_inds,
    ReplaceIndsError,
};
pub use smallstring::{SmallChar, SmallString, SmallStringError};
pub use tagset::{Tag, TagSetError, TagSetLike};

// Tensor (storage, tensor types)
pub mod tensor_index;
pub mod tensor_like;

pub use tensor_index::{TensorErrorType, TensorIndex};

// Krylov subspace methods (GMRES, etc.)
pub mod krylov;
#[doc(hidden)]
pub mod random_probe;
pub mod randomized;
pub use randomized::{
    randomized_range, randomized_range_in, randomized_range_on_session, randomized_svd,
    RangeOptions, RsvdOptions, RsvdResult, RsvdTimings,
};

// Block tensor for block matrix GMRES
pub mod block_tensor;

// Backwards compatibility: re-export defaults::idx_tensor as tensor
pub use defaults::idx_tensor as tensor;

pub use any_scalar::{AnyScalar, AnyScalarError};
pub use defaults::idx_tensor::{
    compute_permutation_from_indices, diag_idx_tensor, unfold_split, CompactLayout, IdxTensor,
    IdxTensorError, StructuredSelectorError, TensorStorageError,
};
#[cfg(feature = "tenferro-cuda")]
pub use defaults::IdxTensorCudaError;
pub use tensor4all_tensorbackend::ExecutionContext;
pub use tensor4all_tensorbackend::TensorElement;

/// Transitional bridges for context-free library code in downstream crates.
///
/// Migration aid for tensor4all-rs#1376, not API: each call site is still on
/// the process-global route and is removed with it. With `global-defaults` a
/// bridge returns the process-global state; without it, it refuses.
#[doc(hidden)]
pub mod legacy {
    pub use crate::implicit_route::*;
}
pub use tensor4all_tensorbackend::{
    print_and_reset_native_einsum_profile, reset_native_einsum_profile,
};
#[cfg(feature = "tenferro-cuda")]
pub use tensor4all_tensorbackend::{CudaExecutionContext, CudaExecutionContextError, CUDA_ORDINAL};
pub use tensor_like::{
    Canonical, DirectSumResult, FactorizeAlg, FactorizeError, FactorizeOptions, FactorizeResult,
    LinearizationOrder, ProbeBatchGrowth, TensorConstructionLike, TensorContractionLike,
    TensorFactorizationLike, TensorLike, TensorVectorSpace, TensorVectorSpaceError,
};

pub use defaults::contract::{
    contract, contract_pair, contract_pair_with_operand_options, contract_pair_with_options,
    contract_with_options, outer_product, print_and_reset_contract_profile, reset_contract_profile,
    tensordot, ContractionOptions, PairwiseContractionOptions, PreparedContraction,
};
pub use defaults::idx_tensor::{
    print_and_reset_pairwise_contract_profile, reset_pairwise_contract_profile,
};
pub use defaults::{
    axpby_on_session, concatenate_along_index_on_session, conj_on_session,
    contract_pair_on_session, contract_with_options_on_session, dense_values_on_session,
    factorize_src_batch_on_session, fuse_indices_on_session, grow_src_batch_on_session,
    index_select_on_session, inner_product_on_session, norm_on_session, norm_squared_on_session,
    permute_indices_on_session, permute_on_session, scale_on_session, select_indices_on_session,
    src_batch_error_estimate_on_session, stack_along_new_index_on_session,
    structured_identity_tensor, structured_outer_product_ones, sum_on_session,
};

// Re-export linear algebra modules from defaults for backwards compatibility
// This allows `tensor4all_core::svd::...`, `tensor4all_core::qr::...`, etc.
pub mod direct_sum {
    //! Re-export of direct sum operations.
    pub use crate::defaults::direct_sum::*;
}
pub mod factorize {
    //! Re-export of factorization operations.
    pub use crate::defaults::factorize::*;
}
pub mod qr {
    //! Re-export of QR decomposition operations.
    pub use crate::defaults::qr::*;
}
pub mod svd {
    //! Re-export of SVD decomposition operations.
    pub use crate::defaults::svd::{
        default_svd_truncation_policy, set_default_svd_truncation_policy, svd, svd_with,
        svd_with_in, SvdError, SvdOptions,
    };
}

// Re-export linear algebra items for top-level access
pub use defaults::direct_sum::{
    direct_sum, direct_sum_many, direct_sum_many_on_session, direct_sum_on_session,
};
#[doc(hidden)]
pub use defaults::factorize::factorize_svd_with_rank_on_session;
pub use defaults::factorize::{
    factorize, factorize_full_rank, factorize_full_rank_in, factorize_full_rank_on_session,
    factorize_in, factorize_on_session, factorize_with_rng, factorize_with_rng_in,
    factorize_with_rng_on_session,
};
pub use defaults::qr::{
    default_qr_rtol, qr, qr_with, qr_with_on_session, set_default_qr_rtol, QrError, QrOptions,
};
pub use defaults::svd::{
    default_svd_truncation_policy, set_default_svd_truncation_policy, svd, svd_with, SvdError,
    SvdOptions,
};

// Global default and truncation utilities
pub use global_default::{GlobalDefault, InvalidRtolError};
pub use truncation::{
    validate_svd_truncation_options, DecompositionAlg, DiscardedNorm, InvalidThresholdError,
    SingularValueMeasure, SvdTruncationOptionsError, SvdTruncationPolicy, ThresholdScale,
    TruncationRule,
};
