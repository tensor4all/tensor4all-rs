//! Error types for tree tensor cross interpolation operations.

use thiserror::Error;

/// Result type for tree-TCI operations.
pub type Result<T> = std::result::Result<T, TreeTciError>;

/// Error returned by tree tensor cross interpolation construction and
/// traversal operations.
///
/// # Remedies
/// - Tree-shape or topology failures: validate the tree structure (leaf
///   counts, ranks) before construction.
/// - Tolerance/termination failures: relax `rtol`/`max_bond_dim` or increase
///   the number of sweeps when convergence is not reached.
/// - Backend failures: the wrapped source chain identifies the failing stage.
/// - Start failures ([`Self::ZeroStart`], [`Self::NonFiniteStart`]): start from
///   other points, where the target is finite and not all zero.
/// - Cache failures ([`Self::CacheKey`]): run without memoization
///   (`evaluation_cache_bytes: None`), or with fewer or smaller sites.
///
/// New variants may be added in a minor release; a `match` needs a wildcard arm.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum TreeTciError {
    /// Invalid optimization configuration.
    #[error("invalid tree-TCI configuration: {message}")]
    InvalidConfiguration {
        /// Description of the invalid option value.
        message: String,
    },
    /// The tree graph is invalid (disconnected, missing vertices, or
    /// inconsistent edge structure).
    #[error("invalid tree-TCI graph: {message}")]
    InvalidGraph {
        /// Description of the invalid graph structure.
        message: String,
    },
    /// An index or batch coordinate is out of bounds.
    #[error("index out of bounds: {message}")]
    IndexOutOfBounds {
        /// Description of the invalid index.
        message: String,
    },
    /// Every starting pivot evaluated to zero, so the run has neither a
    /// scale nor a nonzero pivot to grow from.
    #[error("initial pivots must not all evaluate to zero")]
    ZeroStart,
    /// A starting pivot evaluated to a value with a non-finite component or a
    /// non-finite magnitude.
    #[error("initial pivot {pivot} evaluated to a non-finite value or magnitude")]
    NonFiniteStart {
        /// Position of the offending pivot in the list of starting pivots
        /// (the first one, when several are non-finite).
        pivot: usize,
    },
    /// The evaluation cache cannot be built for the tree's local dimensions.
    ///
    /// The memo keys every point, and every side of a site split, by an
    /// integer of a width the cache selects from the local dimensions. TreeTCI
    /// needs side keys, which only `u64` and `u128` keys provide, so an index
    /// space wider than 128 bits returns
    /// `CacheKeyError::SideKeyUnsupported`, and one wider than the cache's
    /// largest key returns `CacheKeyError::Overflow`. The limit is a property
    /// of [`MultiIndexCache`](tensor4all_core::MultiIndexCache), not of
    /// TreeTCI: to find it before a run, build a cache for the same local
    /// dimensions and check
    /// [`supports_side_keys`](tensor4all_core::MultiIndexCache::supports_side_keys).
    /// Returned only when memoization is enabled (`evaluation_cache_bytes` is
    /// `Some`), before the target is evaluated.
    #[error("tree-TCI evaluation cache cannot key this index space: {source}")]
    CacheKey {
        /// The cache's refusal.
        #[source]
        source: tensor4all_core::CacheKeyError,
    },
    /// An underlying construction, materialization, or backend operation
    /// failed.
    #[error("tree-TCI operation failed: {source}")]
    Operation {
        /// Original diagnostic, preserving the full source chain.
        #[source]
        source: anyhow::Error,
    },
}

impl From<anyhow::Error> for TreeTciError {
    fn from(source: anyhow::Error) -> Self {
        Self::Operation { source }
    }
}

impl From<tensor4all_core::IdxTensorError> for TreeTciError {
    fn from(source: tensor4all_core::IdxTensorError) -> Self {
        Self::Operation {
            source: anyhow::Error::new(source),
        }
    }
}

impl From<tensor4all_treetn::TreeTNOperationError> for TreeTciError {
    fn from(source: tensor4all_treetn::TreeTNOperationError) -> Self {
        Self::Operation {
            source: anyhow::Error::new(source),
        }
    }
}

#[cfg(test)]
mod tests;
