//! Operator composition for Tree Tensor Networks.
//!
//! This module provides traits and functions for working with operators on TreeTN states,
//! including composing multiple non-overlapping operators into a single operator.
//!
//! # Key Types
//!
//! - [`Operator`]: Trait for objects that can act as operators on tensor network states
//! - [`LinearOperator`]: MPO wrapper with index mapping for automatic transformations
//! - [`IndexMapping`]: Mapping between true site indices and internal MPO indices
//! - [`compose_exclusive_linear_operators`]: Compose non-overlapping LinearOperators into a single operator
//!
//! # Example
//!
//! ```
//! use tensor4all_core::{DynIndex, IndexLike};
//! use tensor4all_treetn::{apply_linear_operator, compose_exclusive_linear_operators, IndexMapping};
//!
//! let mapping = IndexMapping {
//!     true_index: DynIndex::new_dyn(2),
//!     internal_index: DynIndex::new_dyn(2),
//! };
//!
//! assert_eq!(mapping.true_index.dim(), mapping.internal_index.dim());
//! let _apply = apply_linear_operator::<tensor4all_core::IdxTensor, usize>;
//! let _compose = compose_exclusive_linear_operators::<tensor4all_core::IdxTensor, usize>;
//! ```

mod apply;
mod certified;
mod compose;
mod identity;
mod index_mapping;
mod linear_operator;
mod mapping_check;
pub(crate) use mapping_check::{held_index, HeldIndex};
mod placement;
mod state_network;

pub(crate) use apply::apply_linear_operator_on_session;
pub use apply::{
    apply_linear_operator, apply_linear_operator_sum_to_indices_on_session,
    apply_linear_operator_to_indices, apply_linear_operator_to_indices_on_session,
    apply_linear_operator_to_indices_with_overlap_on_session,
    apply_linear_operator_to_numbered_tags, bind_linear_operator_indices,
    linear_operator_image_norm_squared_on_session, ApplyOptions, ArcLinearOperator,
};
pub use certified::{
    apply_linear_operator_certified, apply_linear_operator_certified_to_indices,
    apply_linear_operator_certified_to_indices_on_session, CertifiedApplication,
    CertifiedApplyOptions,
};
pub use compose::{
    are_exclusive_operators, compose_exclusive_linear_operators,
    compose_exclusive_linear_operators_on_session,
};
pub use identity::build_identity_operator_tensor;
pub use index_mapping::IndexMapping;
pub use linear_operator::LinearOperator;
pub use placement::OutputPlacement;
pub use state_network::StateOperatorNetwork;

use std::collections::HashSet;
use std::fmt::Debug;
use std::hash::Hash;

use tensor4all_core::TensorLike;

use crate::SiteIndexNetwork;

/// Trait for operators that can act on tensor network states.
///
/// An operator has:
/// - A set of site indices it acts on
/// - A site index network describing its structure
///
/// This trait is used for composing multiple operators into a single operator
/// and for validating operator compatibility.
///
/// # Type Parameters
///
/// - `T`: Tensor type implementing `TensorLike`
/// - `V`: Node name type
pub trait Operator<T, V>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    /// Get all site indices this operator acts on.
    ///
    /// Returns the union of site indices across all nodes.
    fn site_indices(&self) -> HashSet<T::Index>;

    /// Get the site index network describing this operator's structure.
    ///
    /// The site index network contains:
    /// - Topology: which nodes connect to which
    /// - Site space: which site indices belong to each node
    fn site_index_network(&self) -> &SiteIndexNetwork<V, T::Index>;

    /// Get the set of node names this operator covers.
    ///
    /// Default implementation extracts node names from the site index network.
    fn node_names(&self) -> HashSet<V> {
        self.site_index_network()
            .node_names()
            .into_iter()
            .cloned()
            .collect()
    }
}
