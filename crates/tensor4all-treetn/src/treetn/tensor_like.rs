//! TensorIndex implementation and tensor capability boundaries for TreeTN.
//!
//! TreeTN implements TensorIndex and TensorVectorSpace, but not TensorLike.
//! The vector-space implementation lives in `vector_space`; its exact algebra
//! supports the core Krylov solvers without requiring dense materialization.
//!
//! ## TensorIndex (Implemented)
//!
//! TreeTN implements TensorIndex because index operations are well-defined:
//! - `external_indices()`: Returns all site (physical) indices
//! - `replaceind()` / `replace_indices()`: Replace indices in tensors and metadata
//!
//! ## TensorLike (NOT Implemented)
//!
//! TreeTN does NOT implement TensorLike because:
//! 1. **Unclear semantics**: What would `tensordot` between two TreeTNs mean?
//! 2. **Hidden costs**: Full contraction has exponential cost
//! 3. **Separation of concerns**: Dense tensors and TNs are fundamentally different
//!
//! ## Alternative API
//!
//! TreeTN provides its own methods instead:
//! - `site_indices()`: Returns physical indices (not bonds)
//! - `contract_to_tensor()`: Explicit method for full contraction (exponential cost)
//! - `contract_nodes()`: Graph operations for node contraction

use std::hash::Hash;

use tensor4all_core::{
    DynIndex, IdxTensor, IndexLike, LinearizationOrder, TensorErrorType, TensorIndex, TensorLike,
};

use crate::error::{NumberedTagSelectionError, TreeTNOperationError};

use super::TreeTN;

// ============================================================================
// TensorIndex implementation for TreeTN
// ============================================================================

impl<T, V> TensorErrorType for TreeTN<T, V>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
{
    type Error = crate::TreeTNOperationError;
}

impl<T, V> TensorIndex for TreeTN<T, V>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
{
    type Index = T::Index;

    /// Return all external (site/physical) indices from all nodes.
    ///
    /// Nodes are visited in [`TreeTN::node_names`] order, and each node's site
    /// legs follow the node tensor's own leg order
    /// ([`TreeTN::node_site_indices`]), so the result is a deterministic
    /// function of the network. Bond indices are NOT included (they are
    /// internal to the network).
    fn external_indices(&self) -> Vec<Self::Index> {
        let mut result = Vec::new();
        for node_name in self.node_names() {
            if let Some(site_indices) = self.node_site_indices(&node_name) {
                result.extend(site_indices);
            }
        }
        result
    }

    fn num_external_indices(&self) -> usize {
        self.node_names()
            .iter()
            .filter_map(|name| self.site_space(name))
            .map(|space| space.len())
            .sum()
    }

    /// Replace an index in this TreeTN.
    ///
    /// Looks up the index location (site or link) and replaces it in:
    /// - The tensor containing it
    /// - The appropriate index network (site_index_network or link_index_network)
    ///
    /// Note: `replace_tensor` automatically updates the `site_index_network` based on
    /// the new tensor's indices, so we don't need to manually call `replace_site_index`.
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

        // Check if it's a site index
        if let Some(node_name) = self.site_index_network.find_node_by_index(old_index) {
            let node_idx = result
                .node_index(node_name)
                .ok_or_else(|| anyhow::anyhow!("Node {:?} not found", node_name))?;

            // Replace in tensor - this also updates site_index_network via replace_tensor
            let tensor = result
                .tensor(node_idx)
                .ok_or_else(|| anyhow::anyhow!("Tensor not found for node {:?}", node_name))?;
            let old_in_tensor = tensor
                .external_indices()
                .iter()
                .find(|idx| *idx == old_index)
                .ok_or_else(|| {
                    anyhow::anyhow!("Index not found in tensor at node {:?}", node_name)
                })?
                .clone();
            let new_tensor = tensor
                .replaceind(&old_in_tensor, new_index)
                .map_err(anyhow::Error::new)?;
            result.replace_tensor_preserving_gauge(node_idx, new_tensor)?;

            // Keep ortho_towards consistent (if present)
            if let Some(dir) = result.ortho_towards.remove(old_index) {
                result.ortho_towards.insert(new_index.clone(), dir);
            }

            return Ok(result);
        }

        // Check if it's a link index
        if let Some(edge) = self.link_index_network.find_edge(old_index) {
            let (node_a, node_b) = result
                .graph
                .graph()
                .edge_endpoints(edge)
                .ok_or_else(|| anyhow::anyhow!("Edge {:?} not found", edge))?;

            // IMPORTANT: Update edge weight FIRST so replace_tensor validation matches.
            *result
                .bond_index_mut(edge)
                .ok_or_else(|| anyhow::anyhow!("Bond index not found"))? = new_index.clone();

            // Replace in both endpoint tensors - this also updates site_index_network
            for node in [node_a, node_b] {
                let tensor = result
                    .tensor(node)
                    .ok_or_else(|| anyhow::anyhow!("Tensor not found"))?;
                let old_in_tensor = tensor
                    .external_indices()
                    .iter()
                    .find(|idx| *idx == old_index)
                    .ok_or_else(|| anyhow::anyhow!("Bond index not found in endpoint tensor"))?
                    .clone();
                let new_tensor = tensor
                    .replaceind(&old_in_tensor, new_index)
                    .map_err(anyhow::Error::new)?;
                result.replace_tensor_preserving_gauge(node, new_tensor)?;
            }

            // Keep ortho_towards consistent (if present)
            if let Some(dir) = result.ortho_towards.remove(old_index) {
                result.ortho_towards.insert(new_index.clone(), dir);
            }

            // Replace in link_index_network
            result
                .link_index_network
                .replace_index(old_index, new_index, edge)
                .map_err(|e| anyhow::anyhow!("{}", e))?;

            return Ok(result);
        }

        Err(anyhow::anyhow!("Index {:?} not found in TreeTN", old_index.id()).into())
    }

    /// Replace multiple indices in this TreeTN as one simultaneous batch.
    ///
    /// Every pair reads the *original* indices, like [`IdxTensor::replace_indices`]:
    /// `[a, b] -> [b, a]` swaps `a` and `b` instead of renaming them one after
    /// another. When a target is also a source in the same batch, the rename
    /// hops through fresh intermediate identities.
    ///
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError`] when the slices differ in length, when a
    /// source is repeated or absent, when a pair changes the dimension, when a
    /// target is repeated, or when a target already exists in the network and is
    /// not itself replaced by this batch. The whole batch is validated before
    /// anything is renamed, so a rejected batch leaves this network unchanged.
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

        let mut old_set = std::collections::HashSet::with_capacity(old_indices.len());
        for old in old_indices {
            if !old_set.insert(old.clone()) {
                return Err(anyhow::anyhow!(
                    "Duplicate source index {:?} in TreeTN::replace_indices",
                    old.id()
                )
                .into());
            }
        }
        let present: std::collections::HashSet<Self::Index> = self
            .node_indices()
            .into_iter()
            .filter_map(|node| self.tensor(node))
            .flat_map(|tensor| tensor.external_indices())
            .collect();
        let mut new_set = std::collections::HashSet::with_capacity(new_indices.len());
        for (old, new) in old_indices.iter().zip(new_indices.iter()) {
            if old.dim() != new.dim() {
                return Err(anyhow::anyhow!(
                    "Index space mismatch: cannot replace index with dimension {} with index of dimension {}",
                    old.dim(),
                    new.dim()
                )
                .into());
            }
            if !present.contains(old) {
                return Err(anyhow::anyhow!("Index {:?} not found in TreeTN", old.id()).into());
            }
            if !new_set.insert(new) {
                return Err(anyhow::anyhow!(
                    "Duplicate target index {:?} in TreeTN::replace_indices",
                    new.id()
                )
                .into());
            }
            if present.contains(new) && !old_set.contains(new) {
                return Err(anyhow::anyhow!(
                    "Target index {:?} is already present in the TreeTN and is not replaced by this batch",
                    new.id()
                )
                .into());
            }
        }

        let mut result = self.clone();
        // Pair-by-pair renaming is already simultaneous unless a target is also a
        // source; that case needs fresh identities so each pair reads the original.
        let needs_temporaries = old_indices
            .iter()
            .zip(new_indices.iter())
            .filter(|(old, new)| old != new)
            .any(|(_, new)| old_set.contains(new));
        if needs_temporaries {
            let mut temporaries = Vec::with_capacity(old_indices.len());
            for old in old_indices {
                let temporary = old.sim();
                result = result.replaceind(old, &temporary)?;
                temporaries.push(temporary);
            }
            for (temporary, new) in temporaries.iter().zip(new_indices.iter()) {
                result = result.replaceind(temporary, new)?;
            }
            return Ok(result);
        }

        for (old, new) in old_indices.iter().zip(new_indices.iter()) {
            result = result.replaceind(old, new)?;
        }
        Ok(result)
    }
}

impl<V> TreeTN<IdxTensor, V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    <DynIndex as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
{
    /// Return external indices whose tag set contains `tag`.
    ///
    /// This filters only site/external indices; internal link indices are not
    /// considered. The tag is matched exactly against one tag entry, so
    /// `"k"` and `"k=1"` are different tags.
    ///
    /// # Arguments
    /// * `tag` - Exact tag to match, such as `"x"` or `"k=1"`.
    ///
    /// # Returns
    /// A vector of matching external indices. Multiple matches are allowed and
    /// an empty vector means no external index has the requested tag.
    ///
    /// # Examples
    /// ```
    /// use tensor4all_core::{DynIndex, TagSet, IdxTensor};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let x = DynIndex::new_dyn_with_tags(2, TagSet::from_str("Qubit,x").unwrap());
    /// let y = DynIndex::new_dyn_with_tags(2, TagSet::from_str("Qubit,y").unwrap());
    /// let tensor = IdxTensor::from_dense(vec![x.clone(), y], vec![0.0; 4]).unwrap();
    /// let tn = TreeTN::<IdxTensor, usize>::from_tensors(vec![tensor], vec![0]).unwrap();
    ///
    /// assert_eq!(tn.external_indices_with_tag("x"), vec![x]);
    /// assert!(tn.external_indices_with_tag("missing").is_empty());
    /// ```
    pub fn external_indices_with_tag(&self, tag: &str) -> Vec<DynIndex> {
        self.external_indices()
            .into_iter()
            .filter(|index| index.tags().has_tag(tag))
            .collect()
    }

    /// Return external indices matching numbered tags in an explicit range.
    ///
    /// For `tag_prefix = "k"`, `start_index = 1`, and `count = 3`, this
    /// looks for exactly one external index with each of the tags `"k=1"`,
    /// `"k=2"`, and `"k=3"`, and returns them in that numeric order.
    ///
    /// # Arguments
    /// * `tag_prefix` - Prefix before the equals sign, such as `"k"` or `"x"`.
    ///
    ///   It must not contain `=`.
    /// * `start_index` - First numeric suffix to request. Use `1` for the
    ///
    ///   usual quantics convention, or `0` for zero-based tags.
    /// * `count` - Number of consecutive tags to request. `0` returns an
    ///
    ///   empty vector.
    ///
    /// # Returns
    /// The matching external indices ordered as `tag_prefix=start_index`,
    /// `tag_prefix=start_index+1`, and so on.
    ///
    /// # Errors
    ///
    /// Returns [`NumberedTagSelectionError::InvalidPrefix`] when `tag_prefix`
    /// contains `=`, [`NumberedTagSelectionError::RangeOverflow`] when a
    /// requested numeric tag overflows `usize`,
    /// [`NumberedTagSelectionError::MissingTag`] when a tag is absent, and
    /// [`NumberedTagSelectionError::AmbiguousTag`] when a tag matches more than
    /// one external index.
    ///
    /// # Examples
    /// ```
    /// use tensor4all_core::{DynIndex, TagSet, IdxTensor};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let k1 = DynIndex::new_dyn_with_tags(2, TagSet::from_str("Qubit,k=1").unwrap());
    /// let k2 = DynIndex::new_dyn_with_tags(2, TagSet::from_str("Qubit,k=2").unwrap());
    /// let tensor = IdxTensor::from_dense(vec![k2.clone(), k1.clone()], vec![0.0; 4]).unwrap();
    /// let tn = TreeTN::<IdxTensor, usize>::from_tensors(vec![tensor], vec![0]).unwrap();
    ///
    /// let indices = tn.external_indices_with_numbered_tag("k", 1, 2).unwrap();
    /// assert_eq!(indices, vec![k1, k2]);
    /// ```
    pub fn external_indices_with_numbered_tag(
        &self,
        tag_prefix: &str,
        start_index: usize,
        count: usize,
    ) -> std::result::Result<Vec<DynIndex>, NumberedTagSelectionError> {
        if tag_prefix.contains('=') {
            return Err(NumberedTagSelectionError::InvalidPrefix {
                tag_prefix: tag_prefix.to_string(),
            });
        }

        let external_indices = self.external_indices();
        let mut result = Vec::with_capacity(count);
        for offset in 0..count {
            let tag_number = start_index.checked_add(offset).ok_or(
                NumberedTagSelectionError::RangeOverflow {
                    start_index,
                    offset,
                },
            )?;
            let numbered_tag = format!("{tag_prefix}={tag_number}");
            let mut matches = external_indices
                .iter()
                .filter(|index| index.tags().has_tag(&numbered_tag))
                .cloned();
            let first = matches.next();
            let second = matches.next();

            match (first, second) {
                (None, _) => {
                    return Err(NumberedTagSelectionError::MissingTag { tag: numbered_tag });
                }
                (Some(index), None) => result.push(index),
                (Some(_), Some(_)) => {
                    return Err(NumberedTagSelectionError::AmbiguousTag { tag: numbered_tag });
                }
            }
        }
        Ok(result)
    }

    /// Replace one site index with multiple site indices using an exact reshape.
    ///
    /// This is a TreeTN-level wrapper around [`IdxTensor::unfuse_index`].
    /// It updates the owning node tensor and the site-index metadata, without
    /// introducing any approximation.
    ///
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError`] when `old_index` is not a site index of the network,
    /// when its node or tensor cannot be resolved, or when `unfuse_index` fails,
    /// including a dimension-product mismatch, or the subsequent tensor
    /// replacement fails.
    ///
    /// # Examples
    /// ```
    /// use tensor4all_core::{DynIndex, LinearizationOrder, IdxTensor};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let fused = DynIndex::new_dyn(4);
    /// let tensor = IdxTensor::from_dense(vec![fused.clone()], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// let tn = TreeTN::<IdxTensor, usize>::from_tensors(vec![tensor], vec![0]).unwrap();
    /// let left = DynIndex::new_dyn(2);
    /// let right = DynIndex::new_dyn(2);
    ///
    /// let unfused = tn
    ///     .replace_site_index_with_indices(
    ///         &fused,
    ///         &[left.clone(), right.clone()],
    ///         LinearizationOrder::ColumnMajor,
    ///     )
    ///     .unwrap();
    ///
    /// let dense = unfused.contract_to_tensor().unwrap();
    /// let expected = IdxTensor::from_dense(vec![left, right], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// assert!(dense.distance(&expected).unwrap() < 1.0e-12);
    /// ```
    pub fn replace_site_index_with_indices(
        &self,
        old_index: &DynIndex,
        new_indices: &[DynIndex],
        order: LinearizationOrder,
    ) -> std::result::Result<Self, TreeTNOperationError> {
        let node_name = self
            .site_index_network
            .find_node_by_index(old_index)
            .cloned()
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "site index {:?} not found in TreeTN site index network",
                    old_index.id()
                )
            })?;
        let node_idx = self
            .node_index(&node_name)
            .ok_or_else(|| anyhow::anyhow!("Node {:?} not found", node_name))?;
        let tensor = self
            .tensor(node_idx)
            .ok_or_else(|| anyhow::anyhow!("Tensor not found for node {:?}", node_name))?;
        let new_tensor = tensor.unfuse_index(old_index, new_indices, order)?;

        let mut result = self.clone();
        result.replace_tensor_preserving_gauge(node_idx, new_tensor)?;

        if let Some(dir) = result.ortho_towards.remove(old_index) {
            for new_index in new_indices {
                result.ortho_towards.insert(new_index.clone(), dir.clone());
            }
        }

        Ok(result)
    }
}

#[cfg(test)]
mod tests;
