//! Trait implementations and operations for TreeTN.
//!
//! This module provides:
//! - `Default` implementation
//! - `Clone` implementation
//! - `Debug` implementation
//! - `log_norm` for computing the logarithm of the Frobenius norm
//! - `norm`, `norm_squared` for computing the Frobenius norm
//! - `inner` for computing inner products of two TreeTNs
//! - `to_dense` for contracting to a single tensor
//! - `evaluate` for evaluating at specific index values using full indices
//! - `all_site_indices` for retrieving all site indices and their owning vertices

use std::collections::HashMap;
use std::hash::Hash;

use tensor4all_core::{AnyScalar, ColMajorArrayRef, IndexLike, TensorLike, TensorVectorSpace};

use super::{TreeTN, TreeTNEvaluator};

// ============================================================================
// Default implementation
// ============================================================================

impl<T, V> Default for TreeTN<T, V>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Clone implementation
// ============================================================================

impl<T, V> Clone for TreeTN<T, V>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    fn clone(&self) -> Self {
        Self {
            graph: self.graph.clone(),
            canonical_region: self.canonical_region.clone(),
            canonical_form: self.canonical_form,
            site_index_network: self.site_index_network.clone(),
            link_index_network: self.link_index_network.clone(),
            ortho_towards: self.ortho_towards.clone(),
        }
    }
}

// ============================================================================
// Debug implementation
// ============================================================================

impl<T, V> std::fmt::Debug for TreeTN<T, V>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TreeTN")
            .field("node_count", &self.node_count())
            .field("edge_count", &self.edge_count())
            .field("canonical_region", &self.canonical_region)
            .finish_non_exhaustive()
    }
}

// ============================================================================
// Norm Computation
// ============================================================================

use anyhow::Context;

use crate::algorithm::CanonicalForm;
use crate::error::TreeTNOperationError;
use crate::CanonicalizationOptions;

impl<T, V> TreeTN<T, V>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    /// Compute log(||TreeTN||_F), the log of the Frobenius norm.
    ///
    /// Canonicalizes the network to a single center with Unitary form, where
    /// the Frobenius norm of the whole network equals the norm of the center
    /// tensor, and returns the logarithm of that center norm. Canonicalization
    /// avoids contracting the full network, and the center norm comes from
    /// [`TensorVectorSpace::norm`], which for `IdxTensor` uses scaled
    /// accumulation and never forms the squared norm. A center norm whose
    /// square would overflow or underflow `f64`, such as `1e200` or `1e-200`,
    /// therefore keeps a finite logarithm. Only a center norm above `f64::MAX`
    /// returns `inf`, and an exactly zero network returns `-inf`.
    ///
    /// Canonicalization absorbs site-free nodes into their neighbors and
    /// replaces their bonds with fresh dimension-one links (see
    /// [`Self::canonicalize`]).
    ///
    /// # Note
    /// This method is mutable because it may need to canonicalize the network
    /// to a single Unitary center. If the network is already Unitary
    /// canonicalized to a single center, that center is used without another
    /// sweep.
    ///
    /// # Returns
    /// The natural logarithm of the Frobenius norm.
    ///
    /// # Errors
    /// Returns [`TreeTNOperationError`] when the network is empty, when
    /// canonicalization to a single center fails, when the center node or tensor
    /// is missing, or when the center's norm cannot be computed.
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetn::TreeTN;
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorLike};
    ///
    /// let s = DynIndex::new_dyn(2);
    /// let t = IdxTensor::from_dense(vec![s], vec![3.0_f64, 4.0]).unwrap();
    /// let mut tn = TreeTN::<_, usize>::from_tensors(vec![t], vec![0]).unwrap();
    ///
    /// // log(||[3, 4]||) = log(5)
    /// let ln = tn.log_norm().unwrap();
    /// assert!((ln - 5.0_f64.ln()).abs() < 1e-10);
    /// ```
    pub fn log_norm(&mut self) -> std::result::Result<f64, TreeTNOperationError> {
        let n = self.node_count();
        if n == 0 {
            return Err(TreeTNOperationError::invalid_graph(
                anyhow::anyhow!("Cannot compute log_norm of empty TreeTN")
                    .context("log_norm: network must have at least one node"),
            ));
        }

        // Determine the single center site (by name)
        let center_name: V =
            if self.is_canonicalized() && self.canonical_form() == Some(CanonicalForm::Unitary) {
                if self.canonical_region.len() == 1 {
                    // Already Unitary canonicalized to single site - use it
                    self.canonical_region
                        .iter()
                        .next()
                        .cloned()
                        .ok_or_else(|| anyhow::anyhow!("Canonical region is empty"))
                        .context("log_norm: canonical region must contain one center")?
                } else {
                    // Unitary canonicalized to multiple sites - canonicalize to min site
                    let min_center = self
                        .canonical_region
                        .iter()
                        .min()
                        .cloned()
                        .ok_or_else(|| anyhow::anyhow!("Canonical region is empty"))
                        .context("log_norm: canonical region must contain centers")?;
                    self.canonicalize_mut(
                        std::iter::once(min_center.clone()),
                        CanonicalizationOptions::default(),
                    )
                    .context("log_norm: failed to canonicalize to single site")?;
                    min_center
                }
            } else {
                // Not canonicalized or not Unitary - canonicalize to min node name
                let min_node_name = self
                    .node_names()
                    .into_iter()
                    .min()
                    .ok_or_else(|| anyhow::anyhow!("No nodes in TreeTN"))
                    .context("log_norm: network must have nodes")?;
                self.canonicalize_mut(
                    std::iter::once(min_node_name.clone()),
                    CanonicalizationOptions::default(),
                )
                .context("log_norm: failed to canonicalize")?;
                min_node_name
            };

        // Get center node index and tensor
        let center_node = self
            .node_index(&center_name)
            .ok_or_else(|| anyhow::anyhow!("Center node not found"))
            .context("log_norm: center node must exist")?;

        let center_tensor = self
            .tensor(center_node)
            .ok_or_else(|| anyhow::anyhow!("Center tensor not found"))
            .context("log_norm: center tensor must exist")?;

        let norm = TensorVectorSpace::norm(center_tensor)
            .map_err(|e| TreeTNOperationError::from(anyhow::Error::new(e)))?;

        Ok(norm.ln())
    }

    /// Compute the Frobenius norm of the TreeTN.
    ///
    /// Uses `log_norm` internally: `norm = exp(log_norm)`, with the same
    /// overflow limit and the same canonicalization side effects (site-free
    /// nodes get fresh dimension-one bonds).
    ///
    /// # Note
    /// This method is mutable because it may need to canonicalize the network.
    ///
    /// # Errors
    /// Returns [`TreeTNOperationError`] under the same conditions as
    /// [`Self::log_norm`].
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetn::TreeTN;
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorLike};
    ///
    /// // Single-node TreeTN with tensor [1, 0, 0, 1] (identity 2x2)
    /// let s0 = DynIndex::new_dyn(2);
    /// let s1 = DynIndex::new_dyn(2);
    /// let t = IdxTensor::from_dense(
    ///     vec![s0.clone(), s1.clone()],
    ///     vec![1.0_f64, 0.0, 0.0, 1.0],
    /// ).unwrap();
    ///
    /// let mut tn = TreeTN::<_, String>::from_tensors(
    ///     vec![t],
    ///     vec!["A".to_string()],
    /// ).unwrap();
    ///
    /// // Frobenius norm of [[1,0],[0,1]] = sqrt(2)
    /// let n = tn.norm().unwrap();
    /// assert!((n - 2.0_f64.sqrt()).abs() < 1e-10);
    /// ```
    pub fn norm(&mut self) -> std::result::Result<f64, TreeTNOperationError> {
        let log_n = self
            .log_norm()
            .context("norm: failed to compute log_norm")?;
        Ok(log_n.exp())
    }

    /// Compute the squared Frobenius norm of the TreeTN.
    ///
    /// Returns `||self||^2 = norm()^2`.
    ///
    /// # Note
    /// This method is mutable because it may need to canonicalize the network.
    ///
    /// # Errors
    /// Returns [`TreeTNOperationError`] under the same conditions as
    /// [`Self::norm`].
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetn::TreeTN;
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorLike};
    ///
    /// let s = DynIndex::new_dyn(2);
    /// let t = IdxTensor::from_dense(vec![s], vec![3.0_f64, 4.0]).unwrap();
    /// let mut tn = TreeTN::<_, usize>::from_tensors(vec![t], vec![0]).unwrap();
    ///
    /// // ||[3, 4]||^2 = 9 + 16 = 25
    /// let nsq = tn.norm_squared().unwrap();
    /// assert!((nsq - 25.0).abs() < 1e-10);
    /// ```
    pub fn norm_squared(&mut self) -> std::result::Result<f64, TreeTNOperationError> {
        let n = self
            .norm()
            .context("norm_squared: failed to compute norm")?;
        Ok(n * n)
    }

    /// Scale the tensor network by a complex scalar.
    ///
    /// When the network is canonicalized with a single-node orthogonalization
    /// region, this multiplies the tensor at that centre and leaves the cached
    /// canonical region, canonical form and orthogonality directions intact:
    /// the other tensors remain isometries towards the same centre, so a
    /// following `canonicalize`, `truncate` or `norm` does not re-sweep.
    ///
    /// Otherwise it multiplies the minimum-named node (deterministically) and
    /// clears the cached canonical region and orthogonality directions, because
    /// scaling a non-centre tensor generally invalidates them.
    ///
    /// # Arguments
    /// * `scalar` - Scalar multiplier applied to the represented tensor network
    ///
    /// # Returns
    /// `Ok(())` after the selected node tensor has been updated in place
    ///
    /// # Errors
    /// Returns [`TreeTNOperationError`] when the network is empty, when the
    /// minimum-named node or its tensor is missing, when scaling that tensor
    /// fails, or when the scaled tensor cannot be stored back.
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{AnyScalar, DynIndex, IdxTensor, TensorIndex, TensorLike};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let s = DynIndex::new_dyn(2);
    /// let t = IdxTensor::from_dense(vec![s], vec![1.0_f64, -2.0]).unwrap();
    /// let mut tn = TreeTN::<_, usize>::from_tensors(vec![t], vec![0]).unwrap();
    ///
    /// tn.scale_mut(AnyScalar::new_real(2.0)).unwrap();
    ///
    /// let dense = tn.to_dense().unwrap();
    /// let expected = IdxTensor::from_dense(
    ///     dense.external_indices(),
    ///     vec![2.0_f64, -4.0],
    /// ).unwrap();
    /// assert!(dense.distance(&expected).unwrap() < 1e-12);
    /// ```
    pub fn scale_mut(
        &mut self,
        scalar: AnyScalar,
    ) -> std::result::Result<(), TreeTNOperationError> {
        self.scale_mut_with(|tensor| tensor.scale(scalar).context("scale: tensor scaling failed"))
    }

    pub(crate) fn scale_mut_with(
        &mut self,
        scale_tensor: impl FnOnce(&T) -> anyhow::Result<T>,
    ) -> std::result::Result<(), TreeTNOperationError> {
        // Scaling the single-site canonical centre keeps every other tensor an
        // isometry towards that centre, so the cached gauge state stays valid.
        // A multi-site region has no single centre to scale, so fall back to the
        // old behaviour there and for networks that are not canonicalized.
        let canonical_centre = if self.canonical_region().len() == 1 {
            self.canonical_region().iter().next().cloned()
        } else {
            None
        };
        let scale_node = match &canonical_centre {
            Some(node) => node.clone(),
            None => self
                .node_names()
                .into_iter()
                .min()
                .ok_or_else(|| anyhow::anyhow!("Cannot scale empty TreeTN"))
                .context("scale: network must have at least one node")?,
        };
        let node_idx = self
            .node_index(&scale_node)
            .ok_or_else(|| anyhow::anyhow!("Node {:?} not found", scale_node))
            .context("scale: selected node must exist")?;
        let tensor = self
            .tensor(node_idx)
            .ok_or_else(|| anyhow::anyhow!("Node tensor not found for {:?}", scale_node))
            .context("scale: selected node tensor must exist")?
            .clone();
        let scaled = scale_tensor(&tensor)?;
        self.replace_tensor(node_idx, scaled)?
            .ok_or_else(|| anyhow::anyhow!("Node {:?} not found", scale_node))
            .context("scale: failed to replace scaled tensor")?;

        if canonical_centre.is_none() {
            self.clear_canonical_region();
            self.ortho_towards.clear();
        }

        Ok(())
    }

    /// Return a scaled copy of this `TreeTN`.
    ///
    /// The represented tensor network is multiplied by `scalar`; a copy that was
    /// canonicalized keeps its canonical region and orthogonality directions
    /// (see [`Self::scale_mut`]).
    ///
    /// # Arguments
    /// * `scalar` - Scalar multiplier applied to the represented tensor network
    ///
    /// # Returns
    /// `Ok(Self)` with every entry multiplied by `scalar`.
    ///
    /// # Errors
    /// Returns [`TreeTNOperationError`] when `scalar` cannot be applied (see
    /// [`Self::scale_mut`]).
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{AnyScalar, DynIndex, IdxTensor, TensorIndex, TensorLike};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let s = DynIndex::new_dyn(2);
    /// let t = IdxTensor::from_dense(vec![s], vec![1.0_f64, -2.0]).unwrap();
    /// let tn = TreeTN::<_, usize>::from_tensors(vec![t], vec![0]).unwrap();
    ///
    /// let scaled = tn.scale(AnyScalar::new_real(2.0)).unwrap();
    ///
    /// let dense = scaled.to_dense().unwrap();
    /// let expected = IdxTensor::from_dense(
    ///     dense.external_indices(),
    ///     vec![2.0_f64, -4.0],
    /// ).unwrap();
    /// assert!(dense.distance(&expected).unwrap() < 1e-12);
    /// ```
    pub fn scale(&self, scalar: AnyScalar) -> std::result::Result<Self, TreeTNOperationError> {
        let mut result = self.clone();
        result.scale_mut(scalar)?;
        Ok(result)
    }

    /// Return the elementwise complex conjugate of this `TreeTN`.
    ///
    /// Every node tensor is replaced by its elementwise complex conjugate,
    /// leaving `self` untouched. Because conjugating isometric factors
    /// preserves orthogonality, any cached canonical region and orthogonality
    /// directions remain valid. This assumes `T::conj` preserves index
    /// identity; a custom [`TensorLike`] whose `conj` changes index IDs is
    /// unsupported.
    ///
    /// # Examples
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let s = DynIndex::new_dyn(2);
    /// let t = IdxTensor::from_dense(
    ///     vec![s],
    ///     vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -4.0)],
    /// )
    /// .unwrap();
    /// let tn = TreeTN::<_, usize>::from_tensors(vec![t], vec![0]).unwrap();
    ///
    /// let conj = tn.conj();
    /// let dense = conj.to_dense().unwrap();
    /// assert_eq!(
    ///     dense.to_vec::<Complex64>().unwrap(),
    ///     vec![Complex64::new(1.0, -2.0), Complex64::new(3.0, 4.0)]
    /// );
    /// ```
    pub fn conj(&self) -> Self {
        let mut result = self.clone();
        for node in result.node_indices() {
            let Some(conjugated) = result.tensor(node).map(|tensor| tensor.conj()) else {
                continue;
            };
            // Conjugation keeps the index set and a left isometry, and the doc above
            // promises the cached region and directions stay valid, so replace through
            // the gauge-preserving path instead of `replace_tensor`, which invalidates the
            // cache. Conjugation cannot change the external indices, so the connection
            // check cannot reject the replacement; a rejection would leave that node
            // unconjugated rather than panic in a method advertised as infallible.
            let _ = result.replace_tensor_preserving_gauge(node, conjugated);
        }
        result
    }

    fn validate_part_args(
        &self,
        canonical_region: impl IntoIterator<Item = V>,
        options: &crate::TruncationOptions,
        op_name: &str,
    ) -> std::result::Result<Vec<V>, TreeTNOperationError>
    where
        V: Ord,
    {
        if self.node_count() == 0 {
            return Err(TreeTNOperationError::invalid_graph(anyhow::anyhow!(
                "{op_name}: network must have at least one node"
            )));
        }
        tensor4all_core::validate_svd_truncation_options(
            options.truncation.max_bond_dim,
            options.svd_policy(),
        )
        .map_err(|err| {
            TreeTNOperationError::from(
                anyhow::Error::from(err).context(format!("{op_name}: invalid truncation options")),
            )
        })?;
        let center_nodes: std::collections::BTreeSet<V> = canonical_region.into_iter().collect();
        if center_nodes.len() > 1 {
            return Err(TreeTNOperationError::from(anyhow::anyhow!(
                "{op_name}: multi-node center not supported, got {} nodes",
                center_nodes.len()
            )));
        }
        if let Some(center) = center_nodes.iter().next() {
            if self.node_index(center).is_none() {
                return Err(TreeTNOperationError::from(anyhow::anyhow!(
                    "{op_name}: center node {center:?} not found in network"
                )));
            }
        }
        Ok(center_nodes.into_iter().collect())
    }

    /// Return the elementwise real part of this `TreeTN` without materializing
    /// the dense tensor.
    ///
    /// For a real-storage network, returns a clone directly without forming a
    /// direct sum. For a complex-storage network, forms
    /// `axpby(1/2, self, 1/2, self.conj())` and truncates the result towards
    /// `canonical_region` with `options`.
    ///
    /// # Arguments
    /// * `canonical_region` - Target canonical region for truncation
    /// * `options` - Truncation options applied after the direct sum
    ///
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError`] if `self` is empty, if scaling or
    /// direct-sum addition fails, or if truncation fails (for example, an
    /// invalid `canonical_region`, invalid truncation options, or eager
    /// truncation of `Complex32` with a rank cap).
    ///
    /// # Examples
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_treetn::{TreeTN, TruncationOptions};
    ///
    /// let s = DynIndex::new_dyn(2);
    /// let t = IdxTensor::from_dense(
    ///     vec![s],
    ///     vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -4.0)],
    /// )
    /// .unwrap();
    /// let tn = TreeTN::<_, usize>::from_tensors(vec![t], vec![0]).unwrap();
    ///
    /// let re = tn.real_part([0], TruncationOptions::default()).unwrap();
    /// let vals = re.to_dense().unwrap().to_vec::<Complex64>().unwrap();
    /// assert!((vals[0] - Complex64::new(1.0, 0.0)).norm() < 1e-12);
    /// assert!((vals[1] - Complex64::new(3.0, 0.0)).norm() < 1e-12);
    /// ```
    pub fn real_part(
        &self,
        canonical_region: impl IntoIterator<Item = V>,
        options: crate::TruncationOptions,
    ) -> std::result::Result<Self, TreeTNOperationError>
    where
        V: Ord,
        T::Index: Eq + Hash,
        <T::Index as IndexLike>::Id:
            Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    {
        let validated_region = self.validate_part_args(canonical_region, &options, "real_part")?;
        let is_real = self
            .node_indices()
            .into_iter()
            .all(|node| self.tensor(node).is_some_and(|t| !t.is_complex()));
        if is_real {
            return Ok(self.clone());
        }
        let conj = self.conj();
        let sum = self.axpby(AnyScalar::new_real(0.5), &conj, AnyScalar::new_real(0.5))?;
        sum.truncate(validated_region, options)
    }

    /// Return the elementwise imaginary part of this `TreeTN` without
    /// materializing the dense tensor.
    ///
    /// For a real-storage network, returns an exact zero network with the same
    /// topology, site spaces, and real dtype without forming a direct sum
    /// (requires finite entries: scaling by `0.0` turns non-finite entries into
    /// `NaN`). For a complex-storage network, forms
    /// `axpby(-i/2, self, i/2, self.conj())` and truncates the result towards
    /// `canonical_region` with `options`.
    ///
    /// # Arguments
    /// * `canonical_region` - Target canonical region for truncation
    /// * `options` - Truncation options applied after the direct sum
    ///
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError`] if `self` is empty, if scaling or
    /// direct-sum addition fails, or if truncation fails (for example, an
    /// invalid `canonical_region`, invalid truncation options, or eager
    /// truncation of `Complex32` with a rank cap).
    ///
    /// # Examples
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_treetn::{TreeTN, TruncationOptions};
    ///
    /// let s = DynIndex::new_dyn(2);
    /// let t = IdxTensor::from_dense(
    ///     vec![s],
    ///     vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -4.0)],
    /// )
    /// .unwrap();
    /// let tn = TreeTN::<_, usize>::from_tensors(vec![t], vec![0]).unwrap();
    ///
    /// let im = tn.imag_part([0], TruncationOptions::default()).unwrap();
    /// let vals = im.to_dense().unwrap().to_vec::<Complex64>().unwrap();
    /// assert!((vals[0] - Complex64::new(2.0, 0.0)).norm() < 1e-12);
    /// assert!((vals[1] - Complex64::new(-4.0, 0.0)).norm() < 1e-12);
    /// ```
    pub fn imag_part(
        &self,
        canonical_region: impl IntoIterator<Item = V>,
        options: crate::TruncationOptions,
    ) -> std::result::Result<Self, TreeTNOperationError>
    where
        V: Ord,
        T::Index: Eq + Hash,
        <T::Index as IndexLike>::Id:
            Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    {
        let validated_region = self.validate_part_args(canonical_region, &options, "imag_part")?;
        let is_real = self
            .node_indices()
            .into_iter()
            .all(|node| self.tensor(node).is_some_and(|t| !t.is_complex()));
        if is_real {
            return self.scale(AnyScalar::new_real(0.0));
        }
        let conj = self.conj();
        let sum = self.axpby(
            AnyScalar::new_complex(0.0, -0.5),
            &conj,
            AnyScalar::new_complex(0.0, 0.5),
        )?;
        sum.truncate(validated_region, options)
    }

    /// Compute the inner product of two TreeTNs.
    ///
    /// Computes `<self | other>` = sum over all indices of `conj(self) * other`.
    ///
    /// Both TreeTNs must have the same full site indices, including prime levels
    /// and tags.
    /// Link indices may differ between the two TreeTNs.
    ///
    /// Two empty networks have inner product `1.0`, following the empty-product
    /// convention.
    ///
    /// # Algorithm
    /// 1. Replace link indices in `other` with fresh IDs to avoid collision.
    /// 2. At each node, contract `conj(self_tensor) * other_tensor` pairwise.
    /// 3. Sweep from leaves to root, contracting the environment.
    ///
    /// This is equivalent to contracting the entire network
    /// `conj(self) * other` into a scalar.
    ///
    /// # Errors
    /// Returns [`TreeTNOperationError`] when the two networks do not share an
    /// equivalent site index network, when only one of them is empty, or when a
    /// tensor lookup or contraction, the environment sweep, or scalar extraction
    /// fails.
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetn::TreeTN;
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorLike};
    ///
    /// let s = DynIndex::new_dyn(2);
    /// let t = IdxTensor::from_dense(vec![s], vec![3.0_f64, 4.0]).unwrap();
    /// let tn = TreeTN::<_, usize>::from_tensors(vec![t], vec![0]).unwrap();
    ///
    /// // <v|v> = 3^2 + 4^2 = 25
    /// let ip = tn.inner(&tn).unwrap();
    /// assert!((ip.real() - 25.0).abs() < 1e-10);
    ///
    /// let empty = TreeTN::<IdxTensor, usize>::new();
    /// let empty_ip = empty.inner(&empty).unwrap();
    /// assert_eq!(empty_ip.real(), 1.0);
    /// assert_eq!(empty_ip.imag(), 0.0);
    /// ```
    pub fn inner(&self, other: &Self) -> std::result::Result<AnyScalar, TreeTNOperationError>
    where
        <T::Index as IndexLike>::Id:
            Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    {
        if self.node_count() == 0 && other.node_count() == 0 {
            return Ok(AnyScalar::new_real(1.0));
        }
        if !self.share_equivalent_site_index_network(other) {
            return Err(TreeTNOperationError::invalid_graph(anyhow::anyhow!(
                "inner: TreeTNs must have the same topology and site indices"
            )));
        }

        let root_name = self
            .node_names()
            .into_iter()
            .min()
            .ok_or_else(|| anyhow::anyhow!("Cannot compute inner product of empty TreeTN"))
            .context("inner: network must have at least one node")?;
        let other_sim = other.sim_internal_inds();

        let post_order = self
            .site_index_network()
            .post_order_dfs(&root_name)
            .ok_or_else(|| anyhow::anyhow!("Root node {:?} not found", root_name))
            .context("inner: failed to build post-order traversal")?;

        let mut parent_of: HashMap<V, Option<V>> = HashMap::new();
        parent_of.insert(root_name.clone(), None);
        let mut stack = vec![root_name.clone()];
        while let Some(node_name) = stack.pop() {
            let mut neighbors: Vec<V> = self.site_index_network().neighbors(&node_name).collect();
            neighbors.sort();
            for neighbor in neighbors {
                if parent_of.contains_key(&neighbor) {
                    continue;
                }
                parent_of.insert(neighbor.clone(), Some(node_name.clone()));
                stack.push(neighbor);
            }
        }

        let mut envs: HashMap<V, T> = HashMap::new();

        for node_name in post_order {
            let node_idx_self = self
                .node_index(&node_name)
                .ok_or_else(|| anyhow::anyhow!("Node {:?} not found in self", node_name))
                .context("inner: self node must exist")?;
            let node_idx_other = other_sim
                .node_index(&node_name)
                .ok_or_else(|| anyhow::anyhow!("Node {:?} not found in other", node_name))
                .context("inner: other node must exist")?;

            let mut env = self
                .tensor(node_idx_self)
                .ok_or_else(|| anyhow::anyhow!("Tensor not found for node {:?}", node_name))
                .context("inner: self tensor must exist")?
                .conj();

            let mut children: Vec<V> = parent_of
                .iter()
                .filter_map(|(child, parent)| {
                    if parent.as_ref() == Some(&node_name) {
                        Some(child.clone())
                    } else {
                        None
                    }
                })
                .collect();
            children.sort();

            for child_name in children {
                let child_env = envs.remove(&child_name).ok_or_else(|| {
                    anyhow::anyhow!(
                        "Missing child environment for child {:?} of node {:?}",
                        child_name,
                        node_name
                    )
                })?;
                env = T::contract(&[&env, &child_env])
                    .context("inner: failed to absorb child environment")?;
            }

            let other_tensor = other_sim
                .tensor(node_idx_other)
                .ok_or_else(|| anyhow::anyhow!("Tensor not found for node {:?}", node_name))
                .context("inner: other tensor must exist")?;
            env = super::contract_or_outer_product(&env, other_tensor)
                .context("inner: failed to contract node bra-ket tensors")?;

            envs.insert(node_name, env);
        }

        let result_tensor = envs
            .remove(&root_name)
            .ok_or_else(|| anyhow::anyhow!("Root environment was not produced"))
            .context("inner: root contraction failed")?;
        if !envs.is_empty() {
            return Err(TreeTNOperationError::from(anyhow::anyhow!(
                "inner: contraction left {} dangling environments",
                envs.len()
            )));
        }

        result_tensor
            .to_scalar()
            .context("inner: failed to extract scalar value")
            .map_err(TreeTNOperationError::from)
    }

    /// Convert the TreeTN to a single dense tensor.
    ///
    /// This contracts all tensors in the network along their link/bond indices,
    /// producing a single tensor with only site (physical) indices.
    ///
    /// This is an alias for `contract_to_tensor()`.
    ///
    /// The result's indices are ordered by sorted node name, then by each node
    /// tensor's own leg order ([`node_site_indices`](Self::node_site_indices)).
    /// This differs from `external_indices()`, which follows
    /// [`node_names`](Self::node_names) (insertion) order; see
    /// [`contract_to_tensor`](Self::contract_to_tensor) for an example.
    ///
    /// # Warning
    /// This operation can be very expensive for large networks,
    /// as the result size grows exponentially with the number of sites.
    ///
    /// # Errors
    /// Returns [`TreeTNOperationError`] when contracting the network to a dense
    /// tensor fails (see [`Self::contract_to_tensor`]).
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetn::TreeTN;
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorIndex, TensorLike};
    ///
    /// // Build a 2-node chain
    /// let s0 = DynIndex::new_dyn(2);
    /// let bond = DynIndex::new_dyn(2);
    /// let s1 = DynIndex::new_dyn(2);
    ///
    /// // Identity matrices
    /// let t0 = IdxTensor::from_dense(
    ///     vec![s0.clone(), bond.clone()],
    ///     vec![1.0_f64, 0.0, 0.0, 1.0],
    /// ).unwrap();
    /// let t1 = IdxTensor::from_dense(
    ///     vec![bond.clone(), s1.clone()],
    ///     vec![1.0_f64, 0.0, 0.0, 1.0],
    /// ).unwrap();
    ///
    /// let tn = TreeTN::<_, String>::from_tensors(
    ///     vec![t0, t1],
    ///     vec!["A".to_string(), "B".to_string()],
    /// ).unwrap();
    ///
    /// // Contract to a single dense tensor over site indices s0 and s1
    /// let dense = tn.to_dense().unwrap();
    /// // Result is rank-2, ordered by node name: s0 (node "A"), then s1 (node "B")
    /// assert_eq!(dense.external_indices(), vec![s0, s1]);
    /// ```
    pub fn to_dense(&self) -> std::result::Result<T, TreeTNOperationError> {
        self.contract_to_tensor()
            .context("to_dense: failed to contract network to tensor")
            .map_err(TreeTNOperationError::from)
    }

    /// Create a reusable evaluator for repeated batched point evaluation.
    ///
    /// This is a convenience wrapper around [`TreeTNEvaluator::new`]. Use the
    /// returned evaluator when repeatedly evaluating the same TreeTN with the
    /// same site-index order.
    ///
    /// # Arguments
    ///
    /// * `indices` - Complete site-index order used as the row order of future
    ///
    ///   batch value arrays.
    ///
    /// # Returns
    ///
    /// A reusable evaluator bound to this TreeTN.
    ///
    /// # Errors
    /// Returns [`TreeTNOperationError`] when `indices` does not enumerate each
    /// site index exactly once, or when building the evaluator's contraction plan
    /// fails.
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let s = DynIndex::new_dyn(2);
    /// let tensor = IdxTensor::from_dense(vec![s.clone()], vec![1.0, 2.0])?;
    /// let tree = TreeTN::<IdxTensor, usize>::from_tensors(vec![tensor], vec![0])?;
    ///
    /// let evaluator = tree.evaluator(&[s])?;
    /// assert_eq!(evaluator.input_count(), 1);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn evaluator(
        &self,
        indices: &[T::Index],
    ) -> std::result::Result<TreeTNEvaluator<T, V>, TreeTNOperationError>
    where
        T::Index: Clone + Hash + Eq,
        <T::Index as IndexLike>::Id: Ord,
    {
        TreeTNEvaluator::new(self, indices)
    }

    /// Evaluate the TreeTN at multiple multi-indices (batch).
    ///
    /// This is a convenience method that constructs a temporary
    /// [`TreeTNEvaluator`]. For repeated calls with the same site-index order,
    /// create an evaluator once with [`Self::evaluator`] and call
    /// [`TreeTNEvaluator::evaluate_batched`].
    ///
    /// # Arguments
    /// * `indices` - Identifies each site index by full `Index` value (from
    ///
    ///   [`all_site_indices()`](Self::all_site_indices)).
    ///   Must enumerate every site index exactly once.
    /// * `values` - Column-major array of shape `[n_indices, n_points]`.
    ///
    ///   `values.get(&[i, p])` is the value of `indices[i]` at point `p`.
    ///
    /// # Returns
    /// A `Vec<AnyScalar>` of length `n_points`.
    ///
    /// # Errors
    /// Returns an error if:
    /// - The network is empty
    /// - `values` shape is inconsistent with `indices`
    /// - An index is unknown
    /// - Index values are out of bounds
    /// - Contraction fails
    pub fn evaluate(
        &self,
        indices: &[T::Index],
        values: ColMajorArrayRef<'_, usize>,
    ) -> std::result::Result<Vec<AnyScalar>, TreeTNOperationError>
    where
        T::Index: Clone + Hash + Eq,
        <T::Index as IndexLike>::Id: Ord,
    {
        TreeTNEvaluator::new(self, indices)?.evaluate_batched(values)
    }

    /// Evaluate the TreeTN at one multi-index.
    ///
    /// This is a convenience wrapper around [`Self::evaluate`] for the common
    /// single-point case.
    ///
    /// # Arguments
    ///
    /// * `indices` - Identifies each site index by full `Index` value. It must
    ///
    ///   enumerate every site index exactly once.
    /// * `values` - One site value for each entry in `indices`.
    ///
    /// # Returns
    ///
    /// The scalar value of this TreeTN at the requested multi-index.
    ///
    /// # Errors
    ///
    /// Returns an error if `values.len() != indices.len()`, if the index list is
    /// invalid, if any value is out of bounds, or if contraction fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let s = DynIndex::new_dyn(3);
    /// let tensor = IdxTensor::from_dense(vec![s.clone()], vec![10.0, 20.0, 30.0])?;
    /// let tree = TreeTN::<IdxTensor, usize>::from_tensors(vec![tensor], vec![0])?;
    ///
    /// let value = tree.evaluate_point(&[s], &[2])?;
    /// assert!((value.real() - 30.0).abs() < 1e-12);
    /// assert!(value.imag().abs() < 1e-12);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn evaluate_point(
        &self,
        indices: &[T::Index],
        values: &[usize],
    ) -> std::result::Result<AnyScalar, TreeTNOperationError>
    where
        T::Index: Clone + Hash + Eq,
        <T::Index as IndexLike>::Id: Ord,
    {
        if values.len() != indices.len() {
            return Err(TreeTNOperationError::index_out_of_bounds(anyhow::anyhow!(
                "TreeTN::evaluate_point: values.len() ({}) != indices.len() ({})",
                values.len(),
                indices.len()
            )));
        }

        let shape = [indices.len(), 1usize];
        let values = ColMajorArrayRef::new(values, &shape)
            .context("TreeTN::evaluate_point: values must contain one point")?;
        let result = self.evaluate(indices, values)?;

        result
            .into_iter()
            .next()
            .ok_or_else(|| anyhow::anyhow!("TreeTN::evaluate_point: evaluation returned no values"))
            .map_err(TreeTNOperationError::from)
    }

    /// Return the dimensions of all internal bond links.
    ///
    /// The dimensions are ordered by sorted node-name edge pairs, giving a stable
    /// profile for reports and examples. Site dimensions are not included.
    ///
    /// # Returns
    ///
    /// A vector containing one dimension for each TreeTN edge.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let s0 = DynIndex::new_dyn(2);
    /// let s1 = DynIndex::new_dyn(2);
    /// let bond = DynIndex::new_dyn(3);
    /// let left = IdxTensor::from_dense(
    ///     vec![s0, bond.clone()],
    ///     vec![1.0_f64; 2 * 3],
    /// )?;
    /// let right = IdxTensor::from_dense(
    ///     vec![bond, s1],
    ///     vec![1.0_f64; 3 * 2],
    /// )?;
    /// let tree = TreeTN::<IdxTensor, usize>::from_tensors(vec![left, right], vec![0, 1])?;
    ///
    /// assert_eq!(tree.link_dims(), vec![3]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn link_dims(&self) -> Vec<usize> {
        let mut edges = self.site_index_network.edges().collect::<Vec<_>>();
        for (left, right) in &mut edges {
            if right < left {
                std::mem::swap(left, right);
            }
        }
        edges.sort();
        edges.dedup();

        edges
            .into_iter()
            .filter_map(|(left, right)| {
                let edge = self.edge_between(&left, &right)?;
                self.bond_index(edge).map(IndexLike::dim)
            })
            .collect()
    }

    /// Returns all site indices and their owning vertex names.
    ///
    /// Returns `(indices, vertex_names)` where `indices[i]` belongs to
    /// vertex `vertex_names[i]`. Vertices appear in
    /// [`node_names`](Self::node_names) order and each vertex's site indices
    /// follow its tensor's leg order ([`node_site_indices`](Self::node_site_indices)),
    /// the same order as [`TensorIndex::external_indices`](tensor4all_core::TensorIndex::external_indices).
    ///
    /// # Errors
    /// Returns [`TreeTNOperationError`] when the site space of a node in
    /// [`Self::node_names`](Self::node_names) cannot be found.
    ///
    /// # Examples
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorLike};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let s0 = DynIndex::new_dyn(2);
    /// let bond = DynIndex::new_dyn(3);
    /// let s1 = DynIndex::new_dyn(2);
    /// let t0 = IdxTensor::from_dense(
    ///     vec![s0.clone(), bond.clone()], vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    /// ).unwrap();
    /// let t1 = IdxTensor::from_dense(
    ///     vec![bond.clone(), s1.clone()], vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    /// ).unwrap();
    /// let tn = TreeTN::<IdxTensor, usize>::from_tensors(vec![t0, t1], vec![0, 1]).unwrap();
    ///
    /// let (indices, vertices) = tn.all_site_indices().unwrap();
    /// assert_eq!(indices.len(), 2);
    /// assert_eq!(vertices.len(), 2);
    ///
    /// // The returned indices contain both s0 and s1
    /// assert!(indices.contains(&s0));
    /// assert!(indices.contains(&s1));
    /// ```
    #[allow(clippy::type_complexity)]
    pub fn all_site_indices(
        &self,
    ) -> std::result::Result<(Vec<T::Index>, Vec<V>), TreeTNOperationError>
    where
        V: Clone,
        T::Index: Clone,
    {
        let mut indices = Vec::new();
        let mut node_names = Vec::new();
        for node_name in self.node_names() {
            let site_indices = self
                .node_site_indices(&node_name)
                .ok_or_else(|| anyhow::anyhow!("Site space not found for node {:?}", node_name))
                .context("all_site_indices: site space must exist")?;
            for index in site_indices {
                indices.push(index);
                node_names.push(node_name.clone());
            }
        }
        Ok((indices, node_names))
    }
}

#[cfg(test)]
mod tests;

impl<V> TreeTN<tensor4all_core::IdxTensor, V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    /// Compute `log(||TreeTN||_F)` on a caller-owned explicit `Session`.
    ///
    /// The runtime-free counterpart of [`TreeTN::log_norm`]: the same single
    /// center selection and the same center-norm computation, while any
    /// canonicalization sweep runs on `session` and publishes plain host-storage
    /// tensors. Nothing here enters another session or the process-global eager
    /// runtime, so a caller that already owns a `Session` can call it
    /// directly.
    ///
    /// The range of [`TreeTN::log_norm`] applies unchanged: the center norm
    /// uses scaled accumulation, so it is never squared before the logarithm.
    ///
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError`] when the network is empty, when
    /// session canonicalization fails, when the center node or tensor is
    /// missing, or when the center's norm cannot be computed.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorLike};
    /// use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let tensor = IdxTensor::from_dense(vec![site], vec![3.0_f64, 4.0])?;
    /// let mut tree = TreeTN::<_, usize>::from_tensors(vec![tensor], vec![0])?;
    ///
    /// let mut backend = CpuBackend::with_threads(1)?;
    /// let mut session = Session::new(backend.engine_mut());
    /// let log_norm = tree.log_norm_on_session(&mut session)?;
    /// assert!((log_norm - 5.0_f64.ln()).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn log_norm_on_session(
        &mut self,
        session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    ) -> std::result::Result<f64, TreeTNOperationError> {
        let n = self.node_count();
        if n == 0 {
            return Err(TreeTNOperationError::invalid_graph(
                anyhow::anyhow!("Cannot compute log_norm of empty TreeTN")
                    .context("log_norm_on_session: network must have at least one node"),
            ));
        }

        let center_name: V =
            if self.is_canonicalized() && self.canonical_form() == Some(CanonicalForm::Unitary) {
                if self.canonical_region.len() == 1 {
                    self.canonical_region
                        .iter()
                        .next()
                        .cloned()
                        .ok_or_else(|| anyhow::anyhow!("Canonical region is empty"))
                        .context("log_norm_on_session: canonical region must contain one center")?
                } else {
                    let min_center = self
                        .canonical_region
                        .iter()
                        .min()
                        .cloned()
                        .ok_or_else(|| anyhow::anyhow!("Canonical region is empty"))
                        .context("log_norm_on_session: canonical region must contain centers")?;
                    self.canonicalize_mut_on_session(
                        std::iter::once(min_center.clone()),
                        CanonicalizationOptions::default(),
                        session,
                    )
                    .context("log_norm_on_session: failed to canonicalize to single site")?;
                    min_center
                }
            } else {
                let min_node_name = self
                    .node_names()
                    .into_iter()
                    .min()
                    .ok_or_else(|| anyhow::anyhow!("No nodes in TreeTN"))
                    .context("log_norm_on_session: network must have nodes")?;
                self.canonicalize_mut_on_session(
                    std::iter::once(min_node_name.clone()),
                    CanonicalizationOptions::default(),
                    session,
                )
                .context("log_norm_on_session: failed to canonicalize")?;
                min_node_name
            };

        let center_node = self
            .node_index(&center_name)
            .ok_or_else(|| anyhow::anyhow!("Center node not found"))
            .context("log_norm_on_session: center node must exist")?;
        let center_tensor = self
            .tensor(center_node)
            .ok_or_else(|| anyhow::anyhow!("Center tensor not found"))
            .context("log_norm_on_session: center tensor must exist")?;

        let norm = tensor4all_core::norm_on_session(session, center_tensor)
            .map_err(|e| TreeTNOperationError::from(anyhow::Error::new(e)))?;
        Ok(norm.ln())
    }

    /// Compute the Frobenius norm of the TreeTN on a caller-owned explicit `Session`.
    ///
    /// `norm = exp(log_norm_on_session)`, with the same overflow limit and the
    /// same canonicalization side effects as [`TreeTN::norm`].
    ///
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError`] under the same conditions as
    /// [`Self::log_norm_on_session`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorLike};
    /// use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let tensor = IdxTensor::from_dense(vec![site], vec![3.0_f64, 4.0])?;
    /// let mut tree = TreeTN::<_, usize>::from_tensors(vec![tensor], vec![0])?;
    ///
    /// let mut backend = CpuBackend::with_threads(1)?;
    /// let mut session = Session::new(backend.engine_mut());
    /// let norm = tree.norm_on_session(&mut session)?;
    /// assert!((norm - 5.0).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn norm_on_session(
        &mut self,
        session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    ) -> std::result::Result<f64, TreeTNOperationError> {
        let log_n = self
            .log_norm_on_session(session)
            .context("norm_on_session: failed to compute log_norm_on_session")?;
        Ok(log_n.exp())
    }

    /// Compute the squared Frobenius norm on a caller-owned explicit `Session`.
    ///
    /// Returns `||self||^2 = norm_on_session()^2`.
    ///
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError`] under the same conditions as
    /// [`Self::norm_on_session`].
    pub fn norm_squared_on_session(
        &mut self,
        session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    ) -> std::result::Result<f64, TreeTNOperationError> {
        let n = self
            .norm_on_session(session)
            .context("norm_squared_on_session: failed to compute norm_on_session")?;
        Ok(n * n)
    }

    /// Scale the TreeTN in place by `scalar` on a caller-owned explicit `Session`.
    ///
    /// Mirrors [`TreeTN::scale_mut`] without entering the process-global backend:
    /// when canonicalized to a single center, only that center tensor is scaled
    /// (preserving canonical form and `ortho_towards`); otherwise the
    /// minimum-named vertex is scaled and the cached canonical region and
    /// orthogonality directions are cleared.
    ///
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError`] when the network is empty, when `scalar`
    /// tracks gradients, when the target tensor is refused by session admission,
    /// or when scaling or tensor replacement fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{AnyScalar, DynIndex, IdxTensor};
    /// use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let tensor = IdxTensor::from_dense(vec![site], vec![1.0_f64, -2.0])?;
    /// let mut tree = TreeTN::<_, usize>::from_tensors(vec![tensor], vec![0])?;
    ///
    /// let mut backend = CpuBackend::with_threads(1)?;
    /// let mut session = Session::new(backend.engine_mut());
    /// tree.scale_mut_on_session(AnyScalar::new_real(3.0), &mut session)?;
    /// assert_eq!(tree.to_dense()?.to_vec::<f64>()?, vec![3.0, -6.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn scale_mut_on_session(
        &mut self,
        scalar: AnyScalar,
        session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    ) -> std::result::Result<(), TreeTNOperationError> {
        self.scale_mut_with(|tensor| {
            tensor4all_core::scale_on_session(session, tensor, scalar)
                .context("scale_mut_on_session: tensor scaling failed")
        })
    }

    /// Return a scaled copy of this TreeTN on a caller-owned explicit `Session`.
    ///
    /// Clones the network and delegates to [`Self::scale_mut_on_session`].
    ///
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError`] under the same conditions as
    /// [`Self::scale_mut_on_session`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{AnyScalar, DynIndex, IdxTensor};
    /// use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let tensor = IdxTensor::from_dense(vec![site], vec![2.0_f64, 5.0])?;
    /// let tree = TreeTN::<_, usize>::from_tensors(vec![tensor], vec![0])?;
    ///
    /// let mut backend = CpuBackend::with_threads(1)?;
    /// let mut session = Session::new(backend.engine_mut());
    /// let scaled = tree.scale_on_session(AnyScalar::new_real(-2.0), &mut session)?;
    /// assert_eq!(scaled.to_dense()?.to_vec::<f64>()?, vec![-4.0, -10.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn scale_on_session(
        &self,
        scalar: AnyScalar,
        session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    ) -> std::result::Result<Self, TreeTNOperationError> {
        let mut cloned = self.clone();
        cloned.scale_mut_on_session(scalar, session)?;
        Ok(cloned)
    }
}
