//! Main Tensor Train type as a wrapper around TreeTN.
//!
//! This module provides the `TensorTrain` type, which represents a Tensor Train
//! (also known as MPS) with orthogonality tracking, inspired by ITensorMPS.jl.
//!
//! Internally, TensorTrain is implemented as a thin wrapper around
//! `TreeTN<IdxTensor, usize>` where node names are site indices (0, 1, 2, ...).

use num_complex::Complex64;
use std::any::TypeId;
use std::collections::{HashMap, HashSet};
use std::env;
use std::ops::Range;
use std::sync::OnceLock;
use std::time::{Duration, Instant};
use tensor4all_core::{
    common_inds, contract_pair, contract_pair_with_operand_options, has_common_inds, DynIndex,
    IndexLike, PairwiseContractionOptions,
};
use tensor4all_core::{
    AnyScalar, Canonical, CommonScalar, DirectSumResult, FactorizeAlg, FactorizeError,
    FactorizeOptions, FactorizeResult, IdxTensor, IdxTensorError, LinearizationOrder, SvdOptions,
    TensorConstructionLike, TensorContractionLike, TensorElement, TensorErrorType,
    TensorFactorizationLike, TensorIndex, TensorVectorSpace,
};
use tensor4all_tensorbackend::invariant_violated;
use tensor4all_treetn::{
    factorize_tensor_to_treetn_with, CanonicalizationOptions, TreeTN, TreeTopology,
    TruncationOptions,
};

use crate::error::{Result, TensorTrainError};
use crate::options::{validate_svd_truncation_options, CanonicalForm, TruncateOptions};

#[derive(Debug, Default)]
struct TensorTrainInnerProfile {
    sim_internal_inds: Duration,
    node_lookup: Duration,
    right_tensor_clone: Duration,
    conj: Duration,
    contract: Duration,
    final_dims: Duration,
    sum: Duration,
}

fn tensortrain_inner_profile_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env::var("T4A_PROFILE_TT_INNER").is_ok())
}

fn profile_tt_inner_section<T>(enabled: bool, slot: &mut Duration, f: impl FnOnce() -> T) -> T {
    if !enabled {
        return f();
    }
    let started = Instant::now();
    let result = f();
    *slot += started.elapsed();
    result
}

fn print_tt_inner_profile(profile: &TensorTrainInnerProfile, length: usize) {
    let total = profile.sim_internal_inds
        + profile.node_lookup
        + profile.right_tensor_clone
        + profile.conj
        + profile.contract
        + profile.final_dims
        + profile.sum;
    eprintln!(
        "tt_inner_profile,L={length},total_ms={:.6},sim_internal_inds_ms={:.6},node_lookup_ms={:.6},right_tensor_clone_ms={:.6},conj_ms={:.6},contract_ms={:.6},final_dims_ms={:.6},sum_ms={:.6}",
        total.as_secs_f64() * 1.0e3,
        profile.sim_internal_inds.as_secs_f64() * 1.0e3,
        profile.node_lookup.as_secs_f64() * 1.0e3,
        profile.right_tensor_clone.as_secs_f64() * 1.0e3,
        profile.conj.as_secs_f64() * 1.0e3,
        profile.contract.as_secs_f64() * 1.0e3,
        profile.final_dims.as_secs_f64() * 1.0e3,
        profile.sum.as_secs_f64() * 1.0e3,
    );
}

/// Tensor Train with orthogonality tracking.
/// This type represents a tensor train as a sequence of tensors with tracked
/// orthogonality limits. It is inspired by ITensorMPS.jl but uses
/// 0-indexed sites (Rust convention).
/// Unlike traditional MPS which assumes one physical index per site, this
/// implementation allows each site to have multiple site indices.
/// # Orthogonality Tracking
/// The tensor train tracks orthogonality using `ortho_region` from the underlying TreeTN:
/// - When `ortho_region` is empty, no orthogonality is assumed
/// - When `ortho_region` contains a single site, that site is the orthogonality center
/// # Implementation
/// Internally wraps `TreeTN<IdxTensor, usize>` where node names are site indices.
/// This allows reuse of TreeTN's canonicalization and contraction algorithms.
/// # Examples
/// Build a 2-site tensor train and query its properties:
/// ```
/// use tensor4all_itensorlike::TensorTrain;
/// use tensor4all_core::{DynIndex, IdxTensor, Index};
/// use tensor4all_core::DynId;
/// // Site indices and link index
/// let s0 = Index::new_with_size(DynId(0), 2);
/// let link = Index::new_with_size(DynId(1), 3);
/// let s1 = Index::new_with_size(DynId(2), 2);
/// let t0 = IdxTensor::from_dense(
///     vec![s0.clone(), link.clone()],
///     (0..6).map(|i| i as f64).collect(),
/// ).unwrap();
/// let t1 = IdxTensor::from_dense(
///     vec![link.clone(), s1.clone()],
///     (0..6).map(|i| i as f64).collect(),
/// ).unwrap();
/// let tt = TensorTrain::new(vec![t0, t1]).unwrap();
/// assert_eq!(tt.len(), 2);
/// assert_eq!(tt.max_bond_dim(), 3);
/// assert!(!tt.is_empty());
/// ```
#[derive(Debug, Clone)]
pub struct TensorTrain {
    /// The underlying TreeTN with linear chain topology.
    /// Node names are usize (0, 1, 2, ...) representing site indices.
    pub(crate) treetn: TreeTN<IdxTensor, usize>,
    /// The canonical form used (if known).
    canonical_form: Option<CanonicalForm>,
}

#[derive(Debug)]
struct PackedSiteTensor<T> {
    left_dim: usize,
    physical_dim: usize,
    right_dim: usize,
    data: Vec<T>,
}

impl<T: Copy> PackedSiteTensor<T> {
    #[cfg(test)]
    fn get(&self, left: usize, physical: usize, right: usize) -> T {
        debug_assert!(left < self.left_dim);
        debug_assert!(physical < self.physical_dim);
        debug_assert!(right < self.right_dim);

        let idx = left + self.left_dim * (physical + self.physical_dim * right);
        self.data[idx]
    }
}

trait NormAccumScalar: CommonScalar {
    fn into_nonnegative_real(self) -> f64;
}

impl NormAccumScalar for f64 {
    fn into_nonnegative_real(self) -> f64 {
        self.max(0.0)
    }
}

impl NormAccumScalar for Complex64 {
    fn into_nonnegative_real(self) -> f64 {
        self.re.max(0.0)
    }
}

fn validate_train_length(length: usize) -> Result<()> {
    let fits = i32::try_from(length)
        .ok()
        .and_then(|len| len.checked_add(1))
        .is_some();
    if !fits {
        return Err(TensorTrainError::InvalidStructure {
            message: format!(
                "TensorTrain length {length} exceeds i32 orthogonality-limit range (length + 1 overflows i32)"
            ),
        });
    }
    Ok(())
}

/// Validate 0-based `TensorTrain` orthogonality limits `(llim, rlim)` for a
/// train of `length` sites and return the single orthogonality center, if any.
///
/// Valid 0-based limits satisfy `-1 <= llim < length` and
/// `llim < rlim <= length + 1` (for an empty train, `llim == -1` and
/// `rlim in 0..=1`). A single orthogonality center exists at `llim + 1` when
/// `llim + 2 == rlim` and `llim + 1 < length`; any other valid range represents
/// no single center (`Ok(None)`).
fn center_from_ortho_limits(llim: i32, rlim: i32, length: usize) -> Result<Option<usize>> {
    let length_i32 =
        i32::try_from(length).map_err(|_| TensorTrainError::InvalidOrthogonalityLimits {
            llim,
            rlim,
            length,
            reason: "length does not fit in i32".to_string(),
        })?;
    let max_rlim =
        length_i32
            .checked_add(1)
            .ok_or_else(|| TensorTrainError::InvalidOrthogonalityLimits {
                llim,
                rlim,
                length,
                reason: "length + 1 overflows i32".to_string(),
            })?;
    if !(-1 <= llim && llim < length_i32 && llim < rlim && rlim <= max_rlim) {
        return Err(TensorTrainError::InvalidOrthogonalityLimits {
            llim,
            rlim,
            length,
            reason: format!("expected -1 <= llim < {length_i32} and llim < rlim <= {max_rlim}"),
        });
    }
    // With -1 <= llim < length_i32 <= i32::MAX - 1, both additions are in range,
    // and checked_add guarantees limit arithmetic never overflows or wraps.
    let center = match (llim.checked_add(1), llim.checked_add(2)) {
        (Some(center_i32), Some(expected_rlim))
            if expected_rlim == rlim && center_i32 < length_i32 =>
        {
            usize::try_from(center_i32).ok()
        }
        _ => None,
    };
    Ok(center)
}

impl TensorTrain {
    /// Create a new tensor train from a vector of tensors.
    ///
    /// The tensor train is created with no assumed orthogonality.
    ///
    /// # Arguments
    ///
    /// * `tensors` - Vector of tensors representing the tensor train
    ///
    /// # Returns
    ///
    /// A new tensor train with no orthogonality.
    ///
    /// Every constructed `TensorTrain` enforces the invariant
    /// `len() + 1 <= i32::MAX`.
    ///
    /// # Errors
    ///
    /// Returns [`TensorTrainError::InvalidStructure`] when
    /// `tensors.len() + 1 > i32::MAX` or when adjacent tensors do not share
    /// exactly one link index, and [`TensorTrainError::TreeTn`] when the
    /// underlying TreeTN construction fails.
    ///
    pub fn new(tensors: Vec<IdxTensor>) -> Result<Self> {
        validate_train_length(tensors.len())?;
        if tensors.is_empty() {
            // Create an empty TreeTN
            let treetn = TreeTN::<IdxTensor, usize>::new();
            return Ok(Self {
                treetn,
                canonical_form: None,
            });
        }

        // Validate that adjacent tensors share exactly one common index (the link)
        for i in 0..tensors.len() - 1 {
            let left = &tensors[i];
            let right = &tensors[i + 1];

            let common = common_inds(left.indices(), right.indices());
            if common.is_empty() {
                return Err(TensorTrainError::InvalidStructure {
                    message: format!(
                        "No common index between tensors at sites {} and {}",
                        i,
                        i + 1
                    ),
                });
            }
            if common.len() > 1 {
                return Err(TensorTrainError::InvalidStructure {
                    message: format!(
                        "Multiple common indices ({}) between tensors at sites {} and {}",
                        common.len(),
                        i,
                        i + 1
                    ),
                });
            }
        }

        // Create node names: 0, 1, 2, ..., n-1
        let node_names: Vec<usize> = (0..tensors.len()).collect();

        // Create TreeTN with from_tensors (auto-connects by shared index IDs)
        let treetn =
            TreeTN::<IdxTensor, usize>::from_tensors(tensors, node_names).map_err(|source| {
                TensorTrainError::tree_tn("failed to build the underlying TreeTN chain", source)
            })?;

        let tt = Self {
            treetn,
            canonical_form: None,
        };
        Ok(tt)
    }

    /// Decompose a dense indexed tensor into a left-canonical tensor train with TT-SVD.
    ///
    /// `site_indices` defines the tensor-train order and must contain every index
    /// of `dense` exactly once. Dense values retain the column-major convention of
    /// [`IdxTensor::from_dense`]: the first index of `dense` varies fastest.
    /// The sweep splits sites from left to right, carries `S Vᴴ` into the next
    /// split, and leaves the orthogonality center at the final site.
    ///
    /// `options.policy` controls each local SVD truncation and
    /// `options.max_bond_dim` independently caps every resulting bond. A local
    /// cutoff is not the final global reconstruction error; measure the latter by
    /// reconstructing with [`Self::to_dense`] and comparing with `dense`.
    ///
    /// This explicitly dense algorithm can require several times the input size
    /// in working memory because each sequential SVD materializes decomposition
    /// workspaces.
    ///
    /// # Errors
    ///
    /// Returns [`TensorTrainError::InvalidStructure`] when `site_indices` is
    /// empty, duplicated, or differs from the indices of `dense`. Returns
    /// [`TensorTrainError::Factorize`] for invalid SVD options or unsupported
    /// input storage, and an operation error if a split or chain construction
    /// fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor, SvdTruncationPolicy};
    /// use tensor4all_itensorlike::{CanonicalForm, SvdOptions, TensorTrain};
    ///
    /// # fn main() -> anyhow::Result<()> {
    /// let sites = [
    ///     DynIndex::new_dyn(2),
    ///     DynIndex::new_dyn(2),
    ///     DynIndex::new_dyn(2),
    /// ];
    /// // Column-major outer product [1, 2] ⊗ [1, 3] ⊗ [1, 4].
    /// let dense = IdxTensor::from_dense(
    ///     sites.to_vec(),
    ///     vec![1.0, 2.0, 3.0, 6.0, 4.0, 8.0, 12.0, 24.0],
    /// )?;
    /// let options = SvdOptions::new()
    ///     .with_policy(SvdTruncationPolicy::new(1.0e-12))
    ///     .with_max_bond_dim(8);
    /// let train = TensorTrain::from_dense(&dense, &sites, &options)?;
    /// let reconstructed = train.to_dense()?;
    ///
    /// assert!(dense.distance(&reconstructed)? < 1.0e-12);
    /// assert_eq!(train.bond_dims(), vec![1, 1]);
    /// assert_eq!(train.ortho_center(), Some(2));
    /// assert_eq!(train.canonical_form(), Some(CanonicalForm::Unitary));
    /// # Ok(())
    /// # }
    /// ```
    pub fn from_dense(
        dense: &IdxTensor,
        site_indices: &[DynIndex],
        options: &SvdOptions,
    ) -> Result<Self> {
        let mut factorize_options = FactorizeOptions::svd();
        if let Some(policy) = options.policy {
            factorize_options = factorize_options.with_svd_policy(policy);
        }
        if let Some(max_bond_dim) = options.max_bond_dim {
            factorize_options = factorize_options.with_max_bond_dim(max_bond_dim);
        }
        factorize_options.validate()?;
        if dense.is_diag() {
            return Err(FactorizeError::UnsupportedStorage(
                "dense TT-SVD does not accept diagonal storage",
            )
            .into());
        }
        if !(dense.is_f64() || dense.is_c64()) {
            return Err(FactorizeError::UnsupportedStorage(
                "dense TT-SVD currently supports only f64 and Complex64 tensors",
            )
            .into());
        }

        if site_indices.is_empty() {
            return Err(TensorTrainError::InvalidStructure {
                message: "dense TT-SVD requires at least one site index".into(),
            });
        }
        let requested: HashSet<_> = site_indices.iter().cloned().collect();
        if requested.len() != site_indices.len() {
            return Err(TensorTrainError::InvalidStructure {
                message: "dense TT-SVD site indices must be unique".into(),
            });
        }
        let dense_indices: HashSet<_> = dense.indices().iter().cloned().collect();
        if dense_indices.len() != dense.indices().len()
            || requested.len() != dense_indices.len()
            || requested != dense_indices
        {
            return Err(TensorTrainError::InvalidStructure {
                message: "dense TT-SVD site indices must match every dense tensor index exactly"
                    .into(),
            });
        }

        let nodes: HashMap<_, _> = site_indices
            .iter()
            .cloned()
            .enumerate()
            .map(|(site, index)| (site, vec![index]))
            .collect();
        let edges = (0..site_indices.len().saturating_sub(1))
            .map(|site| (site, site + 1))
            .collect();
        let topology = TreeTopology::new(nodes, edges);
        let center = site_indices.len() - 1;
        let tree = factorize_tensor_to_treetn_with(dense, &topology, factorize_options, &center)
            .map_err(|error| {
                TensorTrainError::operation_source(
                    "Dense TT-SVD decomposition failed",
                    anyhow::Error::new(error),
                )
            })?;
        Self::from_inner(tree, Some(CanonicalForm::Unitary))
    }

    /// Create a new tensor train with specified orthogonality center.
    ///
    /// This is useful when constructing a tensor train that is already in canonical form.
    ///
    /// # Arguments
    ///
    /// * `tensors` - Vector of tensors representing the tensor train
    /// * `llim` - Left orthogonality limit; validated with `rlim` against `tensors.len()` (`-1 <= llim < len()` and `llim < rlim <= len() + 1`), returning [`TensorTrainError::InvalidOrthogonalityLimits`] when out of range
    /// * `rlim` - Right orthogonality limit; validated with `llim` against `tensors.len()` (`-1 <= llim < len()` and `llim < rlim <= len() + 1`), returning [`TensorTrainError::InvalidOrthogonalityLimits`] when out of range
    /// * `canonical_form` - The method used for canonicalization (if any)
    /// # Errors
    ///
    /// Propagates the [`TensorTrainError::InvalidStructure`] and
    /// [`TensorTrainError::TreeTn`] errors of [`TensorTrain::new`], returns
    /// [`TensorTrainError::InvalidOrthogonalityLimits`] when `(llim, rlim)` is
    /// out of range for `tensors.len()`, and returns [`TensorTrainError::TreeTn`]
    /// when the deduced canonical region cannot be set.
    ///
    pub fn with_ortho(
        tensors: Vec<IdxTensor>,
        llim: i32,
        rlim: i32,
        canonical_form: Option<CanonicalForm>,
    ) -> Result<Self> {
        let mut tt = Self::new(tensors)?;

        if let Some(center) = center_from_ortho_limits(llim, rlim, tt.len())? {
            tt.apply_ortho_center(Some(center))?;
        }

        tt.canonical_form = canonical_form;
        Ok(tt)
    }

    /// Create a TensorTrain from an existing TreeTN and canonical form.
    ///
    /// This is a crate-internal constructor used by `contract` and `linsolve`.
    pub(crate) fn from_inner(
        treetn: TreeTN<IdxTensor, usize>,
        canonical_form: Option<CanonicalForm>,
    ) -> Result<Self> {
        validate_train_length(treetn.node_count())?;
        let mut node_names = treetn.node_names();
        node_names.sort_unstable();
        let mut tt = Self {
            treetn,
            canonical_form,
        };
        for (site, old_name) in node_names.into_iter().enumerate() {
            if old_name != site {
                tt.treetn.rename_node(&old_name, site).map_err(|source| {
                    TensorTrainError::tree_tn(
                        format!("failed to renumber TreeTN site {old_name} to {site}"),
                        source,
                    )
                })?;
            }
        }
        Ok(tt)
    }

    /// Create a tensor train from a linear-chain [`TreeTN`].
    ///
    /// The input tree must use `usize` node names and represent a tensor-train
    /// chain. Node names are renumbered to `0..len` when necessary. Site tensor
    /// index order is preserved.
    ///
    /// # Errors
    ///
    /// Returns [`TensorTrainError::TreeTn`] when the input TreeTN is not a
    /// linear chain, and [`TensorTrainError::InvalidStructure`] when
    /// `treetn.node_count() + 1 > i32::MAX` or when its nodes cannot be
    /// renumbered to sites `0..len`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_itensorlike::TensorTrain;
    /// use tensor4all_treetn::TreeTN;
    ///
    /// # fn main() -> anyhow::Result<()> {
    /// let site0 = DynIndex::new_dyn(2);
    /// let link = DynIndex::new_bond(1)?;
    /// let site1 = DynIndex::new_dyn(2);
    /// let t0 = IdxTensor::from_dense(vec![site0, link.clone()], vec![1.0, 0.0])?;
    /// let t1 = IdxTensor::from_dense(vec![link, site1], vec![2.0, 0.0])?;
    /// let tree = TreeTN::from_tensors(vec![t0, t1], vec![0usize, 1usize])?;
    ///
    /// let tt = TensorTrain::from_treetn(tree)?;
    /// assert_eq!(tt.len(), 2);
    /// assert_eq!(
    ///     tt.site_indices()
    ///         .into_iter()
    ///         .map(|indices| indices.into_iter().map(|idx| idx.size()).collect::<Vec<_>>())
    ///         .collect::<Vec<_>>(),
    ///     vec![vec![2], vec![2]]
    /// );
    /// # Ok(())
    /// # }
    /// ```
    pub fn from_treetn(treetn: TreeTN<IdxTensor, usize>) -> Result<Self> {
        treetn.validate_linear_chain().map_err(|source| {
            TensorTrainError::tree_tn("TensorTrain requires a linear-chain TreeTN", source)
        })?;
        Self::from_inner(treetn, None)
    }

    /// Consume this tensor train and return its underlying [`TreeTN`].
    ///
    /// Use this when a chain MPS must be passed to APIs that operate on general
    /// tree tensor networks. The returned tree preserves the tensor and index
    /// metadata stored in the tensor train.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_itensorlike::TensorTrain;
    ///
    /// # fn main() -> anyhow::Result<()> {
    /// let site = DynIndex::new_dyn(2);
    /// let tensor = IdxTensor::from_dense(vec![site], vec![1.0, 2.0])?;
    /// let tt = TensorTrain::new(vec![tensor])?;
    ///
    /// let tree = tt.into_treetn();
    /// assert_eq!(tree.node_count(), 1);
    /// # Ok(())
    /// # }
    /// ```
    pub fn into_treetn(self) -> TreeTN<IdxTensor, usize> {
        self.treetn
    }

    /// Get a reference to the underlying TreeTN.
    ///
    /// This is a crate-internal accessor used by `contract` and `linsolve`.
    pub(crate) fn as_treetn(&self) -> &TreeTN<IdxTensor, usize> {
        &self.treetn
    }

    /// Number of sites (tensors) in the tensor train.
    #[inline]
    pub fn len(&self) -> usize {
        self.treetn.node_count()
    }

    /// Check if the tensor train is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.treetn.node_count() == 0
    }

    fn apply_ortho_center(&mut self, center: Option<usize>) -> Result<()> {
        match center {
            Some(site) => self
                .treetn
                .set_canonical_region(vec![site])
                .map_err(|source| {
                    TensorTrainError::tree_tn(
                        format!("failed to set the canonical region to site {site}"),
                        source,
                    )
                }),
            None => self
                .treetn
                .set_canonical_region(Vec::<usize>::new())
                .map_err(|source| {
                    TensorTrainError::tree_tn("failed to clear the canonical region", source)
                }),
        }
    }

    /// Left orthogonality limit.
    ///
    /// Sites `0..=llim` are guaranteed to be left-orthogonal.
    /// Returns `-1` if no sites are left-orthogonal.
    ///
    /// Every constructed `TensorTrain` maintains the invariant
    /// `len() + 1 <= i32::MAX` (checked on construction and physically bounded
    /// by allocation size), so the 0-based limit always fits in `i32`.
    ///
    /// # Panics
    ///
    /// Panics only if the internal `len() + 1 <= i32::MAX` construction invariant is violated.
    #[inline]
    pub fn llim(&self) -> i32 {
        match self.ortho_center() {
            Some(center) => i32::try_from(center)
                .ok()
                .and_then(|value| value.checked_sub(1))
                .unwrap_or_else(|| {
                    invariant_violated(
                        "TensorTrain::llim",
                        format!("orthogonality center {center} does not fit in i32"),
                    )
                }),
            None => -1,
        }
    }

    /// Right orthogonality limit.
    ///
    /// Sites `rlim..len()` are guaranteed to be right-orthogonal.
    /// Returns `len() + 1` if no sites are right-orthogonal.
    ///
    /// Every constructed `TensorTrain` maintains the invariant
    /// `len() + 1 <= i32::MAX` (checked on construction and physically bounded
    /// by allocation size), so `len() + 1` and `center + 1` always fit in `i32`.
    ///
    /// # Panics
    ///
    /// Panics only if the internal `len() + 1 <= i32::MAX` construction invariant is violated.
    #[inline]
    pub fn rlim(&self) -> i32 {
        let base = self.ortho_center().unwrap_or_else(|| self.len());
        i32::try_from(base)
            .ok()
            .and_then(|value| value.checked_add(1))
            .unwrap_or_else(|| {
                invariant_violated(
                    "TensorTrain::rlim",
                    format!("site index/count {base} + 1 overflows i32"),
                )
            })
    }

    /// Set the left orthogonality limit.
    ///
    /// Uses the current [`Self::rlim`] together with `llim` to update the
    /// tracked orthogonality center. Valid limits satisfy
    /// `-1 <= llim < len()` and `llim < self.rlim()`. If the pair does not
    /// define a single center (`llim + 2 == rlim` with `llim + 1 < len()`),
    /// the canonical region is cleared.
    ///
    /// # Errors
    ///
    /// Returns [`TensorTrainError::InvalidOrthogonalityLimits`] when `llim` is
    /// out of range (including `i32::MIN`, `i32::MAX`, values `< -1`, values
    /// `>= len()`, or values `>= self.rlim()`), leaving the canonical region
    /// unchanged. Returns [`TensorTrainError::TreeTn`] if updating the
    /// underlying canonical region fails.
    #[inline]
    pub fn set_llim(&mut self, llim: i32) -> Result<()> {
        let rlim = self.rlim();
        let center = center_from_ortho_limits(llim, rlim, self.len())?;
        self.apply_ortho_center(center)
    }

    /// Set the right orthogonality limit.
    ///
    /// Uses the current [`Self::llim`] together with `rlim` to update the
    /// tracked orthogonality center. Valid limits satisfy
    /// `self.llim() < rlim <= len() + 1`. If the pair does not define a single
    /// center (`llim + 2 == rlim` with `llim + 1 < len()`), the canonical
    /// region is cleared.
    ///
    /// # Errors
    ///
    /// Returns [`TensorTrainError::InvalidOrthogonalityLimits`] when `rlim` is
    /// out of range (including `i32::MIN`, `i32::MAX`, values `<= self.llim()`,
    /// or values `> len() + 1`), leaving the canonical region unchanged.
    /// Returns [`TensorTrainError::TreeTn`] if updating the underlying
    /// canonical region fails.
    #[inline]
    pub fn set_rlim(&mut self, rlim: i32) -> Result<()> {
        let llim = self.llim();
        let center = center_from_ortho_limits(llim, rlim, self.len())?;
        self.apply_ortho_center(center)
    }

    /// Get the orthogonality center range.
    ///
    /// Returns the range of sites that may not be orthogonal.
    /// If the tensor train is fully left-orthogonal, returns an empty range at the end.
    /// If the tensor train is fully right-orthogonal, returns an empty range at the beginning.
    pub fn ortho_lims(&self) -> Range<usize> {
        match self.ortho_center() {
            Some(center) => center..center.saturating_add(1).min(self.len()),
            None => 0..self.len(),
        }
    }

    /// Check if the tensor train has a single orthogonality center.
    ///
    /// Returns true if there is exactly one site that is not guaranteed to be orthogonal.
    #[inline]
    #[doc(alias = "isortho")]
    pub fn is_ortho(&self) -> bool {
        self.treetn.canonical_region().len() == 1
    }

    /// Get the orthogonality center (0-indexed).
    ///
    /// Returns `Some(site)` if the tensor train has a single orthogonality center,
    /// `None` otherwise.
    #[doc(alias = "orthocenter")]
    pub fn ortho_center(&self) -> Option<usize> {
        let region = self.treetn.canonical_region();
        if region.len() == 1 {
            // Node name IS the site index since V = usize
            region.iter().next().copied()
        } else {
            None
        }
    }

    /// Get the canonicalization method used.
    #[inline]
    pub fn canonical_form(&self) -> Option<CanonicalForm> {
        self.canonical_form
    }

    /// Set the canonicalization method.
    #[inline]
    pub fn set_canonical_form(&mut self, method: Option<CanonicalForm>) {
        self.canonical_form = method;
    }

    /// Get a reference to the tensor at the given site.
    ///
    /// Use [`Self::tensors`] for an infallible iteration over the sites that
    /// resolve.
    ///
    /// # Errors
    ///
    /// Returns [`TensorTrainError::SiteOutOfBounds`] when `site >= self.len()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynId, Index, IdxTensor};
    /// use tensor4all_itensorlike::{TensorTrain, TensorTrainError};
    ///
    /// let s0 = Index::new_with_size(DynId(0), 2);
    /// let link = Index::new_with_size(DynId(1), 3);
    /// let s1 = Index::new_with_size(DynId(2), 2);
    /// let t0 = IdxTensor::from_dense(vec![s0.clone(), link.clone()], vec![1.0; 6]).unwrap();
    /// let t1 = IdxTensor::from_dense(vec![link, s1], vec![2.0; 6]).unwrap();
    /// let tt = TensorTrain::new(vec![t0, t1]).unwrap();
    ///
    /// assert_eq!(tt.tensor(0).unwrap().indices()[0], s0);
    /// assert!(matches!(
    ///     tt.tensor(2),
    ///     Err(TensorTrainError::SiteOutOfBounds { site: 2, length: 2 })
    /// ));
    /// ```
    #[inline]
    pub fn tensor(&self, site: usize) -> Result<&IdxTensor> {
        if site >= self.len() {
            return Err(TensorTrainError::SiteOutOfBounds {
                site,
                length: self.len(),
            });
        }
        let node_idx =
            self.treetn
                .node_index(&site)
                .ok_or_else(|| TensorTrainError::SiteOutOfBounds {
                    site,
                    length: self.len(),
                })?;
        self.treetn
            .tensor(node_idx)
            .ok_or_else(|| TensorTrainError::SiteOutOfBounds {
                site,
                length: self.len(),
            })
    }

    /// Get a mutable reference to the tensor at the given site.
    ///
    /// Mutating a tensor through this accessor invalidates the recorded
    /// canonical form: the train's form and the underlying gauge state are
    /// cleared, because the new tensor need not be the isometry the recorded
    /// directions assume. A later non-forced [`Self::orthogonalize`] therefore
    /// sweeps every bond again instead of moving along the path only.
    ///
    /// # Errors
    ///
    /// Returns [`TensorTrainError::SiteOutOfBounds`] when `site >= self.len()`,
    /// and [`TensorTrainError::InvalidStructure`] when the mapped node has no
    /// tensor.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynId, Index, IdxTensor};
    /// use tensor4all_itensorlike::TensorTrain;
    ///
    /// let s0 = Index::new_with_size(DynId(0), 2);
    /// let link = Index::new_with_size(DynId(1), 3);
    /// let s1 = Index::new_with_size(DynId(2), 2);
    /// let t0 = IdxTensor::from_dense(vec![s0.clone(), link.clone()], vec![1.0; 6]).unwrap();
    /// let t1 = IdxTensor::from_dense(vec![link, s1], vec![2.0; 6]).unwrap();
    /// let mut tt = TensorTrain::new(vec![t0, t1]).unwrap();
    ///
    /// assert_eq!(tt.tensor_mut(0).unwrap().indices()[0], s0);
    /// assert!(tt.tensor_mut(2).is_err());
    /// ```
    #[inline]
    pub fn tensor_mut(&mut self, site: usize) -> Result<&mut IdxTensor> {
        if site >= self.len() {
            return Err(TensorTrainError::SiteOutOfBounds {
                site,
                length: self.len(),
            });
        }
        let length = self.len();
        let node_idx = self
            .treetn
            .node_index(&site)
            .ok_or(TensorTrainError::SiteOutOfBounds { site, length })?;
        let tensor =
            self.treetn
                .tensor_mut(node_idx)
                .ok_or_else(|| TensorTrainError::InvalidStructure {
                    message: format!("missing tensor storage for site {site}"),
                })?;
        // `TreeTN::tensor_mut` cleared the recorded gauge; the train's own form
        // claim goes with it.
        self.canonical_form = None;
        Ok(tensor)
    }

    /// Get a reference to all tensors.
    #[inline]
    pub fn tensors(&self) -> Vec<&IdxTensor> {
        (0..self.len())
            .filter_map(|site| {
                let node_idx = self.treetn.node_index(&site)?;
                self.treetn.tensor(node_idx)
            })
            .collect()
    }

    /// Get a mutable reference to all tensors.
    ///
    /// Mutating a tensor through this accessor invalidates the recorded
    /// canonical form: the train's form and the underlying gauge state are
    /// cleared, because a new tensor need not be the isometry the recorded
    /// directions assume. A later non-forced [`Self::orthogonalize`] therefore
    /// sweeps every bond again instead of moving along the path only.
    ///
    /// # Errors
    ///
    /// Returns [`TensorTrainError::SiteOutOfBounds`] when a site in `0..len`
    /// has no mapped node, and [`TensorTrainError::InvalidStructure`] when a
    /// mapped node has no tensor.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynId, Index, IdxTensor};
    /// use tensor4all_itensorlike::TensorTrain;
    ///
    /// let s0 = Index::new_with_size(DynId(0), 2);
    /// let link = Index::new_with_size(DynId(1), 3);
    /// let s1 = Index::new_with_size(DynId(2), 2);
    /// let t0 = IdxTensor::from_dense(vec![s0, link.clone()], vec![1.0; 6]).unwrap();
    /// let t1 = IdxTensor::from_dense(vec![link, s1], vec![2.0; 6]).unwrap();
    /// let mut tt = TensorTrain::new(vec![t0, t1]).unwrap();
    ///
    /// let tensors = tt.tensors_mut().unwrap();
    /// assert_eq!(tensors.len(), 2);
    /// assert_eq!(tensors[0].indices().len(), 2);
    /// assert_eq!(tensors[1].indices().len(), 2);
    /// ```
    #[inline]
    pub fn tensors_mut(&mut self) -> Result<Vec<&mut IdxTensor>> {
        self.canonical_form = None;
        let length = self.len();
        let node_indices: Vec<_> = (0..length)
            .map(|site| {
                self.treetn
                    .node_index(&site)
                    .ok_or(TensorTrainError::SiteOutOfBounds { site, length })
            })
            .collect::<Result<_>>()?;
        let mut tensor_ptrs = Vec::with_capacity(node_indices.len());
        for (site, node_idx) in node_indices.into_iter().enumerate() {
            let tensor = self.treetn.tensor_mut(node_idx).ok_or_else(|| {
                TensorTrainError::InvalidStructure {
                    message: format!("missing tensor storage for site {site}"),
                }
            })?;
            tensor_ptrs.push(tensor as *mut IdxTensor);
        }

        // SAFETY: TensorTrain site names are unique, so each site resolves to a
        // distinct TreeTN node. We collect at most one pointer per node and do
        // not mutate the network structure before converting those pointers back
        // into mutable references.
        Ok(unsafe { tensor_ptrs.into_iter().map(|tensor| &mut *tensor).collect() })
    }

    /// Get the link index between sites `i` and `i+1`.
    ///
    /// Returns `None` if `i >= len() - 1` or if no common index exists.
    pub fn linkind(&self, i: usize) -> Option<DynIndex> {
        if i >= self.len().saturating_sub(1) {
            return None;
        }

        let left_node = self.treetn.node_index(&i)?;
        let right_node = self.treetn.node_index(&(i + 1))?;
        let left = self.treetn.tensor(left_node)?;
        let right = self.treetn.tensor(right_node)?;
        let common = common_inds(left.indices(), right.indices());
        common.into_iter().next()
    }

    /// Get all link indices.
    ///
    /// Returns a vector of length `len() - 1` containing the link indices.
    pub fn link_indices(&self) -> Vec<DynIndex> {
        (0..self.len().saturating_sub(1))
            .filter_map(|i| self.linkind(i))
            .collect()
    }

    /// Create a copy with all link indices replaced by new unique IDs.
    ///
    /// This is useful for computing inner products where two tensor trains
    /// share link indices. By simulating (replacing) the link indices in one
    /// of the tensor trains, they can be contracted over site indices only.
    ///
    /// # Returns
    ///
    /// A tensor train with the same site indices and fresh link indices.
    ///
    /// # Errors
    ///
    /// Returns [`TensorTrainError::OperationErrorSource`] when replacing a link
    /// index fails, [`TensorTrainError::InvalidStructure`] when the rebuilt
    /// train is not a valid chain, and [`TensorTrainError::TreeTn`] when the
    /// rebuilt chain's TreeTN construction fails.
    ///
    pub fn sim_link_indices(&self) -> Result<Self> {
        if self.len() <= 1 {
            return Ok(self.clone());
        }

        // Build replacement pairs: (old_link, new_link) for each link index
        let old_links = self.link_indices();
        let new_links: Vec<_> = old_links.iter().map(|idx| idx.sim()).collect();
        let replacements: Vec<_> = old_links
            .iter()
            .cloned()
            .zip(new_links.iter().cloned())
            .collect();

        // Replace link indices in each tensor and rebuild
        let mut new_tensors = Vec::with_capacity(self.len());
        for site in 0..self.len() {
            let tensor = self.tensor(site)?;
            let mut new_tensor = tensor.clone();
            for (old_idx, new_idx) in &replacements {
                new_tensor = new_tensor.replaceind(old_idx, new_idx).map_err(|err| {
                    TensorTrainError::operation_source(
                        "failed to replace simulated link index",
                        anyhow::Error::new(err),
                    )
                })?;
            }
            new_tensors.push(new_tensor);
        }

        Self::new(new_tensors)
    }

    fn has_simple_linear_links(&self) -> Result<bool> {
        if self.len() <= 1 {
            return Ok(true);
        }

        for site in 0..self.len() - 1 {
            let left = self.tensor(site)?;
            let right = self.tensor(site + 1)?;
            if common_inds(left.indices(), right.indices()).len() > 1 {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn with_explicit_unit_links(&self) -> Result<Self> {
        if self.len() <= 1 {
            return Ok(self.clone());
        }

        let mut tensors = (0..self.len())
            .map(|site| self.tensor(site).cloned())
            .collect::<Result<Vec<_>>>()?;
        for site in 0..tensors.len() - 1 {
            let common = common_inds(tensors[site].indices(), tensors[site + 1].indices());
            if common.len() > 1 {
                let fused_dim = common.iter().try_fold(1usize, |acc, index| {
                    acc.checked_mul(index.dim())
                        .ok_or_else(|| TensorTrainError::InvalidStructure {
                            message: "parallel link fusion would overflow index dimension"
                                .to_string(),
                        })
                })?;
                let fused_link = DynIndex::new_dyn(fused_dim);
                tensors[site] = tensors[site]
                    .fuse_indices(&common, fused_link.clone(), LinearizationOrder::ColumnMajor)
                    .map_err(|e| {
                        TensorTrainError::operation_source(
                            "failed to fuse parallel TT links",
                            anyhow::Error::new(e),
                        )
                    })?;
                tensors[site + 1] = tensors[site + 1]
                    .fuse_indices(&common, fused_link, LinearizationOrder::ColumnMajor)
                    .map_err(|e| {
                        TensorTrainError::operation_source(
                            "failed to fuse parallel TT links",
                            anyhow::Error::new(e),
                        )
                    })?;
                continue;
            }
            if common.len() == 1 {
                continue;
            }

            let link = DynIndex::new_dyn(1);
            let left_link = <IdxTensor as TensorConstructionLike>::ones(std::slice::from_ref(
                &link,
            ))
            .map_err(|e| {
                TensorTrainError::operation_source(
                    "failed to build implicit unit link tensor",
                    anyhow::Error::new(e),
                )
            })?;
            tensors[site] = tensors[site].outer_product(&left_link).map_err(|e| {
                TensorTrainError::operation_source(
                    "failed to attach implicit unit link",
                    anyhow::Error::new(e),
                )
            })?;

            let right_link = <IdxTensor as TensorConstructionLike>::ones(&[link]).map_err(|e| {
                TensorTrainError::operation_source(
                    "failed to build implicit unit link tensor",
                    anyhow::Error::new(e),
                )
            })?;
            tensors[site + 1] = tensors[site + 1].outer_product(&right_link).map_err(|e| {
                TensorTrainError::operation_source(
                    "failed to attach implicit unit link",
                    anyhow::Error::new(e),
                )
            })?;
        }

        Self::new(tensors)
    }

    /// Get the site indices (non-link indices) for all sites.
    ///
    /// For each site, returns a vector of indices that are not shared with
    /// adjacent tensors (i.e., the "physical" or "site" indices).
    pub fn site_indices(&self) -> Vec<Vec<DynIndex>> {
        if self.is_empty() {
            return Vec::new();
        }

        let mut result = Vec::with_capacity(self.len());

        for i in 0..self.len() {
            let Ok(tensor) = self.tensor(i) else {
                return Vec::new();
            };
            let mut site_inds: Vec<DynIndex> = tensor.indices().to_vec();

            // Remove link to left neighbor
            if i > 0 {
                if let Some(link) = self.linkind(i - 1) {
                    site_inds.retain(|idx| idx != &link);
                }
            }

            // Remove link to right neighbor
            if i < self.len() - 1 {
                if let Some(link) = self.linkind(i) {
                    site_inds.retain(|idx| idx != &link);
                }
            }

            result.push(site_inds);
        }

        result
    }

    /// Get the bond dimension at link `i` (between sites `i` and `i+1`).
    ///
    /// Returns `None` if `i >= len() - 1`.
    pub fn bond_dim(&self, i: usize) -> Option<usize> {
        self.linkind(i).map(|idx| idx.size())
    }

    /// Get all bond dimensions.
    ///
    /// Returns a vector of length `len() - 1`.
    pub fn bond_dims(&self) -> Vec<usize> {
        self.link_indices().iter().map(|idx| idx.size()).collect()
    }

    /// Get the maximum bond dimension.
    pub fn max_bond_dim(&self) -> usize {
        self.bond_dims().into_iter().max().unwrap_or(1)
    }

    /// Check if two adjacent tensors share an index.
    pub fn haslink(&self, i: usize) -> bool {
        if i >= self.len().saturating_sub(1) {
            return false;
        }
        let left_node = self.treetn.node_index(&i);
        let right_node = self.treetn.node_index(&(i + 1));
        match (left_node, right_node) {
            (Some(l), Some(r)) => {
                let left = self.treetn.tensor(l);
                let right = self.treetn.tensor(r);
                match (left, right) {
                    (Some(l), Some(r)) => has_common_inds(l.indices(), r.indices()),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Replace the tensor at the given site.
    ///
    /// This invalidates orthogonality tracking.
    fn set_tensor_raw(&mut self, site: usize, tensor: IdxTensor) -> Result<()> {
        let node_idx =
            self.treetn
                .node_index(&site)
                .ok_or_else(|| TensorTrainError::SiteOutOfBounds {
                    site,
                    length: self.len(),
                })?;
        self.treetn
            .replace_tensor(node_idx, tensor)
            .map_err(|source| {
                TensorTrainError::tree_tn(
                    format!("failed to replace the tensor at site {site}"),
                    source,
                )
            })?;
        Ok(())
    }

    /// Replace the tensor at the given site.
    ///
    /// This invalidates orthogonality tracking.
    ///
    /// # Errors
    ///
    /// Returns [`TensorTrainError::SiteOutOfBounds`] when `site >= self.len()`,
    /// and [`TensorTrainError::TreeTn`] when the tensor cannot be replaced or
    /// the canonical region cannot be cleared.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynId, Index, IdxTensor};
    /// use tensor4all_itensorlike::TensorTrain;
    ///
    /// let s0 = Index::new_with_size(DynId(0), 2);
    /// let link = Index::new_with_size(DynId(1), 3);
    /// let s1 = Index::new_with_size(DynId(2), 2);
    /// let t0 = IdxTensor::from_dense(vec![s0.clone(), link.clone()], vec![1.0; 6]).unwrap();
    /// let t1 = IdxTensor::from_dense(vec![link.clone(), s1], vec![2.0; 6]).unwrap();
    /// let mut tt = TensorTrain::new(vec![t0, t1]).unwrap();
    ///
    /// let replacement = IdxTensor::from_dense(vec![s0, link], vec![4.0; 6]).unwrap();
    /// tt.set_tensor(0, replacement).unwrap();
    /// assert!(tt.set_tensor(2, tt.tensor(0).unwrap().clone()).is_err());
    /// ```
    pub fn set_tensor(&mut self, site: usize, tensor: IdxTensor) -> Result<()> {
        self.set_tensor_raw(site, tensor)?;
        // Invalidate orthogonality
        self.treetn
            .set_canonical_region(Vec::<usize>::new())
            .map_err(|source| {
                TensorTrainError::tree_tn(
                    "failed to invalidate the canonical region after replacing a site tensor",
                    source,
                )
            })?;
        Ok(())
    }

    /// Orthogonalize the tensor train to have orthogonality center at the given site.
    ///
    /// This function performs a series of factorizations to make the tensor train
    /// canonical with orthogonality center at `site`.
    ///
    /// # Arguments
    ///
    /// * `site` - The target site for the orthogonality center (0-indexed)
    ///
    /// # Errors
    ///
    /// Returns an error if the factorization fails or if the site is out of bounds.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_itensorlike::TensorTrain;
    /// use tensor4all_core::{DynIndex, IdxTensor, Index, DynId};
    ///
    /// let s0 = Index::new_with_size(DynId(0), 2);
    /// let link = Index::new_with_size(DynId(1), 3);
    /// let s1 = Index::new_with_size(DynId(2), 2);
    ///
    /// let t0 = IdxTensor::from_dense(
    ///     vec![s0.clone(), link.clone()],
    ///     (0..6).map(|i| i as f64).collect(),
    /// ).unwrap();
    /// let t1 = IdxTensor::from_dense(
    ///     vec![link.clone(), s1.clone()],
    ///     (0..6).map(|i| i as f64).collect(),
    /// ).unwrap();
    ///
    /// let mut tt = TensorTrain::new(vec![t0, t1]).unwrap();
    /// assert!(!tt.is_ortho());
    ///
    /// // Orthogonalize to site 0
    /// tt.orthogonalize(0).unwrap();
    /// assert!(tt.is_ortho());
    /// assert_eq!(tt.ortho_center(), Some(0));
    /// ```
    pub fn orthogonalize(&mut self, site: usize) -> Result<()> {
        self.orthogonalize_with(site, CanonicalForm::Unitary)
    }

    /// Orthogonalize with a specified canonical form.
    ///
    /// When the train is already canonical in `form`, only the bonds between
    /// the current center and `site` are re-factorized (for the unitary form);
    /// otherwise every bond is swept.
    ///
    /// # Arguments
    ///
    /// * `site` - The target site for the orthogonality center (0-indexed)
    /// * `form` - The canonical form to use:
    ///
    ///   - `Unitary`: Uses QR decomposition, each tensor is isometric
    ///   - `LU`: Uses LU decomposition, one factor has unit diagonal
    ///   - `CI`: Uses Cross Interpolation
    /// # Errors
    ///
    /// Returns [`TensorTrainError::Empty`] when the train has no sites,
    /// [`TensorTrainError::SiteOutOfBounds`] when `site >= self.len()`, and
    /// [`TensorTrainError::TreeTn`] when canonicalization fails.
    ///
    pub fn orthogonalize_with(&mut self, site: usize, form: CanonicalForm) -> Result<()> {
        if self.is_empty() {
            return Err(TensorTrainError::Empty);
        }
        if site >= self.len() {
            return Err(TensorTrainError::SiteOutOfBounds {
                site,
                length: self.len(),
            });
        }

        // Use TreeTN's canonicalize (accepts node names and CanonicalizationOptions)
        // Since V = usize, node names are site indices. When the train is
        // already canonical in `form`, the non-forced options let TreeTN move
        // the center along the path only; otherwise every bond is swept.
        let options = if self.canonical_form == Some(form)
            && self.treetn.canonical_form() == Some(form)
            && self.treetn.is_canonicalized()
        {
            CanonicalizationOptions::default().with_form(form)
        } else {
            CanonicalizationOptions::forced().with_form(form)
        };
        self.treetn = std::mem::take(&mut self.treetn)
            .canonicalize(vec![site], options)
            .map_err(|source| {
                TensorTrainError::tree_tn(
                    format!("failed to canonicalize towards site {site}"),
                    source,
                )
            })?;

        self.canonical_form = Some(form);
        Ok(())
    }

    /// Truncate the tensor train bond dimensions.
    ///
    /// This delegates to the TreeTN's truncate_mut method, which performs a
    /// two-site sweep with Euler tour traversal for optimal truncation.
    ///
    /// # Errors
    ///
    /// Returns an error when `options` has a zero `max_bond_dim` or an invalid
    /// SVD policy (rejected before any work), and
    /// [`TensorTrainError::TreeTn`] when the underlying TreeTN truncation fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_itensorlike::{TensorTrain, TruncateOptions};
    /// use tensor4all_core::{DynIndex, IdxTensor, Index, DynId};
    ///
    /// // Build a 3-site tensor train with bond dimension 4
    /// let s0 = Index::new_with_size(DynId(0), 2);
    /// let l01 = Index::new_with_size(DynId(1), 4);
    /// let s1 = Index::new_with_size(DynId(2), 2);
    /// let l12 = Index::new_with_size(DynId(3), 4);
    /// let s2 = Index::new_with_size(DynId(4), 2);
    ///
    /// let t0 = IdxTensor::from_dense(
    ///     vec![s0.clone(), l01.clone()],
    ///     (0..8).map(|i| i as f64).collect(),
    /// ).unwrap();
    /// let t1 = IdxTensor::from_dense(
    ///     vec![l01.clone(), s1.clone(), l12.clone()],
    ///     (0..32).map(|i| i as f64).collect(),
    /// ).unwrap();
    /// let t2 = IdxTensor::from_dense(
    ///     vec![l12.clone(), s2.clone()],
    ///     (0..8).map(|i| i as f64).collect(),
    /// ).unwrap();
    ///
    /// let mut tt = TensorTrain::new(vec![t0, t1, t2]).unwrap();
    /// assert_eq!(tt.max_bond_dim(), 4);
    ///
    /// // Truncate bond dimension to at most 2
    /// let opts = TruncateOptions::svd().with_max_bond_dim(2);
    /// tt.truncate(&opts).unwrap();
    /// assert!(tt.max_bond_dim() <= 2);
    /// ```
    pub fn truncate(&mut self, options: &TruncateOptions) -> Result<()> {
        // Validate before the single-site/empty no-op shortcut so that invalid
        // options are rejected with the same typed error on every path.
        validate_svd_truncation_options(options.max_bond_dim(), options.svd_policy())?;

        if self.len() <= 1 {
            return Ok(());
        }

        // Convert TruncateOptions to TruncationOptions
        let mut treetn_options = TruncationOptions::new();
        if let Some(policy) = options.svd_policy() {
            treetn_options = treetn_options.with_svd_policy(policy);
        }
        if let Some(max_bond_dim) = options.max_bond_dim() {
            treetn_options = treetn_options.with_max_bond_dim(max_bond_dim);
        }

        // Truncate towards the last site (rightmost) as the canonical center
        // This matches ITensor convention where truncation sweeps left-to-right
        let center = self.len() - 1;

        self.treetn
            .truncate_mut([center], treetn_options)
            .map_err(|source| {
                TensorTrainError::tree_tn(
                    format!("failed to truncate towards site {center}"),
                    source,
                )
            })?;

        self.canonical_form = Some(CanonicalForm::Unitary);

        Ok(())
    }

    /// Compute the inner product (dot product) of two tensor trains.
    ///
    /// Computes `<self | other>` = sum over all indices of `conj(self) * other`.
    ///
    /// Both tensor trains must have the same site indices (same IDs).
    /// Link indices may differ between the two tensor trains.
    ///
    /// # Errors
    ///
    /// Returns [`TensorTrainError::InvalidStructure`] when the trains have
    /// different lengths, when a site or tensor cannot be resolved, or when the
    /// contraction does not reduce to a scalar; returns
    /// [`TensorTrainError::OperationErrorSource`] when a pairwise contraction
    /// or the final sum fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_itensorlike::TensorTrain;
    /// use tensor4all_core::{DynIndex, IdxTensor, Index, DynId, AnyScalar};
    ///
    /// // Single-site tensor train with values [1.0, 0.0]
    /// let s0 = Index::new_with_size(DynId(0), 2);
    /// let t = IdxTensor::from_dense(
    ///     vec![s0.clone()],
    ///     vec![1.0_f64, 0.0],
    /// ).unwrap();
    ///
    /// let tt = TensorTrain::new(vec![t]).unwrap();
    ///
    /// // <tt | tt> = 1.0^2 + 0.0^2 = 1.0
    /// let result = tt.inner(&tt).unwrap();
    /// assert!((result.real() - 1.0).abs() < 1e-10);
    /// ```
    pub fn inner(&self, other: &Self) -> Result<AnyScalar> {
        if self.len() != other.len() {
            return Err(TensorTrainError::InvalidStructure {
                message: format!(
                    "Tensor trains must have the same length for inner product: {} vs {}",
                    self.len(),
                    other.len()
                ),
            });
        }

        if self.is_empty() {
            return Ok(AnyScalar::new_real(1.0));
        }

        // Sequential bra-ket contraction along the chain: O(N·D²·d).
        // TreeTN::inner() uses contract_naive which is O(d^N) and OOMs for large N.
        let profile_enabled = tensortrain_inner_profile_enabled();
        let mut profile = TensorTrainInnerProfile::default();
        let other_sim =
            profile_tt_inner_section(profile_enabled, &mut profile.sim_internal_inds, || {
                other.treetn.sim_internal_inds()
            });

        let node_idx = |ttn: &TreeTN<IdxTensor, usize>, site: usize| {
            ttn.node_index(&site)
                .ok_or_else(|| TensorTrainError::InvalidStructure {
                    message: format!("missing node for site {site}"),
                })
        };

        // Start with leftmost tensors - contract over site indices only
        let mut env = {
            let a0 = profile_tt_inner_section(profile_enabled, &mut profile.node_lookup, || {
                self.tensor(0)
            })?;
            let b0_node =
                profile_tt_inner_section(profile_enabled, &mut profile.node_lookup, || {
                    node_idx(&other_sim, 0)
                })?;
            let b0 =
                profile_tt_inner_section(profile_enabled, &mut profile.right_tensor_clone, || {
                    Ok::<IdxTensor, TensorTrainError>(
                        other_sim
                            .tensor(b0_node)
                            .ok_or_else(|| TensorTrainError::InvalidStructure {
                                message: "missing tensor for site 0 in simulated right operand"
                                    .to_string(),
                            })?
                            .clone(),
                    )
                })?;
            profile_tt_inner_section(profile_enabled, &mut profile.contract, || {
                contract_pair_with_operand_options(
                    a0,
                    &b0,
                    PairwiseContractionOptions::new().with_lhs_conj(true),
                )
                .map_err(|err| {
                    TensorTrainError::operation_source(
                        "failed to contract leftmost tensors",
                        anyhow::Error::new(err),
                    )
                })
            })?
        };

        // Sweep through remaining sites
        for i in 1..self.len() {
            let ai = profile_tt_inner_section(profile_enabled, &mut profile.node_lookup, || {
                self.tensor(i)
            })?;
            let bi_node =
                profile_tt_inner_section(profile_enabled, &mut profile.node_lookup, || {
                    node_idx(&other_sim, i)
                })?;
            let bi = profile_tt_inner_section(profile_enabled, &mut profile.node_lookup, || {
                other_sim
                    .tensor(bi_node)
                    .ok_or_else(|| TensorTrainError::InvalidStructure {
                        message: format!("missing tensor for site {i} in simulated right operand"),
                    })
            })?;

            // Contract: env * conj(A_i) (over self's link index)
            env = profile_tt_inner_section(profile_enabled, &mut profile.contract, || {
                contract_pair_with_operand_options(
                    &env,
                    ai,
                    PairwiseContractionOptions::new().with_rhs_conj(true),
                )
                .map_err(|err| {
                    TensorTrainError::operation_source(
                        format!("failed to contract environment with site {i}"),
                        anyhow::Error::new(err),
                    )
                })
            })?;
            // Contract: result * B_i (over other's link index and site indices)
            env = profile_tt_inner_section(profile_enabled, &mut profile.contract, || {
                contract_pair(&env, bi).map_err(|err| {
                    TensorTrainError::operation_source(
                        format!("failed to contract right operand at site {i}"),
                        anyhow::Error::new(err),
                    )
                })
            })?;
        }

        // Result should be a scalar (0-dimensional tensor)
        let dims =
            profile_tt_inner_section(profile_enabled, &mut profile.final_dims, || env.dims());
        let total_size = if dims.is_empty() {
            1
        } else {
            dims.iter().try_fold(1usize, |acc, &dim| {
                acc.checked_mul(dim)
                    .ok_or_else(|| TensorTrainError::InvalidStructure {
                        message: format!(
                            "inner-product scalar shape overflows usize: dims={dims:?}"
                        ),
                    })
            })?
        };
        if total_size != 1 {
            return Err(TensorTrainError::InvalidStructure {
                message: format!(
                    "inner product did not contract to a scalar: got dims {:?}",
                    dims
                ),
            });
        }
        let result = profile_tt_inner_section(profile_enabled, &mut profile.sum, || {
            env.sum().map_err(|err| {
                TensorTrainError::operation_source(
                    "failed to sum scalar inner-product tensor",
                    anyhow::Error::new(err),
                )
            })
        });
        if profile_enabled {
            print_tt_inner_profile(&profile, self.len());
        }
        result
    }

    /// Compute the squared norm of the tensor train.
    ///
    /// Returns `<self | self>` = ||self||^2.
    ///
    /// # Errors
    /// Returns a [`TensorTrainError`] when storage or contraction diagnostics
    /// prevent evaluating the norm.
    ///
    /// # Examples
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_itensorlike::TensorTrain;
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let tensor = IdxTensor::from_dense(vec![site], vec![3.0_f64, 4.0])?;
    /// let tt = TensorTrain::new(vec![tensor])?;
    /// assert!((tt.norm_squared()? - 25.0).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Note
    /// For linear tensor trains with one site index per site, this uses a
    /// specialized chain contraction instead of the generic inner-product path.
    /// Due to numerical errors, the final scalar can be very slightly negative,
    /// so the returned value is clamped to be non-negative.
    pub fn norm_squared(&self) -> Result<f64> {
        match self.norm_squared_fast_path()? {
            Some(value) if value.is_nan() => Err(TensorTrainError::IdxTensor {
                source: IdxTensorError::NaNInput {
                    operation: "norm_squared",
                },
            }),
            Some(value) => Ok(value),
            None => self.inner(self).and_then(|value| {
                let value = value.real();
                if value.is_nan() {
                    Err(TensorTrainError::IdxTensor {
                        source: IdxTensorError::NaNInput {
                            operation: "norm_squared",
                        },
                    })
                } else {
                    Ok(value.max(0.0))
                }
            }),
        }
    }

    /// Compute the norm of the tensor train.
    ///
    /// Returns ||self|| = sqrt(<self | self>). Each site tensor is first
    /// rescaled by an exact power of two near its largest entry, and the
    /// exponents are reapplied to the norm rather than to its square. A finite
    /// norm is therefore preserved even when [`Self::norm_squared`] would
    /// underflow or overflow `f64`. Within the ordinary range the result equals
    /// `self.norm_squared()?.sqrt()`.
    ///
    /// # Errors
    /// Returns a [`TensorTrainError`] when storage or contraction diagnostics
    /// prevent evaluating the norm.
    ///
    /// # Examples
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_itensorlike::TensorTrain;
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let tensor = IdxTensor::from_dense(vec![site], vec![3.0_f64, 4.0])?;
    /// let tt = TensorTrain::new(vec![tensor])?;
    /// assert!((tt.norm()? - 5.0).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    pub fn norm(&self) -> Result<f64> {
        if self.is_empty() {
            return Ok(self.norm_squared()?.sqrt());
        }
        let mut scaled = self.clone();
        let mut exponent = 0_i64;
        for site in 0..self.len() {
            let tensor = self.tensor(site)?;
            let maxabs = tensor.maxabs()?;
            if maxabs == 0.0 {
                return Ok(0.0);
            }
            if !maxabs.is_finite() {
                return Ok(self.norm_squared()?.sqrt());
            }
            // Two half steps keep each factor representable, including for
            // subnormal f64 entries and for f32 storage.
            let site_exponent = maxabs.log2().floor() as i32;
            let half = site_exponent / 2;
            let rescaled = tensor
                .scale(AnyScalar::new_real(2.0_f64.powi(-half)))?
                .scale(AnyScalar::new_real(2.0_f64.powi(half - site_exponent)))?;
            scaled.set_tensor(site, rescaled)?;
            exponent += i64::from(site_exponent);
        }
        let squared = scaled.norm_squared()?;
        let norm = if squared == 0.0 || squared.is_infinite() {
            // The rescaled chain can still leave f64 range through its own
            // structure; the center of a unitary canonical form carries the norm.
            scaled.orthogonalize(0)?;
            scaled.tensor(0)?.norm()?
        } else {
            squared.sqrt()
        };
        Ok(scale_f64_pow2(norm, exponent))
    }

    fn norm_squared_fast_path(&self) -> Result<Option<f64>> {
        if self.is_empty() {
            return Ok(Some(1.0));
        }
        if !self.has_simple_linear_links()? {
            return Ok(None);
        }
        if self
            .site_indices()
            .iter()
            .any(|site_indices| site_indices.len() != 1)
        {
            return Ok(None);
        }

        if let Some(sites) = Self::pack_normalized_sites::<f64>(self)? {
            return Ok(Some(self.norm_squared_from_packed_sites(sites)?));
        }
        if let Some(sites) = Self::pack_normalized_sites::<Complex64>(self)? {
            return Ok(Some(self.norm_squared_from_packed_sites(sites)?));
        }

        Ok(None)
    }

    fn pack_normalized_sites<T: TensorElement>(
        tt: &Self,
    ) -> Result<Option<Vec<PackedSiteTensor<T>>>> {
        let mut sites = Vec::with_capacity(tt.len());

        for site in 0..tt.len() {
            let tensor = tt.tensor(site)?;
            let left_dim = if site == 0 {
                1
            } else {
                match tt.linkind(site - 1) {
                    Some(link) => link.size(),
                    None => return Ok(None),
                }
            };
            let right_dim = if site + 1 == tt.len() {
                1
            } else {
                match tt.linkind(site) {
                    Some(link) => link.size(),
                    None => return Ok(None),
                }
            };
            let Some(total_size) = tensor
                .dims()
                .iter()
                .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
            else {
                return Ok(None);
            };
            let boundary_size = match left_dim.checked_mul(right_dim) {
                Some(size) => size,
                None => return Ok(None),
            };
            if boundary_size == 0 || !total_size.is_multiple_of(boundary_size) {
                return Ok(None);
            }

            let dtype_matches = if TypeId::of::<T>() == TypeId::of::<f64>() {
                tensor.is_f64()
            } else if TypeId::of::<T>() == TypeId::of::<Complex64>() {
                tensor.is_c64()
            } else {
                false
            };
            if !dtype_matches {
                return Ok(None);
            }

            let current = tensor.indices().to_vec();
            let left = if site > 0 { tt.linkind(site - 1) } else { None };
            let right = if site + 1 < tt.len() {
                tt.linkind(site)
            } else {
                None
            };

            let mut desired = Vec::with_capacity(current.len());
            if let Some(ref left_link) = left {
                desired.push(left_link.clone());
            }
            desired.extend(
                current
                    .iter()
                    .filter(|idx| Some(*idx) != left.as_ref() && Some(*idx) != right.as_ref())
                    .cloned(),
            );
            if let Some(ref right_link) = right {
                desired.push(right_link.clone());
            }

            // The fast-path precondition guarantees at most one link per
            // boundary.  Permute only this site when its stored order is not
            // already [left, physical..., right], avoiding a whole-train clone.
            let data = if desired == current {
                tensor.to_vec::<T>().map_err(TensorTrainError::from)?
            } else {
                tensor
                    .permuteinds(&desired)
                    .map_err(TensorTrainError::from)?
                    .to_vec::<T>()
                    .map_err(TensorTrainError::from)?
            };

            sites.push(PackedSiteTensor {
                left_dim,
                physical_dim: total_size / boundary_size,
                right_dim,
                data,
            });
        }

        Ok(Some(sites))
    }

    /// Host reference for the packed-site norm, used only by differential tests
    /// of the backend kernel. Its nested loops stay out of every library path.
    #[cfg(test)]
    fn norm_squared_from_packed_sites_oracle<T: NormAccumScalar>(
        sites: &[PackedSiteTensor<T>],
    ) -> Result<f64> {
        if sites.is_empty() {
            return Ok(0.0);
        }

        let first = &sites[0];
        let mut current = vec![T::zero(); Self::checked_norm_square(first.right_dim)?];

        for physical in 0..first.physical_dim {
            for right in 0..first.right_dim {
                let value = first.get(0, physical, right);
                for right_conj in 0..first.right_dim {
                    let idx = right * first.right_dim + right_conj;
                    current[idx] = current[idx] + value * first.get(0, physical, right_conj).conj();
                }
            }
        }

        for site in &sites[1..] {
            let mut next = vec![T::zero(); Self::checked_norm_square(site.right_dim)?];

            for left in 0..site.left_dim {
                for left_conj in 0..site.left_dim {
                    let env = current[left * site.left_dim + left_conj];
                    for physical in 0..site.physical_dim {
                        for right in 0..site.right_dim {
                            let value = site.get(left, physical, right);
                            for right_conj in 0..site.right_dim {
                                let idx = right * site.right_dim + right_conj;
                                next[idx] = next[idx]
                                    + env
                                        * value
                                        * site.get(left_conj, physical, right_conj).conj();
                            }
                        }
                    }
                }
            }

            current = next;
        }

        Ok(current[0].into_nonnegative_real())
    }

    /// Packed-site norm on the backend einsum kernel.
    ///
    /// The kernel runs on the CPU engine of the execution context that owns this
    /// chain's site tensors, so a chain built in a caller's context keeps that
    /// context's engine and thread policy and needs no process-global route. A
    /// chain with no CPU-owned eager value (host-only sites) takes the implicit
    /// route: the process-global context with `tensor4all-core/global-defaults`,
    /// and a typed `ExecutionContextEntryError::NoContext` refusal without it
    /// (#1403). The kernel is the same on both routes; there is no host fallback.
    ///
    /// The owner is the first site whose value a CPU context owns; a chain mixes
    /// contexts only if its caller built it that way. A caller that holds the
    /// owning context's session on this thread gets that context's typed
    /// re-entry refusal, as it already did from the packing step, which reads
    /// every site on its owning engine.
    fn norm_squared_from_packed_sites<T>(&self, sites: Vec<PackedSiteTensor<T>>) -> Result<f64>
    where
        T: NormAccumScalar + tensor4all_tensorbackend::TensorElement,
    {
        for site in 0..self.len() {
            let outcome = self.tensor(site)?.with_owning_cpu_engine(|engine| {
                Self::norm_squared_from_packed_sites_on(
                    &mut tensor4all_tensorbackend::explicit::Session::new(engine),
                    &sites,
                )
            })?;
            if let Some(result) = outcome {
                return result;
            }
        }

        let context = tensor4all_core::legacy::default_cpu_execution_context()
            .map_err(IdxTensorError::from)?;
        context
            .with_concrete_session(|session| {
                Self::norm_squared_from_packed_sites_on(session, &sites)
            })
            .map_err(IdxTensorError::from)?
    }

    /// The packed-site norm kernel on one explicit session's engine.
    fn norm_squared_from_packed_sites_on<T>(
        session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
        sites: &[PackedSiteTensor<T>],
    ) -> Result<f64>
    where
        T: NormAccumScalar + tensor4all_tensorbackend::TensorElement,
    {
        if sites.is_empty() {
            return Ok(0.0);
        }

        let mut current = tensor4all_tensorbackend::dense_native_tensor_from_col_major_owned(
            vec![T::one()],
            &[1, 1],
        )
        .map_err(|error| {
            TensorTrainError::operation_source("failed to initialize the norm environment", error)
        })?;

        for site in sites {
            let expected_shape = [site.left_dim, site.left_dim];
            if current.shape() != expected_shape {
                return Err(TensorTrainError::InvalidStructure {
                    message: format!(
                        "norm environment shape {:?} does not match site left shape {:?}",
                        current.shape(),
                        expected_shape
                    ),
                });
            }

            let site_shape = [site.left_dim, site.physical_dim, site.right_dim];
            let site_tensor = tensor4all_tensorbackend::dense_native_tensor_from_col_major(
                &site.data,
                &site_shape,
            )
            .map_err(|error| {
                TensorTrainError::operation_source(
                    "failed to build a packed norm site tensor",
                    error,
                )
            })?;

            // Real f64 data is already self-conjugate; avoid duplicating it.
            // Complex64 needs an explicit conjugate because the backend einsum
            // API does not attach conjugation semantics to an operand label.
            let conjugated_site = if TypeId::of::<T>() == TypeId::of::<f64>() {
                None
            } else {
                Some(session.conj(&site_tensor).map_err(|error| {
                    TensorTrainError::operation_source(
                        "failed to conjugate a packed norm site tensor",
                        anyhow::Error::new(error),
                    )
                })?)
            };
            let conjugated_site = conjugated_site.as_ref().unwrap_or(&site_tensor);

            // current[a,b] * A[b,p,r] -> mid[a,p,r]
            let middle = session
                .einsum(
                    &[&current, &site_tensor],
                    &[&[0, 1], &[1, 2, 3]],
                    &[0, 2, 3],
                )
                .map_err(|error| {
                    TensorTrainError::operation_source(
                        "failed to contract the norm environment with a site",
                        anyhow::Error::new(error),
                    )
                })?;

            // conj(A[a,p,s]) * mid[a,p,r] -> next[s,r]
            current = session
                .einsum(
                    &[conjugated_site, &middle],
                    &[&[0, 1, 2], &[0, 1, 3]],
                    &[2, 3],
                )
                .map_err(|error| {
                    TensorTrainError::operation_source(
                        "failed to close the norm environment at a site",
                        anyhow::Error::new(error),
                    )
                })?;
        }

        if current.shape() != [1, 1] {
            return Err(TensorTrainError::InvalidStructure {
                message: format!(
                    "norm contraction did not close to a scalar environment: got shape {:?}",
                    current.shape()
                ),
            });
        }

        let mut values =
            tensor4all_tensorbackend::native_tensor_primal_to_dense_col_major::<T>(&current)
                .map_err(|error| {
                    TensorTrainError::operation_source(
                        "failed to read the contracted norm environment",
                        anyhow::Error::new(error),
                    )
                })?;
        let value = values
            .pop()
            .ok_or_else(|| TensorTrainError::InvalidStructure {
                message: "contracted norm environment has no scalar value".to_string(),
            })?;
        if !values.is_empty() {
            return Err(TensorTrainError::InvalidStructure {
                message: "contracted norm environment has multiple scalar values".to_string(),
            });
        }
        Ok(value.into_nonnegative_real())
    }

    #[cfg(test)]
    fn checked_norm_square(dim: usize) -> Result<usize> {
        if dim == 0 {
            return Err(TensorTrainError::InvalidStructure {
                message: "norm environment cannot have a zero dimension".to_string(),
            });
        }
        dim.checked_mul(dim)
            .ok_or_else(|| TensorTrainError::InvalidStructure {
                message: format!("norm environment shape ({dim}, {dim}) overflows usize"),
            })
    }

    /// Convert the tensor train to a single dense tensor.
    ///
    /// This contracts all tensors in the train along their link indices,
    /// producing a single tensor with only site indices.
    ///
    /// # Warning
    /// This operation can be very expensive for large tensor trains,
    /// as the result size grows exponentially with the number of sites.
    ///
    /// # Returns
    /// A single tensor containing all site indices, or an error if the
    /// tensor train is empty.
    ///
    /// # Errors
    ///
    /// Returns [`TensorTrainError::InvalidStructure`] when the train is empty,
    /// and [`TensorTrainError::TreeTn`] when contracting the tensors fails.
    ///
    /// # Example
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_itensorlike::TensorTrain;
    ///
    /// # fn main() -> anyhow::Result<()> {
    /// let s0 = DynIndex::new_dyn(2);
    /// let link = DynIndex::new_dyn(1);
    /// let s1 = DynIndex::new_dyn(2);
    /// let t0 = IdxTensor::from_dense(vec![s0.clone(), link.clone()], vec![1.0, 2.0])?;
    /// let t1 = IdxTensor::from_dense(vec![link.clone(), s1.clone()], vec![3.0, 4.0])?;
    ///
    /// let tt = TensorTrain::new(vec![t0, t1])?;
    /// let dense = tt.to_dense()?;
    ///
    /// assert_eq!(dense.dims(), vec![2, 2]);
    /// assert_eq!(dense.to_vec::<f64>()?, vec![3.0, 6.0, 4.0, 8.0]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn to_dense(&self) -> Result<IdxTensor> {
        if self.is_empty() {
            return Err(TensorTrainError::InvalidStructure {
                message: "Cannot convert empty tensor train to dense".to_string(),
            });
        }

        self.treetn.contract_to_tensor().map_err(|source| {
            TensorTrainError::tree_tn(
                "failed to contract the tensor train to a dense tensor",
                source,
            )
        })
    }

    /// Compute an explicit dense maximum absolute value.
    ///
    /// This method first materializes the full tensor train with
    /// [`Self::to_dense`], then computes the dense tensor's L-infinity norm.
    /// Use it only for small reference/debug checks. Long tensor-train
    /// comparisons should use scalable residual norms such as
    /// `tt1.axpby(1, tt2, -1)?.norm() / tt2.norm()`.
    ///
    /// # Returns
    /// The maximum absolute element in the dense tensor represented by this
    /// tensor train.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`TensorTrain::to_dense`], plus
    /// [`TensorTrainError::IdxTensor`] when the dense tensor's `maxabs` fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_itensorlike::TensorTrain;
    ///
    /// # fn main() -> anyhow::Result<()> {
    /// let site = DynIndex::new_dyn(2);
    /// let tensor = IdxTensor::from_dense(vec![site], vec![-2.0, 3.0])?;
    /// let tt = TensorTrain::new(vec![tensor])?;
    /// assert_eq!(tt.dense_maxabs()?, 3.0);
    /// # Ok(())
    /// # }
    /// ```
    pub fn dense_maxabs(&self) -> Result<f64> {
        self.to_dense()?
            .maxabs()
            .map_err(|source| TensorTrainError::IdxTensor { source })
    }

    /// Add two tensor trains using direct-sum construction.
    ///
    /// This creates a new tensor train where each tensor is the direct sum of the
    /// corresponding tensors from self and other, with bond dimensions merged.
    /// The result has bond dimensions equal to the sum of the input bond dimensions.
    ///
    /// # Arguments
    /// * `other` - The other tensor train to add
    ///
    /// # Returns
    /// A new tensor train representing the sum.
    ///
    /// # Errors
    ///
    /// Returns [`TensorTrainError::InvalidStructure`] when the trains have
    /// different lengths or when parallel links cannot be fused into a single
    /// unit link; returns [`TensorTrainError::TreeTn`] when the direct-sum
    /// construction fails, and [`TensorTrainError::OperationErrorSource`] when
    /// fusing or attaching a unit link fails.
    ///
    pub fn add(&self, other: &Self) -> Result<Self> {
        if self.is_empty() && other.is_empty() {
            return Ok(Self::default());
        }

        if self.is_empty() {
            return Ok(other.clone());
        }

        if other.is_empty() {
            return Ok(self.clone());
        }

        if self.len() != other.len() {
            return Err(TensorTrainError::InvalidStructure {
                message: format!(
                    "Tensor trains must have the same length for addition: {} vs {}",
                    self.len(),
                    other.len()
                ),
            });
        }

        let result_inner = self.treetn.add(&other.treetn).map_err(|source| {
            TensorTrainError::tree_tn("failed to add the two tensor trains", source)
        })?;

        Self::from_inner(result_inner, None)?.with_explicit_unit_links()
    }

    /// Add two tensor trains after reindexing `other` to this tensor train's site space.
    ///
    /// This method is useful when two tensor trains represent the same logical
    /// vector space but carry distinct site-index IDs, for example after
    /// independent contractions. It pairs site indices site-by-site by
    /// dimension, rewrites `other` to use `self`'s site-index IDs, then performs
    /// strict tensor-train addition.
    ///
    /// # Arguments
    ///
    /// * `other` - The tensor train to reindex and add. It must have the same
    ///
    ///   chain length and compatible site dimensions as `self`.
    ///
    /// # Returns
    ///
    /// A tensor train representing `self + other`, with site indices matching
    /// `self`.
    ///
    /// # Errors
    ///
    /// Returns [`TensorTrainError::InvalidStructure`] when the trains have
    /// different lengths, [`TensorTrainError::TreeTn`] when their site spaces
    /// cannot be aligned or the underlying reindexed addition fails, and
    /// [`TensorTrainError::OperationErrorSource`] from explicit-unit-link
    /// repair.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynId, Index, IdxTensor};
    /// use tensor4all_itensorlike::TensorTrain;
    ///
    /// fn one_site(id: u64, values: Vec<f64>) -> TensorTrain {
    ///     let site = Index::new_with_size(DynId(id), 2);
    ///     let tensor = IdxTensor::from_dense(vec![site], values).unwrap();
    ///     TensorTrain::new(vec![tensor]).unwrap()
    /// }
    ///
    /// let lhs = one_site(0, vec![1.0, 2.0]);
    /// let rhs = one_site(1, vec![3.0, 4.0]);
    /// let sum = lhs.add_reindexed_like_self(&rhs).unwrap();
    ///
    /// let dense = sum.to_dense().unwrap();
    /// assert_eq!(dense.to_vec::<f64>().unwrap(), vec![4.0, 6.0]);
    /// assert_eq!(dense.indices()[0], lhs.site_indices()[0][0]);
    /// ```
    pub fn add_reindexed_like_self(&self, other: &Self) -> Result<Self> {
        if self.is_empty() && other.is_empty() {
            return Ok(Self::default());
        }

        if self.is_empty() {
            return Ok(other.clone());
        }

        if other.is_empty() {
            return Ok(self.clone());
        }

        if self.len() != other.len() {
            return Err(TensorTrainError::InvalidStructure {
                message: format!(
                    "Tensor trains must have the same length for reindexed addition: {} vs {}",
                    self.len(),
                    other.len()
                ),
            });
        }

        let lhs = self.with_explicit_unit_links()?;
        let rhs = other.with_explicit_unit_links()?;

        let result_inner = lhs
            .treetn
            .add_reindexed_like_self(&rhs.treetn)
            .map_err(|source| {
                TensorTrainError::tree_tn(
                    "failed to add the two tensor trains after reindexing site spaces",
                    source,
                )
            })?;

        Self::from_inner(result_inner, None)
    }

    /// Scale the tensor train by a scalar.
    ///
    /// Only one tensor (the first non-empty site) is scaled to avoid scalar^n scaling.
    /// This is correct because the tensor train represents a product of tensors,
    /// so scaling one factor scales the entire product.
    ///
    /// # Arguments
    /// * `scalar` - The scalar to multiply by
    ///
    /// # Returns
    /// A new tensor train scaled by the given scalar.
    ///
    /// # Errors
    ///
    /// Returns [`TensorTrainError::OperationErrorSource`] when scaling the
    /// first tensor fails, and [`TensorTrainError::TreeTn`] when the rebuilt
    /// chain's TreeTN construction fails.
    ///
    /// # Example
    /// ```
    /// use tensor4all_core::{AnyScalar, DynIndex, IdxTensor};
    /// use tensor4all_itensorlike::TensorTrain;
    ///
    /// # fn main() -> anyhow::Result<()> {
    /// let s0 = DynIndex::new_dyn(2);
    /// let tt = TensorTrain::new(vec![IdxTensor::from_dense(
    ///     vec![s0.clone()],
    ///     vec![1.0, 2.0],
    /// )?])?;
    ///
    /// let scaled = tt.scale(AnyScalar::new_real(2.0))?;
    /// assert_eq!(scaled.to_dense()?.to_vec::<f64>()?, vec![2.0, 4.0]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn scale(&self, scalar: AnyScalar) -> Result<Self> {
        if self.is_empty() {
            return Ok(self.clone());
        }

        let mut tensors = Vec::with_capacity(self.len());
        for site in 0..self.len() {
            let tensor = self.tensor(site)?;
            if site == 0 {
                // Scale only the first tensor
                let scaled = tensor.scale(scalar.clone()).map_err(|e| {
                    TensorTrainError::operation_source(
                        "failed to scale tensor at site 0",
                        anyhow::Error::new(e),
                    )
                })?;
                tensors.push(scaled);
            } else {
                tensors.push(tensor.clone());
            }
        }

        Self::new(tensors)
    }

    /// Compute a linear combination: `a * self + b * other`.
    ///
    /// This is equivalent to `self.scale(a)?.add(&other.scale(b)?)`.
    ///
    /// # Arguments
    /// * `a` - Scalar coefficient for self
    /// * `other` - The other tensor train
    /// * `b` - Scalar coefficient for other
    ///
    /// # Returns
    /// A new tensor train representing `a * self + b * other`.
    ///
    /// # Note
    /// The bond dimension of the result is the sum of the bond dimensions
    /// of the two input tensor trains (before any truncation).
    /// # Errors
    ///
    /// Returns [`TensorTrainError::InvalidStructure`] when the two trains have
    /// incompatible lengths, [`TensorTrainError::TreeTn`] when their site
    /// spaces cannot be aligned or when scaling or rebuilding a chain fails,
    /// and [`TensorTrainError::OperationErrorSource`] when scaling a tensor
    /// fails.
    ///
    pub fn axpby(&self, a: AnyScalar, other: &Self, b: AnyScalar) -> Result<Self> {
        let scaled_self = self.scale(a)?;
        let scaled_other = other.scale(b)?;
        scaled_self.add(&scaled_other)
    }
}

// Implement Default for TensorTrain to allow std::mem::take
impl Default for TensorTrain {
    fn default() -> Self {
        Self {
            treetn: TreeTN::new(),
            canonical_form: None,
        }
    }
}

// ============================================================================
// TensorIndex implementation for TensorTrain
// ============================================================================

impl TensorErrorType for TensorTrain {
    type Error = TensorTrainError;
}

impl TensorIndex for TensorTrain {
    type Index = DynIndex;

    fn external_indices(&self) -> Vec<Self::Index> {
        // Delegate to the internal TreeTN's TensorIndex implementation
        self.treetn.external_indices()
    }

    fn num_external_indices(&self) -> usize {
        self.treetn.num_external_indices()
    }

    fn replaceind(
        &self,
        old: &Self::Index,
        new: &Self::Index,
    ) -> std::result::Result<Self, Self::Error> {
        // Delegate to the internal TreeTN's replaceind
        // After replacement, canonical form may be invalid, so set to None
        let treetn = self
            .treetn
            .replaceind(old, new)
            .map_err(anyhow::Error::new)?;
        Self::from_inner(treetn, None)
    }

    fn replace_indices(
        &self,
        old: &[Self::Index],
        new: &[Self::Index],
    ) -> std::result::Result<Self, Self::Error> {
        let treetn = self
            .treetn
            .replace_indices(old, new)
            .map_err(anyhow::Error::new)?;
        Self::from_inner(treetn, None)
    }
}

// ============================================================================
// TensorLike implementation for TensorTrain
// ============================================================================

/// Multiply by `2^exponent` in steps whose factors are finite `f64` values.
fn scale_f64_pow2(mut value: f64, mut exponent: i64) -> f64 {
    while exponent != 0 && value != 0.0 && value.is_finite() {
        let chunk = exponent.clamp(-1000, 1000);
        value *= 2.0_f64.powi(chunk as i32);
        exponent -= chunk;
    }
    value
}

impl TensorVectorSpace for TensorTrain {
    // ========================================================================
    // GMRES-required methods (fully supported)
    // ========================================================================

    fn is_single_precision(&self) -> bool {
        self.tensors()
            .into_iter()
            .any(TensorVectorSpace::is_single_precision)
    }

    fn is_complex(&self) -> bool {
        self.tensors()
            .into_iter()
            .any(TensorVectorSpace::is_complex)
    }

    fn axpby(
        &self,
        a: AnyScalar,
        other: &Self,
        b: AnyScalar,
    ) -> std::result::Result<Self, Self::Error> {
        TensorTrain::axpby(self, a, other, b)
    }

    fn scale(&self, scalar: AnyScalar) -> std::result::Result<Self, Self::Error> {
        TensorTrain::scale(self, scalar)
    }

    fn inner_product(&self, other: &Self) -> std::result::Result<AnyScalar, Self::Error> {
        self.inner(other)
    }

    fn norm_squared(&self) -> std::result::Result<f64, Self::Error> {
        TensorTrain::norm_squared(self)
    }

    fn norm(&self) -> std::result::Result<f64, Self::Error> {
        TensorTrain::norm(self)
    }

    fn maxabs(&self) -> std::result::Result<f64, Self::Error> {
        Err(TensorTrainError::OperationError {
            message: "TensorTrain does not support TensorVectorSpace::maxabs without explicit dense materialization; use TensorTrain::dense_maxabs() for small reference checks or norm-based residuals for long tensor trains".to_string(),
        })
    }
}

impl TensorContractionLike for TensorTrain {
    // ========================================================================
    // Tensor network operations
    // ========================================================================

    fn conj(&self) -> Self {
        let mut result = self.clone();
        if let Ok(tensors) = result.tensors_mut() {
            for tensor in tensors {
                let conjugated = tensor.conj();
                *tensor = conjugated;
            }
        }
        result
    }

    fn contract(_tensors: &[&Self]) -> std::result::Result<Self, Self::Error> {
        Err(TensorTrainError::OperationError {
            message: "TensorTrain does not support TensorContractionLike::contract; use TensorTrain::contract() method instead".to_string(),
        })
    }

    fn direct_sum(
        &self,
        _other: &Self,
        _pairs: &[(Self::Index, Self::Index)],
    ) -> std::result::Result<DirectSumResult<Self>, Self::Error> {
        Err(TensorTrainError::OperationError {
            message: "TensorTrain does not support direct_sum; use add() instead".to_string(),
        })
    }

    fn outer_product(&self, _other: &Self) -> std::result::Result<Self, Self::Error> {
        Err(TensorTrainError::OperationError {
            message: "TensorTrain does not support outer_product".to_string(),
        })
    }

    fn permuteinds(&self, _new_order: &[Self::Index]) -> std::result::Result<Self, Self::Error> {
        Err(TensorTrainError::OperationError {
            message: "TensorTrain does not support permuteinds".to_string(),
        })
    }

    fn fuse_indices(
        &self,
        _old_indices: &[Self::Index],
        _new_index: Self::Index,
        _order: LinearizationOrder,
    ) -> std::result::Result<Self, Self::Error> {
        Err(TensorTrainError::OperationError {
            message: "TensorTrain does not support TensorContractionLike::fuse_indices".to_string(),
        })
    }
}

impl TensorFactorizationLike for TensorTrain {
    fn factorize(
        &self,
        _left_inds: &[Self::Index],
        _options: &FactorizeOptions,
    ) -> std::result::Result<FactorizeResult<Self>, FactorizeError> {
        Err(FactorizeError::UnsupportedStorage(
            "TensorTrain does not support factorize; use orthogonalize() instead",
        ))
    }

    fn factorize_full_rank(
        &self,
        _left_inds: &[Self::Index],
        _alg: FactorizeAlg,
        _canonical: Canonical,
    ) -> std::result::Result<FactorizeResult<Self>, FactorizeError> {
        Err(FactorizeError::UnsupportedStorage(
            "TensorTrain does not support factorize_full_rank; use orthogonalize() instead",
        ))
    }
}

impl TensorConstructionLike for TensorTrain {
    fn diagonal(
        input: &Self::Index,
        output: &Self::Index,
    ) -> std::result::Result<Self, Self::Error> {
        // Create a single-site TensorTrain with an identity tensor
        let delta = IdxTensor::diagonal(input, output)?;
        Self::new(vec![delta])
    }

    fn scalar_one() -> std::result::Result<Self, Self::Error> {
        // Empty tensor train represents scalar 1
        Self::new(vec![])
    }

    fn ones(indices: &[Self::Index]) -> std::result::Result<Self, Self::Error> {
        let t = IdxTensor::ones(indices)?;
        Self::new(vec![t])
    }

    fn onehot(index_vals: &[(Self::Index, usize)]) -> std::result::Result<Self, Self::Error> {
        let t = IdxTensor::onehot(index_vals)?;
        Self::new(vec![t])
    }
}

#[cfg(test)]
mod tests;
