//! Canonicalization methods for TreeTN.
//!
//! This module provides methods for canonicalizing tree tensor networks.

use crate::error::TreeTNOperationError;
use rustc_hash::FxHashSet;
use std::collections::HashSet;
use std::hash::Hash;

use anyhow::{Context as _, Result};
use petgraph::stable_graph::NodeIndex;
use tensor4all_tensorbackend::explicit::Session;

use crate::algorithm::CanonicalForm;
use tensor4all_core::{
    Canonical, DynIndex, FactorizeAlg, FactorizeResult, IdxTensor, IndexLike, TensorIndex,
    TensorLike,
};

use super::TreeTN;
use crate::options::CanonicalizationOptions;

/// Which edges a canonicalization sweep factorizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SweepScope {
    /// Every edge, leaves towards the center.
    Full,
    /// Only the edges not already oriented towards the new region; requires a
    /// network that is canonical in the requested (unitary) form.
    FromCurrent,
}

impl<T, V> TreeTN<T, V>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    /// Canonicalize the network towards the specified center using options.
    ///
    /// This is the recommended unified API for canonicalization. It accepts:
    /// - Center nodes specified by their node names (V)
    /// - [`CanonicalizationOptions`] to control the form and force behavior
    ///
    /// # Behavior
    /// - If `options.force` is false (default):
    ///
    ///   - Already at target with same form: returns unchanged (no-op)
    ///   - Different form: returns an error (use `options.force()` to override)
    ///   - Already canonical in [`CanonicalForm::Unitary`] at another region:
    ///     only the edges that are not already oriented towards the new region
    ///     are factorized. An edge `(src, dst)` is swept when `src` is in the
    ///     old region, when its recorded orthogonality direction does not name
    ///     `dst`, or when an earlier swept edge absorbed a factor into `src`
    ///     (that last rule carries a multi-edge path forward: every path edge
    ///     after the first one already points at its parent). For a single-node
    ///     move that is exactly the path from the old center to the new one,
    ///     plus the internal edges of a multi-node old region. Every other
    ///     tensor and bond index is left untouched.
    ///   - Not canonical, or canonical in the LU/CI form: every edge is swept.
    /// - If `options.force` is true:
    ///
    ///   - Always performs full canonicalization (every edge is
    ///     re-factorized), and the form may change
    ///
    /// # Site-free nodes
    ///
    /// A node without site indices that is swept towards the center (for
    /// example a site-free leaf) is absorbed exactly into its neighbor: it
    /// keeps a unit-modulus scalar, and the bond to that neighbor is replaced
    /// by a fresh dimension-one link, whatever its original dimension. The
    /// represented tensor is unchanged, but the old bond index is gone from
    /// the network.
    ///
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError`] when `options` is not forced and the
    /// network is already canonical in a different form, when a swept tensor has
    /// a shape or index mismatch, or when a factorization fails. The network is
    /// left unchanged when an error is returned.
    ///
    /// Under [`CanonicalForm::LU`] and [`CanonicalForm::CI`], canonicalization
    /// fails when a tensor that has to be factorized is zero, because a
    /// rank-zero split has no valid bond. This applies to every node swept
    /// towards the center, site-free leaves included. The message names the
    /// underlying factorization cause, and the full chain stays available as
    /// the error source. [`CanonicalForm::Unitary`] handles zero tensors.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_treetn::{CanonicalizationOptions, TreeTN};
    ///
    /// let left = DynIndex::new_dyn(2);
    /// let bond = DynIndex::new_dyn(2);
    /// let right = DynIndex::new_dyn(2);
    /// let mut tree = TreeTN::<_, usize>::from_tensors(
    ///     vec![
    ///         IdxTensor::from_dense(vec![left, bond.clone()], vec![1.0, 0.0, 0.0, 1.0]).unwrap(),
    ///         IdxTensor::from_dense(vec![bond, right], vec![1.0, 0.0, 0.0, 1.0]).unwrap(),
    ///     ],
    ///     vec![0, 1],
    /// ).unwrap();
    /// tree.canonicalize_mut([0], CanonicalizationOptions::default()).unwrap();
    /// assert_eq!(tree.canonical_region().iter().copied().collect::<Vec<_>>(), vec![0]);
    /// ```
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetn::{TreeTN, CanonicalizationOptions};
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorLike};
    ///
    /// let s0 = DynIndex::new_dyn(2);
    /// let bond = DynIndex::new_dyn(3);
    /// let s1 = DynIndex::new_dyn(2);
    ///
    /// let t0 = IdxTensor::from_dense(
    ///     vec![s0.clone(), bond.clone()],
    ///     vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0],
    /// ).unwrap();
    /// let t1 = IdxTensor::from_dense(
    ///     vec![bond.clone(), s1.clone()],
    ///     vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0],
    /// ).unwrap();
    ///
    /// let tn = TreeTN::<_, String>::from_tensors(
    ///     vec![t0, t1],
    ///     vec!["A".to_string(), "B".to_string()],
    /// ).unwrap();
    ///
    /// // Canonicalize towards node "A"
    /// let tn = tn.canonicalize(["A".to_string()], CanonicalizationOptions::default()).unwrap();
    /// assert!(tn.is_canonicalized());
    /// ```
    pub fn canonicalize(
        mut self,
        canonical_region: impl IntoIterator<Item = V>,
        options: CanonicalizationOptions,
    ) -> std::result::Result<Self, TreeTNOperationError> {
        let center_v: HashSet<V> = canonical_region.into_iter().collect();

        // Smart behavior when not forced
        if !options.force {
            // Check if already canonicalized with a different form
            if let Some(current_form) = self.canonical_form {
                if current_form != options.form {
                    return Err(TreeTNOperationError::invalid_configuration(
                        anyhow::anyhow!(
                            "Cannot move ortho center: current form is {:?} but {:?} was requested. \
                             Use CanonicalizationOptions::forced() to re-canonicalize with a different form.",
                            current_form,
                            options.form
                        )
                        .context("canonicalize: form mismatch"),
                    ));
                }
            }

            // Check if already at target
            if self.canonical_region == center_v && self.canonical_form == Some(options.form) {
                return Ok(self);
            }
        }

        // Perform canonicalization
        let scope = self.sweep_scope_for(&options);
        self.canonicalize_impl_scoped(center_v, options.form, "canonicalize", None, scope)?;
        Ok(self)
    }

    /// Canonicalize the network in-place towards the specified center using options.
    ///
    /// This is the `&mut self` version of [`Self::canonicalize`].
    ///
    /// # Errors
    ///
    /// Returns a [`TreeTNOperationError`] in the same cases as
    /// [`Self::canonicalize`]: a form mismatch when the network is already
    /// canonical in a different form and `options` is not forced, a shape or
    /// index mismatch, a factorization failure, and, under
    /// [`CanonicalForm::LU`] and [`CanonicalForm::CI`], a zero tensor that has to
    /// be factorized. The network is left unchanged when an error is returned.
    pub fn canonicalize_mut(
        &mut self,
        canonical_region: impl IntoIterator<Item = V>,
        options: CanonicalizationOptions,
    ) -> std::result::Result<(), TreeTNOperationError>
    where
        Self: Default,
    {
        // Keep a snapshot until canonicalization commits: the previous
        // take-based implementation left `self` as an empty default network
        // whenever validation or factorization failed. The standard
        // `IdxTensor` payload is reference-counted, so its snapshot shares the
        // numerical storage while copying topology and metadata.
        let original = self.clone();
        let taken = std::mem::take(self);
        match taken.canonicalize(canonical_region, options) {
            Ok(result) => {
                *self = result;
                Ok(())
            }
            Err(e) => {
                *self = original;
                Err(e)
            }
        }
    }

    /// Internal implementation for canonicalization.
    ///
    /// This is the core canonicalization logic that public methods delegate to.
    /// Under the LU and CI forms it fails on a zero tensor that has to be
    /// factorized; the error message names the factorization cause. Edges
    /// processed before the failure stay rewritten, so callers that promise an
    /// unchanged network on error must work on a copy.
    pub(crate) fn canonicalize_impl(
        &mut self,
        canonical_region: impl IntoIterator<Item = V>,
        form: CanonicalForm,
        context_name: &str,
    ) -> Result<()> {
        self.canonicalize_impl_scoped(canonical_region, form, context_name, None, SweepScope::Full)
    }

    /// Context-scoped canonicalization.
    ///
    /// Only the unitary (QR) form has a scoped path; LU/CI forms return
    /// errors instead of running, so the LU/CI zero-tensor failure of
    /// [`Self::canonicalize_impl`] cannot occur here.
    pub(crate) fn canonicalize_impl_in(
        &mut self,
        canonical_region: impl IntoIterator<Item = V>,
        form: CanonicalForm,
        context_name: &str,
        context: &tensor4all_tensorbackend::ExecutionContext,
    ) -> Result<()> {
        self.canonicalize_impl_scoped(
            canonical_region,
            form,
            context_name,
            Some(context),
            SweepScope::Full,
        )
    }

    /// Which edges a non-forced or forced `canonicalize` call has to sweep.
    ///
    /// The path-only move applies only when the call is not forced, the
    /// network is already canonical in the requested form, and that form is
    /// [`CanonicalForm::Unitary`]. Everything else sweeps every edge.
    pub(super) fn sweep_scope_for(&self, options: &CanonicalizationOptions) -> SweepScope {
        if !options.force
            && options.form == CanonicalForm::Unitary
            && self.canonical_form == Some(CanonicalForm::Unitary)
            && !self.canonical_region.is_empty()
        {
            SweepScope::FromCurrent
        } else {
            SweepScope::Full
        }
    }

    /// Edges of a full sweep towards the new region that a network already
    /// canonical at `old_region` still has to factorize.
    ///
    /// `full_edges` is the leaves-towards-center order of a full sweep. An
    /// edge `(src, dst)` is kept when `src` belongs to the old region (its
    /// tensor is not an isometry), when its recorded `ortho_towards` does not
    /// name `dst`, or when an earlier kept edge absorbed a factor into `src`.
    /// Children come before parents in `full_edges`, so the last rule
    /// propagates every kept edge to the new region. Moving a single-node
    /// center from `A` to `B` keeps exactly the edges of the path `A -> B`.
    fn edges_not_oriented_towards_region(
        &self,
        old_region: &HashSet<V>,
        full_edges: Vec<(NodeIndex, NodeIndex)>,
    ) -> Vec<(NodeIndex, NodeIndex)> {
        let mut absorbed: FxHashSet<NodeIndex> = FxHashSet::default();
        let mut kept = Vec::new();
        for (src, dst) in full_edges {
            let in_old_region = self
                .graph
                .node_name(src)
                .is_some_and(|name| old_region.contains(name));
            let oriented = self
                .graph
                .graph()
                .find_edge(src, dst)
                .and_then(|edge| self.ortho_towards_node_index(edge))
                == Some(dst);
            if in_old_region || !oriented || absorbed.contains(&src) {
                absorbed.insert(dst);
                kept.push((src, dst));
            }
        }
        kept
    }

    /// Prepare the sweep towards `canonical_region` and return the edges to
    /// factorize under `scope`.
    ///
    /// Under [`SweepScope::FromCurrent`] the recorded `ortho_towards` entries
    /// of bonds inside the new region are dropped, since those bonds are no
    /// longer oriented.
    fn sweep_edges_for_scope(
        &mut self,
        canonical_region: impl IntoIterator<Item = V>,
        context_name: &str,
        scope: SweepScope,
    ) -> Result<Vec<(NodeIndex, NodeIndex)>> {
        let old_region = self.canonical_region.clone();
        let Some(sweep_ctx) = self.prepare_sweep_to_center(canonical_region, context_name)? else {
            return Ok(Vec::new());
        };
        match scope {
            SweepScope::Full => Ok(sweep_ctx.edges),
            SweepScope::FromCurrent => {
                let inside: Vec<T::Index> = self
                    .graph
                    .graph()
                    .edge_indices()
                    .filter(|&edge| {
                        self.graph
                            .graph()
                            .edge_endpoints(edge)
                            .is_some_and(|(a, b)| {
                                [a, b].iter().all(|&n| {
                                    self.graph
                                        .node_name(n)
                                        .is_some_and(|name| self.canonical_region.contains(name))
                                })
                            })
                    })
                    .filter_map(|edge| self.bond_index(edge).cloned())
                    .collect();
                for bond in &inside {
                    self.ortho_towards.remove(bond);
                }
                Ok(self.edges_not_oriented_towards_region(&old_region, sweep_ctx.edges))
            }
        }
    }

    /// Move the orthogonality center of a unitary-canonical network to the
    /// node of `region` nearest to the current canonical region, sweeping only
    /// the edges that are not already oriented towards it.
    ///
    /// This is the shared path move of the sweeping algorithms (GSE, TDVP).
    /// It is a no-op when `region` already overlaps the canonical region. The
    /// recorded canonical form is left unchanged.
    ///
    /// # Errors
    ///
    /// Fails when `region` is empty, the network is not canonicalized, no
    /// node of `region` is reachable, or a QR factorization fails.
    pub(crate) fn move_center_towards_region(
        &mut self,
        region: &[V],
        context_name: &str,
    ) -> Result<()> {
        if region.is_empty() {
            return Err(anyhow::anyhow!(
                "{context_name}: cannot move center to an empty region"
            ));
        }
        if self.canonical_region.is_empty() {
            return Err(anyhow::anyhow!(
                "{context_name}: state is not canonicalized"
            ));
        }
        if region
            .iter()
            .any(|node| self.canonical_region.contains(node))
        {
            return Ok(());
        }
        let current: HashSet<NodeIndex> = self
            .canonical_region
            .iter()
            .filter_map(|name| self.graph.node_index(name))
            .collect();
        let topology = self.site_index_network.topology();
        let target = region
            .iter()
            .filter_map(|name| {
                let idx = topology.node_index(name)?;
                let len = topology.shortest_path_from_region(&current, idx)?.len();
                Some((len, name))
            })
            .min_by_key(|(len, _)| *len)
            .map(|(_, name)| name.clone())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "{context_name}: no path from canonical region {:?} to {:?}",
                    self.canonical_region,
                    region
                )
            })?;
        let edges = self.sweep_edges_for_scope([target], context_name, SweepScope::FromCurrent)?;
        for (src, dst) in edges {
            self.sweep_edge_full_rank(src, dst, FactorizeAlg::QR, Canonical::Left, context_name)?;
        }
        Ok(())
    }

    pub(super) fn canonicalize_impl_scoped(
        &mut self,
        canonical_region: impl IntoIterator<Item = V>,
        form: CanonicalForm,
        context_name: &str,
        context: Option<&tensor4all_tensorbackend::ExecutionContext>,
        scope: SweepScope,
    ) -> Result<()> {
        // Determine algorithm from form
        let alg = match form {
            CanonicalForm::Unitary => FactorizeAlg::QR,
            CanonicalForm::LU => FactorizeAlg::LU,
            CanonicalForm::CI => FactorizeAlg::CI,
        };
        if context.is_some() && alg != FactorizeAlg::QR {
            return Err(anyhow::anyhow!(
                "{}: unsupported canonical form (only unitary has a context-scoped path)",
                context_name
            ));
        }

        // Edges to sweep, leaves towards center (empty region: nothing to do)
        let edges = self.sweep_edges_for_scope(canonical_region, context_name, scope)?;
        if self.canonical_region.is_empty() {
            return Ok(());
        }

        // Process edges in order (leaves towards center)
        for (src, dst) in &edges {
            match context {
                Some(execution) => self.sweep_edge_full_rank_in(
                    *src,
                    *dst,
                    alg,
                    Canonical::Left,
                    context_name,
                    execution,
                )?,
                None => {
                    self.sweep_edge_full_rank(*src, *dst, alg, Canonical::Left, context_name)?
                }
            }
        }

        // Set the canonical form
        self.canonical_form = Some(form);

        Ok(())
    }
}

impl<V> TreeTN<tensor4all_core::IdxTensor, V>
where
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    /// Canonicalize a dense [`tensor4all_core::IdxTensor`] network on a caller-owned explicit `Session`.
    ///
    /// The runtime-free counterpart of [`TreeTN::canonicalize`]: the sweep order,
    /// the region validation, the full-rank factorization and the dst absorption
    /// are the shared code paths, while every numerical leaf runs on `session`
    /// and publishes plain host-storage tensors. Nothing here enters another
    /// session or the process-global eager runtime, so a caller that already owns
    /// a caller with a live `Session` can call it directly.
    ///
    /// [`CanonicalForm::Unitary`] (QR) and [`CanonicalForm::CI`] have an
    /// explicit-session path; the LU form returns a typed error instead of
    /// running on another runtime. The smart no-op and form-mismatch behavior
    /// of [`TreeTN::canonicalize`] is preserved when `options.force` is false.
    ///
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError`] under the same conditions as
    /// [`TreeTN::canonicalize`] for the supported forms (under CI, a zero
    /// tensor that has to be factorized), when the LU form is requested, and
    /// when the supplied session rejects a leaf.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
    /// use tensor4all_treetn::{CanonicalizationOptions, TreeTN};
    ///
    /// let left = DynIndex::new_dyn(2);
    /// let bond = DynIndex::new_dyn(2);
    /// let right = DynIndex::new_dyn(2);
    /// let tree = TreeTN::<_, usize>::from_tensors(
    ///     vec![
    ///         IdxTensor::from_dense(vec![left, bond.clone()], vec![1.0, 0.0, 0.0, 1.0])?,
    ///         IdxTensor::from_dense(vec![bond, right], vec![1.0, 0.0, 0.0, 1.0])?,
    ///     ],
    ///     vec![0, 1],
    /// )?;
    ///
    /// let mut backend = CpuBackend::with_threads(1)?;
    /// let mut session = Session::new(backend.engine_mut());
    /// let mut tree =
    ///     tree.canonicalize_on_session([0], CanonicalizationOptions::default(), &mut session)?;
    /// let norm = tree.norm_on_session(&mut session)?;
    /// assert_eq!(tree.canonical_region().iter().copied().collect::<Vec<_>>(), vec![0]);
    /// // The two contraction identities represent one 2x2 identity, norm sqrt(2).
    /// assert!((norm - 2.0_f64.sqrt()).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn canonicalize_on_session(
        mut self,
        canonical_region: impl IntoIterator<Item = V>,
        options: CanonicalizationOptions,
        session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    ) -> std::result::Result<Self, TreeTNOperationError> {
        let center_v: HashSet<V> = canonical_region.into_iter().collect();

        if !options.force {
            if let Some(current_form) = self.canonical_form {
                if current_form != options.form {
                    return Err(TreeTNOperationError::invalid_configuration(
                        anyhow::anyhow!(
                            "Cannot move ortho center: current form is {:?} but {:?} was requested. \
                             Use CanonicalizationOptions::forced() to re-canonicalize with a different form.",
                            current_form,
                            options.form
                        )
                        .context("canonicalize_on_session: form mismatch"),
                    ));
                }
            }
            if self.canonical_region == center_v && self.canonical_form == Some(options.form) {
                return Ok(self);
            }
        }

        let scope = self.sweep_scope_for(&options);
        self.canonicalize_impl_on_session_scoped(
            center_v,
            options.form,
            "canonicalize_on_session",
            session,
            scope,
        )?;
        Ok(self)
    }

    /// Canonicalize in place on a caller-owned explicit `Session`.
    ///
    /// The `&mut self` version of [`Self::canonicalize_on_session`]. Like
    /// [`TreeTN::canonicalize_mut`], the network is left unchanged when an error
    /// is returned.
    ///
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError`] under the same conditions as
    /// [`Self::canonicalize_on_session`].
    pub fn canonicalize_mut_on_session(
        &mut self,
        canonical_region: impl IntoIterator<Item = V>,
        options: CanonicalizationOptions,
        session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    ) -> std::result::Result<(), TreeTNOperationError> {
        let original = self.clone();
        let taken = std::mem::take(self);
        match taken.canonicalize_on_session(canonical_region, options, session) {
            Ok(result) => {
                *self = result;
                Ok(())
            }
            Err(error) => {
                *self = original;
                Err(error)
            }
        }
    }

    /// Session-scoped canonicalization body for the concrete frontend.
    ///
    /// The unitary (QR) and CI forms have an explicit-session path; LU does
    /// not. Under CI, a zero tensor that has to be factorized fails as on the
    /// compatibility route.
    pub(crate) fn canonicalize_impl_on_session(
        &mut self,
        canonical_region: impl IntoIterator<Item = V>,
        form: CanonicalForm,
        context_name: &str,
        session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    ) -> Result<()> {
        self.canonicalize_impl_on_session_scoped(
            canonical_region,
            form,
            context_name,
            session,
            SweepScope::Full,
        )
    }

    /// Force a unitary sweep while allowing a common rescaling of each QR
    /// transfer factor before it is absorbed into the next core.
    pub(crate) fn canonicalize_with_scaled_qr_transfer_on_session(
        mut self,
        canonical_region: impl IntoIterator<Item = V>,
        session: &mut Session<'_>,
        rescale_transfer: impl FnMut(IdxTensor) -> Result<IdxTensor>,
    ) -> std::result::Result<Self, TreeTNOperationError> {
        self.canonicalize_impl_on_session_scoped_with_transfer(
            canonical_region,
            CanonicalForm::Unitary,
            "canonicalize_with_scaled_qr_transfer_on_session",
            session,
            SweepScope::Full,
            rescale_transfer,
        )?;
        Ok(self)
    }

    pub(super) fn canonicalize_impl_on_session_scoped(
        &mut self,
        canonical_region: impl IntoIterator<Item = V>,
        form: CanonicalForm,
        context_name: &str,
        session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
        scope: SweepScope,
    ) -> Result<()> {
        self.canonicalize_impl_on_session_scoped_with_transfer(
            canonical_region,
            form,
            context_name,
            session,
            scope,
            Ok,
        )
    }

    fn canonicalize_impl_on_session_scoped_with_transfer(
        &mut self,
        canonical_region: impl IntoIterator<Item = V>,
        form: CanonicalForm,
        context_name: &str,
        session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
        scope: SweepScope,
        mut rescale_transfer: impl FnMut(IdxTensor) -> Result<IdxTensor>,
    ) -> Result<()> {
        let alg = match form {
            CanonicalForm::Unitary => FactorizeAlg::QR,
            CanonicalForm::CI => FactorizeAlg::CI,
            CanonicalForm::LU => {
                return Err(anyhow::anyhow!(
                    "{}: unsupported canonical form (LU has no explicit-session path)",
                    context_name
                ))
            }
        };

        let edges = self.sweep_edges_for_scope(canonical_region, context_name, scope)?;
        if self.canonical_region.is_empty() {
            return Ok(());
        }

        for (src, dst) in &edges {
            self.sweep_edge_with_on_session(
                *src,
                *dst,
                alg,
                context_name,
                session,
                |session, tensor, left| {
                    let mut factors = tensor4all_core::factorize_full_rank_on_session(
                        session,
                        tensor,
                        left,
                        alg,
                        Canonical::Left,
                    )?;
                    factors.right = rescale_transfer(factors.right)?;
                    Ok(factors)
                },
            )?;
        }

        self.canonical_form = Some(form);
        Ok(())
    }

    /// Session QR sweep that keeps spectator identity nodes compact.
    ///
    /// A dense node whose sweep edge leads into a chain of degree-two identity
    /// nodes is factorized as usual. The identity chain is then not
    /// factorized: the `R` factor is relabelled across it and absorbed into the
    /// dense node behind the chain, and every identity of the chain is rebuilt
    /// as a compact identity on the new bond. The gauge therefore propagates
    /// across the spectator exactly as in the dense sweep, and no dense
    /// identity is formed. When no such chain exists behind a dense source (an
    /// identity leaf, or an identity of degree above two), the source is swept
    /// as usual and only the identity is not factorized; an identity source is
    /// a pure relabelling and is skipped.
    pub(crate) fn canonicalize_impl_on_session_skipping_nodes(
        &mut self,
        canonical_region: impl IntoIterator<Item = V>,
        form: CanonicalForm,
        context_name: &str,
        identity_nodes: &super::contraction::IdentityNodes<DynIndex, V>,
        session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    ) -> Result<()> {
        let alg = match form {
            CanonicalForm::Unitary => FactorizeAlg::QR,
            CanonicalForm::CI => FactorizeAlg::CI,
            CanonicalForm::LU => {
                return Err(anyhow::anyhow!(
                    "{}: unsupported canonical form (LU has no explicit-session path)",
                    context_name
                ))
            }
        };

        let Some(sweep_ctx) = self.prepare_sweep_to_center(canonical_region, context_name)? else {
            return Ok(());
        };
        let is_identity = |tn: &Self, node: NodeIndex| {
            tn.graph
                .node_name(node)
                .is_some_and(|name| identity_nodes.contains_key(name))
        };
        let sweep_edges: FxHashSet<(NodeIndex, NodeIndex)> =
            sweep_ctx.edges.iter().copied().collect();
        let mut handled: FxHashSet<(NodeIndex, NodeIndex)> = FxHashSet::default();
        for &(src, dst) in &sweep_ctx.edges {
            if handled.contains(&(src, dst)) || is_identity(self, src) {
                continue;
            }
            if is_identity(self, dst) {
                if let Some(chain) =
                    self.identity_chain_behind(src, dst, identity_nodes, &sweep_edges)
                {
                    for pair in chain.windows(2) {
                        handled.insert((pair[0], pair[1]));
                    }
                    let mut path = vec![src];
                    path.extend(chain);
                    self.sweep_across_identity_chain(
                        &path,
                        alg,
                        identity_nodes,
                        context_name,
                        session,
                    )?;
                    continue;
                }
                // No compact chain behind `dst` (an identity leaf, an identity
                // of degree above two, or a chain leaving the sweep): the dense
                // source is factorized as usual below.
            }
            self.sweep_edge_with_on_session(
                src,
                dst,
                alg,
                context_name,
                session,
                |session, tensor, left| {
                    tensor4all_core::factorize_full_rank_on_session(
                        session,
                        tensor,
                        left,
                        alg,
                        Canonical::Left,
                    )
                    .map_err(anyhow::Error::from)
                },
            )?;
        }

        // The compact identity factors are not isometries of the factorization
        // sweep. Do not claim a canonical form for the partially canonicalized
        // operator.
        self.canonical_form = None;
        Ok(())
    }

    /// Walk from the identity node `first` (entered from the dense `src`)
    /// along the sweep and return `[first, .., last_identity, dense]`, or
    /// `None` when the chain is not a run of compact degree-two identities
    /// ending at a dense node on the sweep.
    fn identity_chain_behind(
        &self,
        src: NodeIndex,
        first: NodeIndex,
        identity_nodes: &super::contraction::IdentityNodes<DynIndex, V>,
        sweep_edges: &FxHashSet<(NodeIndex, NodeIndex)>,
    ) -> Option<Vec<NodeIndex>> {
        let mut chain = vec![first];
        let mut prev = src;
        let mut current = first;
        loop {
            let name = self.graph.node_name(current)?;
            let pairs = identity_nodes.get(name)?;
            let neighbors: Vec<NodeIndex> = self.graph.graph().neighbors(current).collect();
            if neighbors.len() != 2 {
                return None;
            }
            // The tensor must be exactly the site deltas and the two bonds.
            let tensor = self.tensor(current)?;
            if tensor.external_indices().len() != 2 * pairs.len() + 2 {
                return None;
            }
            let next = *neighbors.iter().find(|&&n| n != prev)?;
            if !sweep_edges.contains(&(current, next)) {
                return None;
            }
            chain.push(next);
            let next_name = self.graph.node_name(next)?;
            if !identity_nodes.contains_key(next_name) {
                return Some(chain);
            }
            prev = current;
            current = next;
        }
    }

    /// Factorize `path[0]` towards `path[1]` and carry `R` across the identity
    /// nodes `path[1..len-1]` into the dense node `path[len-1]`.
    fn sweep_across_identity_chain(
        &mut self,
        path: &[NodeIndex],
        alg: FactorizeAlg,
        identity_nodes: &super::contraction::IdentityNodes<DynIndex, V>,
        context_name: &str,
        session: &mut Session<'_>,
    ) -> Result<()> {
        let ctx = |what: &str| format!("{context_name}: identity-chain sweep: {what}");
        let src = path[0];
        let dense = path[path.len() - 1];
        let identities = &path[1..path.len() - 1];

        // Edges and old bonds along the path.
        let mut edges = Vec::with_capacity(path.len() - 1);
        let mut old_bonds: Vec<DynIndex> = Vec::with_capacity(path.len() - 1);
        for pair in path.windows(2) {
            let edge = self
                .graph
                .graph()
                .edges_connecting(pair[0], pair[1])
                .next()
                .map(|e| petgraph::visit::EdgeRef::id(&e))
                .ok_or_else(|| anyhow::anyhow!("edge not found"))
                .with_context(|| ctx("edge"))?;
            let bond = self
                .bond_index(edge)
                .ok_or_else(|| anyhow::anyhow!("bond index not found"))
                .with_context(|| ctx("bond"))?
                .clone();
            edges.push(edge);
            old_bonds.push(bond);
        }

        let tensor_src = self
            .tensor(src)
            .ok_or_else(|| anyhow::anyhow!("source tensor missing"))
            .with_context(|| ctx("source"))?;
        let left_inds: Vec<DynIndex> = tensor_src
            .external_indices()
            .into_iter()
            .filter(|idx| *idx != old_bonds[0])
            .collect();
        if left_inds.is_empty() {
            // A site-free source has nothing to orthogonalize.
            return Ok(());
        }
        let factorized = tensor4all_core::factorize_full_rank_on_session(
            session,
            tensor_src,
            &left_inds,
            alg,
            Canonical::Left,
        )
        .map_err(anyhow::Error::from)
        .with_context(|| ctx("factorization failed"))?;
        let first_bond = factorized.bond_index;

        // New bonds: `first_bond` on the source edge and fresh same-dimension
        // copies on every following edge.
        let mut new_bonds = vec![first_bond.clone()];
        for _ in 1..edges.len() {
            new_bonds.push(first_bond.sim());
        }
        let last = edges.len() - 1;

        // R(first_bond, old_bonds[0]) -> R(new_bonds[last], old_bonds[last]).
        let r = if last == 0 {
            factorized.right
        } else {
            factorized
                .right
                .replaceind(&first_bond, &new_bonds[last])
                .and_then(|r| r.replaceind(&old_bonds[0], &old_bonds[last]))
                .map_err(anyhow::Error::from)
                .with_context(|| ctx("relabelling R"))?
        };
        let dense_tensor = self
            .tensor(dense)
            .ok_or_else(|| anyhow::anyhow!("dense tensor missing"))
            .with_context(|| ctx("dense"))?;
        let new_dense = tensor4all_core::contract_pair_on_session(
            session,
            dense_tensor,
            &r,
            tensor4all_core::PairwiseContractionOptions::new(),
        )
        .map_err(anyhow::Error::from)
        .with_context(|| ctx("absorbing R"))?;

        let mut new_identities = Vec::with_capacity(identities.len());
        for (i, &node) in identities.iter().enumerate() {
            let name = self
                .graph
                .node_name(node)
                .ok_or_else(|| anyhow::anyhow!("identity node name missing"))
                .with_context(|| ctx("identity"))?;
            let pairs = identity_nodes
                .get(name)
                .ok_or_else(|| anyhow::anyhow!("identity pairs missing"))
                .with_context(|| ctx("identity"))?;
            let complex = self.tensor(node).is_some_and(|t| t.is_complex());
            let mut inputs: Vec<DynIndex> = pairs.iter().map(|(a, _)| a.clone()).collect();
            let mut outputs: Vec<DynIndex> = pairs.iter().map(|(_, b)| b.clone()).collect();
            inputs.push(new_bonds[i].clone());
            outputs.push(new_bonds[i + 1].clone());
            new_identities.push(
                tensor4all_core::structured_identity_tensor(&inputs, &outputs, complex)
                    .map_err(anyhow::Error::from)
                    .with_context(|| ctx("rebuilding identity"))?,
            );
        }

        // Rebind every edge first, then replace the tensors, as `sweep_edge_with`.
        for (i, &edge) in edges.iter().enumerate() {
            self.rebind_edge_bond(edge, &old_bonds[i], new_bonds[i].clone())
                .with_context(|| ctx("rebinding bond"))?;
        }
        self.replace_tensor_preserving_gauge(src, factorized.left)
            .with_context(|| ctx("replacing source"))?;
        for (&node, tensor) in identities.iter().zip(new_identities) {
            self.replace_tensor_preserving_gauge(node, tensor)
                .with_context(|| ctx("replacing identity"))?;
        }
        self.replace_tensor_preserving_gauge(dense, new_dense)
            .with_context(|| ctx("replacing dense node"))?;
        for (i, bond) in new_bonds.iter().enumerate() {
            let toward = self
                .graph
                .node_name(path[i + 1])
                .ok_or_else(|| anyhow::anyhow!("node name missing"))
                .with_context(|| ctx("ortho direction"))?
                .clone();
            self.set_ortho_towards(bond, Some(toward));
        }
        Ok(())
    }

    pub(crate) fn sweep_edge_full_rank_on_session(
        &mut self,
        src: NodeIndex,
        dst: NodeIndex,
        alg: FactorizeAlg,
        canonical: Canonical,
        context_name: &str,
        session: &mut Session<'_>,
    ) -> Result<()> {
        self.sweep_edge_with_on_session(
            src,
            dst,
            alg,
            context_name,
            session,
            |session, tensor, left| {
                tensor4all_core::factorize_full_rank_on_session(
                    session, tensor, left, alg, canonical,
                )
                .map_err(anyhow::Error::from)
            },
        )
    }

    pub(super) fn sweep_edge_with_on_session(
        &mut self,
        src: NodeIndex,
        dst: NodeIndex,
        alg: FactorizeAlg,
        context_name: &str,
        session: &mut Session<'_>,
        factorize: impl FnOnce(
            &mut Session<'_>,
            &IdxTensor,
            &[DynIndex],
        ) -> Result<FactorizeResult<IdxTensor>>,
    ) -> Result<()> {
        let session = std::cell::RefCell::new(session);
        self.sweep_edge_with(
            src,
            dst,
            alg,
            context_name,
            |tensor, left| factorize(&mut session.borrow_mut(), tensor, left),
            |lhs, rhs| {
                tensor4all_core::contract_pair_on_session(
                    &mut session.borrow_mut(),
                    lhs,
                    rhs,
                    tensor4all_core::PairwiseContractionOptions::new(),
                )
                .map_err(anyhow::Error::from)
            },
            |tensor, index, axis| {
                tensor4all_core::stack_along_new_index_on_session(
                    &mut session.borrow_mut(),
                    &[tensor],
                    index,
                    axis,
                )
                .map_err(anyhow::Error::from)
            },
            |tensor, index, position| {
                tensor4all_core::select_indices_on_session(
                    &mut session.borrow_mut(),
                    tensor,
                    std::slice::from_ref(index),
                    &[position],
                )
                .map_err(anyhow::Error::from)
            },
        )
    }
}

#[cfg(test)]
mod tests;
