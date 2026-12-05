//! Canonicalization methods for TreeTN.
//!
//! This module provides methods for canonicalizing tree tensor networks.

use crate::error::TreeTNOperationError;
use std::collections::HashSet;
use std::hash::Hash;

use anyhow::Result;
use petgraph::stable_graph::NodeIndex;
use tensor4all_tensorbackend::explicit::Session;

use crate::algorithm::CanonicalForm;
use tensor4all_core::{Canonical, DynIndex, FactorizeAlg, FactorizeResult, IdxTensor, TensorLike};

use super::TreeTN;
use crate::options::CanonicalizationOptions;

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
    /// - If `options.force` is true:
    ///
    ///   - Always performs full canonicalization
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
        self.canonicalize_impl(center_v, options.form, "canonicalize")?;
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
        self.canonicalize_impl_scoped(canonical_region, form, context_name, None)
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
        self.canonicalize_impl_scoped(canonical_region, form, context_name, Some(context))
    }

    fn canonicalize_impl_scoped(
        &mut self,
        canonical_region: impl IntoIterator<Item = V>,
        form: CanonicalForm,
        context_name: &str,
        context: Option<&tensor4all_tensorbackend::ExecutionContext>,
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

        // Prepare sweep context
        let sweep_ctx = self.prepare_sweep_to_center(canonical_region, context_name)?;

        // If no centers (empty), nothing to do
        let sweep_ctx = match sweep_ctx {
            Some(ctx) => ctx,
            None => return Ok(()),
        };

        // Process edges in order (leaves towards center)
        for (src, dst) in &sweep_ctx.edges {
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

        self.canonicalize_impl_on_session(
            center_v,
            options.form,
            "canonicalize_on_session",
            session,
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

        let sweep_ctx = self.prepare_sweep_to_center(canonical_region, context_name)?;
        let sweep_ctx = match sweep_ctx {
            Some(ctx) => ctx,
            None => return Ok(()),
        };

        for (src, dst) in &sweep_ctx.edges {
            self.sweep_edge_with_on_session(
                *src,
                *dst,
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

        self.canonical_form = Some(form);
        Ok(())
    }

    pub(crate) fn canonicalize_impl_on_session_skipping_nodes(
        &mut self,
        canonical_region: impl IntoIterator<Item = V>,
        form: CanonicalForm,
        context_name: &str,
        skipped_nodes: &std::collections::HashSet<V>,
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
        for (src, dst) in &sweep_ctx.edges {
            let skips_edge = [*src, *dst].into_iter().any(|node| {
                self.graph
                    .node_name(node)
                    .is_some_and(|name| skipped_nodes.contains(name))
            });
            if skips_edge {
                continue;
            }
            self.sweep_edge_with_on_session(
                *src,
                *dst,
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

        // The skipped tensors are compact identity factors, not unitary
        // isometries of the factorization sweep. Do not claim a canonical form
        // for the partially canonicalized operator.
        self.canonical_form = None;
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
