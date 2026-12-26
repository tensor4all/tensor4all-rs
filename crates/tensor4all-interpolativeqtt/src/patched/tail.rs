//! The part of a box train that does not depend on the box.
//!
//! Every box of the patch driver is safe, so its train is one sampled core
//! followed by center cores and the last core. Those later cores depend only on
//! the basis and on the number of remaining sites, and a longer tail contains
//! every shorter one. One sweep from the last site therefore serves all depths.

use std::sync::Arc;
use tensor4all_core::{
    contract_pair_on_session, factorize_full_rank_on_session, Canonical, DynIndex, FactorizeAlg,
    IdxTensor, IdxTensorError, IndexLike, PairwiseContractionOptions,
};
use tensor4all_tensorbackend::explicit::Session;
use tensor4all_treetn::{CanonicalForm, TreeTN, TreeTNOperationError};

use crate::error::Result;
use crate::interpolation::{center_core, lift, right_core};
use crate::{InterpolativeQtt, InterpolativeScalar, LagrangePolynomials};

/// Isometric tail cores for every number of remaining sites.
///
/// Memory grows linearly with the longest tail: the cores are shared by all
/// lengths, and each length adds only its square remainder.
#[derive(Debug)]
pub(super) struct ConstantTail {
    /// Basis channel (dimension `(p + 1)^D`) at which a tail is open.
    channel: DynIndex,
    /// Placeholder of every site, replaced by a fresh index in each train.
    site: DynIndex,
    /// `sites[k]` extends the tail of `k` sites to `k + 1` sites.
    sites: Vec<TailSite>,
}

#[derive(Debug)]
struct TailSite {
    /// Isometry from the left bond to the site and the right bond.
    isometry: IdxTensor,
    /// `[left bond, channel]`: the tail that starts here is `remainder * isometries`.
    remainder: IdxTensor,
}

impl ConstantTail {
    /// Orthogonalize the tails of `1..=length` sites in one sweep on `session`.
    pub(super) fn build<T: InterpolativeScalar>(
        basis: &LagrangePolynomials,
        ndims: usize,
        length: usize,
        session: &mut Session<'_>,
    ) -> Result<Self> {
        let center = lift::<T>(&center_core(basis, ndims)?)?;
        let last = lift::<T>(&right_core(basis, ndims)?)?;
        let channel = DynIndex::new_dyn(center.shape()[0]);
        let inner = DynIndex::new_dyn(center.shape()[2]);
        let site = DynIndex::new_dyn(center.shape()[1]);
        let center = IdxTensor::from_dense_compact(
            vec![channel.clone(), site.clone(), inner.clone()],
            center.into_data(),
        )
        .map_err(TreeTNOperationError::from)?;
        let mut open =
            IdxTensor::from_dense_compact(vec![channel.clone(), site.clone()], last.into_data())
                .map_err(TreeTNOperationError::from)?;
        let mut sites: Vec<TailSite> = Vec::with_capacity(length);
        while sites.len() < length {
            if let Some(next) = sites.last() {
                let remainder = next
                    .remainder
                    .replaceind(&channel, &inner)
                    .map_err(TreeTNOperationError::from)?;
                open = contract(session, &center, &remainder)?;
            }
            let row: Vec<_> = open
                .indices()
                .iter()
                .filter(|&index| *index != channel)
                .cloned()
                .collect();
            let factors = factorize_full_rank_on_session(
                session,
                &open,
                &row,
                FactorizeAlg::QR,
                Canonical::Left,
            )
            .map_err(|source| {
                TreeTNOperationError::from(IdxTensorError::Operation {
                    operation: "orthogonalize interpolation tail",
                    source: Arc::new(source),
                })
            })?;
            sites.push(TailSite {
                isometry: factors.left,
                remainder: factors.right,
            });
        }
        Ok(Self {
            channel,
            site,
            sites,
        })
    }

    /// Join the sampled first core to the tail of `remaining - 1` sites.
    ///
    /// `first` is column-major `[fused first site, channel]`. The returned
    /// chain has fresh site indices and is canonical with its center on node 0.
    /// `remaining` is at least two and at most one more than the built length.
    pub(super) fn train<T: InterpolativeScalar>(
        &self,
        first: Vec<T>,
        first_dim: usize,
        remaining: usize,
        session: &mut Session<'_>,
    ) -> Result<InterpolativeQtt> {
        let tail = &self.sites[..remaining - 1];
        let first_site = DynIndex::new_dyn(first_dim);
        let values =
            IdxTensor::from_dense_compact(vec![first_site.clone(), self.channel.clone()], first)
                .map_err(TreeTNOperationError::from)?;
        let mut site_indices = Vec::with_capacity(remaining);
        let mut tensors = Vec::with_capacity(remaining);
        tensors.push(contract(session, &values, &tail[remaining - 2].remainder)?);
        site_indices.push(first_site);
        for part in tail.iter().rev() {
            let site = self.site.sim();
            tensors.push(
                part.isometry
                    .replaceind(&self.site, &site)
                    .map_err(TreeTNOperationError::from)?,
            );
            site_indices.push(site);
        }
        let mut tree = TreeTN::from_tensors(tensors, (0..remaining).collect())?;
        // Every tail core is the isometric factor of a QR towards node 0.
        for node in 0..remaining - 1 {
            if let Some(edge) = tree.edge_between(&node, &(node + 1)) {
                tree.set_edge_ortho_towards(edge, Some(node))?;
            }
        }
        tree.set_canonical_region([0])?;
        tree.set_canonical_form(Some(CanonicalForm::Unitary));
        Ok((tree, site_indices))
    }
}

fn contract(session: &mut Session<'_>, lhs: &IdxTensor, rhs: &IdxTensor) -> Result<IdxTensor> {
    Ok(
        contract_pair_on_session(session, lhs, rhs, PairwiseContractionOptions::new())
            .map_err(TreeTNOperationError::from)?,
    )
}

#[cfg(test)]
mod tests;
