//! TreeTN leaf operations for certified contractions on global and explicit sessions.

use std::{fmt::Debug, hash::Hash};

use anyhow::Result;
use tensor4all_core::{
    axpby_on_session, contract_with_options_on_session, factorize_full_rank_on_session,
    factorize_svd_with_rank_on_session, norm_on_session, AnyScalar, Canonical, ContractionOptions,
    DynIndex, FactorizeAlg, FactorizeOptions, FactorizeResult, IdxTensor, IndexLike,
    SvdTruncationPolicy, TensorLike, TensorVectorSpace,
};

use crate::TreeTN;

use super::super::{
    apply_structured_delta_block, GlobalLeaves, GlobalZipupCenterOps, LeafOps, SessionViewLeaves,
    ZipupCenterOps,
};

pub(super) trait CertifiedLeaves<T, V>: LeafOps<T>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    fn canonicalize(&self, tree: &mut TreeTN<T, V>, center: &V, operation: &str) -> Result<()>;

    fn full_rank(
        &self,
        tensor: &T,
        left: &[T::Index],
        alg: FactorizeAlg,
    ) -> Result<FactorizeResult<T>>;

    /// Run full SVD once and retain only `rank_of(&singular_values)` left
    /// singular directions without running a second decomposition.
    fn svd_with_rank(
        &self,
        tensor: &T,
        left: &[T::Index],
        rank_of: impl FnOnce(&[f64]) -> usize,
    ) -> Result<FactorizeResult<T>>;

    fn norm(&self, tensor: &T) -> Result<f64>;

    fn subtract(&self, left: &T, right: &T) -> Result<T>;

    fn contract(&self, tensors: &[&T]) -> Result<T> {
        self.contract_refs(tensors)
    }

    fn site_block(&self, state: &T, operator: &T, carried: Option<&T>) -> Result<T>
    where
        Self: Sized,
    {
        if let Some(classes) = self.structured_delta_classes(operator) {
            return apply_structured_delta_block(
                carried.cloned().into_iter().collect(),
                state.clone(),
                operator,
                &classes,
                &[],
                "certified site block",
                None,
                self,
            );
        }
        match carried {
            Some(carried) => self.contract(&[carried, state, operator]),
            None => self.contract(&[state, operator]),
        }
    }
}

impl<T, V> CertifiedLeaves<T, V> for GlobalLeaves
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    fn canonicalize(&self, tree: &mut TreeTN<T, V>, center: &V, operation: &str) -> Result<()> {
        GlobalZipupCenterOps.canonicalize_unitary(tree, center.clone(), operation)
    }

    fn full_rank(
        &self,
        tensor: &T,
        left: &[T::Index],
        alg: FactorizeAlg,
    ) -> Result<FactorizeResult<T>> {
        Ok(tensor.factorize_full_rank(left, alg, Canonical::Left)?)
    }

    fn svd_with_rank(
        &self,
        tensor: &T,
        left: &[T::Index],
        rank_of: impl FnOnce(&[f64]) -> usize,
    ) -> Result<FactorizeResult<T>> {
        let full = tensor.factorize_full_rank(left, FactorizeAlg::SVD, Canonical::Left)?;
        let values = full.singular_values.as_deref().unwrap_or(&[]);
        let rank = rank_of(values);
        let options = FactorizeOptions::svd()
            .with_svd_policy(SvdTruncationPolicy::new(0.0))
            .with_max_bond_dim(rank);
        self.factorize(tensor, left, &options)
    }

    fn norm(&self, tensor: &T) -> Result<f64> {
        Ok(tensor.norm()?)
    }

    fn subtract(&self, left: &T, right: &T) -> Result<T> {
        Ok(left.sub(right)?)
    }
}

impl<V> CertifiedLeaves<IdxTensor, V> for SessionViewLeaves<'_, '_>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    fn canonicalize(
        &self,
        tree: &mut TreeTN<IdxTensor, V>,
        center: &V,
        operation: &str,
    ) -> Result<()> {
        self.canonicalize_unitary(tree, center.clone(), operation)
    }

    fn full_rank(
        &self,
        tensor: &IdxTensor,
        left: &[DynIndex],
        alg: FactorizeAlg,
    ) -> Result<FactorizeResult<IdxTensor>> {
        let mut session = self.session.borrow_mut();
        Ok(factorize_full_rank_on_session(
            &mut session,
            tensor,
            left,
            alg,
            Canonical::Left,
        )?)
    }

    fn svd_with_rank(
        &self,
        tensor: &IdxTensor,
        left: &[DynIndex],
        rank_of: impl FnOnce(&[f64]) -> usize,
    ) -> Result<FactorizeResult<IdxTensor>> {
        let mut session = self.session.borrow_mut();
        Ok(factorize_svd_with_rank_on_session(
            &mut session,
            tensor,
            left,
            Canonical::Left,
            rank_of,
        )?)
    }

    fn norm(&self, tensor: &IdxTensor) -> Result<f64> {
        let mut session = self.session.borrow_mut();
        Ok(norm_on_session(&mut session, tensor)?)
    }

    fn subtract(&self, left: &IdxTensor, right: &IdxTensor) -> Result<IdxTensor> {
        let mut session = self.session.borrow_mut();
        Ok(axpby_on_session(
            &mut session,
            left,
            AnyScalar::new_real(1.0),
            right,
            AnyScalar::new_real(-1.0),
        )?)
    }

    fn contract(&self, tensors: &[&IdxTensor]) -> Result<IdxTensor> {
        // Keep the three-operand blocks intact. A sequential pair contraction
        // can allocate a larger intermediate than the certified block estimate.
        let mut session = self.session.borrow_mut();
        Ok(contract_with_options_on_session(
            &mut session,
            tensors,
            ContractionOptions::new(),
        )?)
    }

    fn site_block(
        &self,
        state: &IdxTensor,
        operator: &IdxTensor,
        carried: Option<&IdxTensor>,
    ) -> Result<IdxTensor> {
        // `apply_structured_delta_block` promotes real->complex via `scale`, which
        // does not widen `f32`/`c32` payload precision to `f64`/`c64`, so keep
        // precision-widening gap contractions on `contract_refs`.
        match self.structured_delta_classes(operator) {
            Some(classes) if operator.is_single_precision() || !state.is_single_precision() => {
                return apply_structured_delta_block(
                    carried.cloned().into_iter().collect(),
                    state.clone(),
                    operator,
                    &classes,
                    &[],
                    "certified site block",
                    None,
                    self,
                );
            }
            _ => {}
        }
        match carried {
            Some(carried) => self.contract_refs(&[carried, state, operator]),
            None => self.contract_refs(&[state, operator]),
        }
    }
}
