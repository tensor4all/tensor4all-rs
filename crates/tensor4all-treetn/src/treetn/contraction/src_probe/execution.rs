//! Numerical operations used by SRC's probe and chain schedules.

use std::{fmt::Debug, hash::Hash};

use anyhow::Result;
use tensor4all_core::{
    concatenate_along_index_on_session, contract_pair_on_session, factorize_full_rank_on_session,
    factorize_src_batch_on_session, permute_indices_on_session, select_indices_on_session,
    src_error_estimate_on_session, stack_along_new_index_on_session, Canonical, DynIndex,
    FactorizeAlg, FactorizeResult, IdxTensor, IndexLike, PairwiseContractionOptions,
    ProbeBatchGrowth, SvdTruncationPolicy, TensorLike,
};
use tensor4all_tensorbackend::{ExecutionContext, SrcErrorEstimate};

use super::super::{LeafOps, SessionViewLeaves};
use super::TreeTN;
use crate::algorithm::CanonicalForm;

pub(in crate::treetn::contraction) trait SrcOps<T: TensorLike> {
    fn dense(&self, indices: Vec<T::Index>, data: Vec<f64>) -> Result<T> {
        Ok(T::from_dense(indices, data)?)
    }

    fn ones(&self, indices: &[T::Index]) -> Result<T> {
        Ok(T::ones(indices)?)
    }

    fn pair(&self, left: &T, right: &T) -> Result<T> {
        crate::treetn::contract_or_outer_product(left, right)
    }

    /// Contract `left` with the complex conjugate of `right`, which may hold a
    /// structured payload such as the identity of a node outside an operator.
    fn pair_conj(&self, left: &T, right: &T) -> Result<T> {
        self.pair(left, &self.conjugate(right)?)
    }

    fn outer(&self, left: &T, right: &T) -> Result<T> {
        Ok(left.outer_product(right)?)
    }

    fn contract(&self, tensors: &[&T]) -> Result<T> {
        Ok(T::contract(tensors)?)
    }

    fn retaining(&self, tensors: &[&T], retained: &[T::Index]) -> Result<T> {
        Ok(T::contract_retaining_indices(tensors, retained)?)
    }

    fn permute(&self, tensor: &T, indices: &[T::Index]) -> Result<T> {
        Ok(tensor.permuteinds(indices)?)
    }

    fn conjugate(&self, tensor: &T) -> Result<T> {
        Ok(tensor.conj())
    }

    fn concatenate(&self, tensors: &[&T], sources: &[T::Index], index: T::Index) -> Result<T> {
        Ok(T::concatenate_along_new_index(tensors, sources, index)?)
    }

    fn select(&self, tensor: &T, index: &T::Index, position: usize) -> Result<T> {
        Ok(tensor.select_indices(std::slice::from_ref(index), &[position])?)
    }

    fn stack(&self, tensors: &[&T], index: T::Index) -> Result<T> {
        Ok(T::stack_along_new_index(tensors, index, -1)?)
    }

    fn factorize(&self, tensor: &T, left: &[T::Index]) -> Result<FactorizeResult<T>> {
        Ok(tensor.factorize_full_rank(left, FactorizeAlg::QR, Canonical::Left)?)
    }

    /// Grow `previous` by one probe batch, taking ownership of its state so
    /// the update extends it in place (#696).
    fn factorize_batch(
        &self,
        previous: Option<ProbeBatchGrowth<T>>,
        tensor: &T,
        batch: &T::Index,
        left: &[T::Index],
    ) -> Result<ProbeBatchGrowth<T>> {
        Ok(T::grow_probe_batch(previous, tensor, batch, left)?)
    }

    /// Materialize the final growth step's left factor.
    fn finish_batch(
        &self,
        growth: ProbeBatchGrowth<T>,
        left: &[T::Index],
    ) -> Result<FactorizeResult<T>> {
        Ok(T::finish_probe_batch(growth, left)?)
    }

    fn estimate(&self, right: &T) -> Result<SrcErrorEstimate> {
        Ok(right.src_error_estimate()?)
    }

    /// The largest and the smallest nonzero absolute value among the real and
    /// imaginary parts.
    fn component_range(&self, tensor: &T) -> Result<(f64, Option<f64>)> {
        Ok(tensor.component_range()?)
    }

    /// Frobenius norm.
    fn norm(&self, tensor: &T) -> Result<f64> {
        Ok(tensor.norm()?)
    }
}

pub(in crate::treetn::contraction) trait SrcCenterOps<T, V>:
    SrcOps<T>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    fn canonicalize(&self, tree: &mut TreeTN<T, V>, center: &V) -> Result<()>;

    fn truncate(
        &self,
        tree: &mut TreeTN<T, V>,
        center: &V,
        policy: Option<SvdTruncationPolicy>,
        cap: usize,
        operation: &str,
    ) -> Result<()>;
}

pub(super) struct GlobalSrcOps;
impl<T: TensorLike> SrcOps<T> for GlobalSrcOps {}

/// The context route scopes probe construction, factorization, and estimation.
/// Other operations retain the tensor type's default execution path.
pub(in crate::treetn::contraction) struct ContextSrcOps<'a>(
    pub(in crate::treetn::contraction) &'a ExecutionContext,
);

impl<T: TensorLike> SrcOps<T> for ContextSrcOps<'_> {
    fn dense(&self, indices: Vec<T::Index>, data: Vec<f64>) -> Result<T> {
        Ok(T::from_dense_in(self.0, indices, data)?)
    }

    fn ones(&self, indices: &[T::Index]) -> Result<T> {
        Ok(T::ones_in(self.0, indices)?)
    }

    fn factorize(&self, tensor: &T, left: &[T::Index]) -> Result<FactorizeResult<T>> {
        Ok(tensor.factorize_full_rank_in(left, FactorizeAlg::QR, Canonical::Left, self.0)?)
    }

    fn factorize_batch(
        &self,
        previous: Option<ProbeBatchGrowth<T>>,
        tensor: &T,
        batch: &T::Index,
        left: &[T::Index],
    ) -> Result<ProbeBatchGrowth<T>> {
        // `factorize_probe_batch_incremental_in` runs the context-free host
        // route when `self.0` is the process-global CPU context; take that
        // route's owned form so the update state is moved, not cloned (#696).
        if self.0.is_global_default_cpu() {
            if let Some(previous) = previous.as_ref() {
                if let Some(left) = previous.left() {
                    left.validate_context(self.0)?;
                }
                previous.right.validate_context(self.0)?;
            }
            tensor.validate_context(self.0)?;
            return Ok(T::grow_probe_batch(previous, tensor, batch, left)?);
        }
        let previous = previous
            .map(|growth| T::finish_probe_batch(growth, left))
            .transpose()?;
        Ok(ProbeBatchGrowth::from_factorization(
            T::factorize_probe_batch_incremental_in(
                previous.as_ref(),
                tensor,
                batch,
                left,
                self.0,
            )?,
        ))
    }

    fn estimate(&self, right: &T) -> Result<SrcErrorEstimate> {
        Ok(right.src_error_estimate_in(self.0)?)
    }

    fn norm(&self, tensor: &T) -> Result<f64> {
        Ok(tensor.norm_in(self.0)?)
    }

    fn component_range(&self, tensor: &T) -> Result<(f64, Option<f64>)> {
        Ok(tensor.component_range_in(self.0)?)
    }
}

impl<T, V> SrcCenterOps<T, V> for ContextSrcOps<'_>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    fn canonicalize(&self, tree: &mut TreeTN<T, V>, center: &V) -> Result<()> {
        tree.canonicalize_impl_in(
            [center.clone()],
            CanonicalForm::Unitary,
            "contract_src: single-site canonicalization",
            self.0,
        )
    }

    fn truncate(
        &self,
        tree: &mut TreeTN<T, V>,
        center: &V,
        policy: Option<SvdTruncationPolicy>,
        cap: usize,
        operation: &str,
    ) -> Result<()> {
        tree.truncate_impl_in([center.clone()], policy, Some(cap), operation, self.0)
    }
}

impl SrcOps<IdxTensor> for SessionViewLeaves<'_, '_> {
    fn dense(&self, indices: Vec<DynIndex>, data: Vec<f64>) -> Result<IdxTensor> {
        Ok(IdxTensor::from_dense_compact(indices, data)?)
    }

    fn ones(&self, indices: &[DynIndex]) -> Result<IdxTensor> {
        self.dense(indices.to_vec(), vec![1.0; super::product_dim(indices)?])
    }

    fn pair(&self, left: &IdxTensor, right: &IdxTensor) -> Result<IdxTensor> {
        let shared =
            tensor4all_core::index_ops::common_inds::<DynIndex>(left.indices(), right.indices());
        if shared.is_empty() {
            self.outer(left, right)
        } else {
            SrcOps::contract(self, &[left, right])
        }
    }

    fn pair_conj(&self, left: &IdxTensor, right: &IdxTensor) -> Result<IdxTensor> {
        // `conjugate` serves dense payloads only on a session.
        Ok(contract_pair_on_session(
            &mut self.session.borrow_mut(),
            left,
            right,
            PairwiseContractionOptions::new().with_rhs_conj(true),
        )?)
    }

    fn outer(&self, left: &IdxTensor, right: &IdxTensor) -> Result<IdxTensor> {
        self.outer_product(left, right)
    }

    fn contract(&self, tensors: &[&IdxTensor]) -> Result<IdxTensor> {
        self.retaining(tensors, &[])
    }

    fn retaining(&self, tensors: &[&IdxTensor], retained: &[DynIndex]) -> Result<IdxTensor> {
        tensor4all_core::contract_with_options_on_session(
            &mut self.session.borrow_mut(),
            tensors,
            tensor4all_core::ContractionOptions::new().with_retain_indices(retained),
        )
        .map_err(anyhow::Error::from)
    }

    fn permute(&self, tensor: &IdxTensor, indices: &[DynIndex]) -> Result<IdxTensor> {
        Ok(permute_indices_on_session(
            &mut self.session.borrow_mut(),
            tensor,
            indices,
        )?)
    }

    fn conjugate(&self, tensor: &IdxTensor) -> Result<IdxTensor> {
        self.conj(tensor)
    }

    fn concatenate(
        &self,
        tensors: &[&IdxTensor],
        sources: &[DynIndex],
        index: DynIndex,
    ) -> Result<IdxTensor> {
        Ok(concatenate_along_index_on_session(
            &mut self.session.borrow_mut(),
            tensors,
            sources,
            index,
        )?)
    }

    fn select(&self, tensor: &IdxTensor, index: &DynIndex, position: usize) -> Result<IdxTensor> {
        Ok(select_indices_on_session(
            &mut self.session.borrow_mut(),
            tensor,
            std::slice::from_ref(index),
            &[position],
        )?)
    }

    fn stack(&self, tensors: &[&IdxTensor], index: DynIndex) -> Result<IdxTensor> {
        Ok(stack_along_new_index_on_session(
            &mut self.session.borrow_mut(),
            tensors,
            index,
            -1,
        )?)
    }

    fn factorize(
        &self,
        tensor: &IdxTensor,
        left: &[DynIndex],
    ) -> Result<FactorizeResult<IdxTensor>> {
        Ok(factorize_full_rank_on_session(
            &mut self.session.borrow_mut(),
            tensor,
            left,
            FactorizeAlg::QR,
            Canonical::Left,
        )?)
    }

    fn factorize_batch(
        &self,
        previous: Option<ProbeBatchGrowth<IdxTensor>>,
        tensor: &IdxTensor,
        batch: &DynIndex,
        left: &[DynIndex],
    ) -> Result<ProbeBatchGrowth<IdxTensor>> {
        let previous = previous
            .map(|growth| self.finish_batch(growth, left))
            .transpose()?;
        Ok(ProbeBatchGrowth::from_factorization(
            factorize_src_batch_on_session(
                &mut self.session.borrow_mut(),
                previous.as_ref(),
                tensor,
                batch,
                left,
            )?,
        ))
    }

    fn estimate(&self, right: &IdxTensor) -> Result<SrcErrorEstimate> {
        Ok(src_error_estimate_on_session(
            &mut self.session.borrow_mut(),
            right,
        )?)
    }

    fn norm(&self, tensor: &IdxTensor) -> Result<f64> {
        self.tensor_norm(tensor)
    }
}

impl<V> SrcCenterOps<IdxTensor, V> for SessionViewLeaves<'_, '_>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    fn canonicalize(&self, tree: &mut TreeTN<IdxTensor, V>, center: &V) -> Result<()> {
        tree.canonicalize_impl_on_session(
            [center.clone()],
            CanonicalForm::Unitary,
            "contract_src: single-site canonicalization",
            &mut self.session.borrow_mut(),
        )
    }

    fn truncate(
        &self,
        tree: &mut TreeTN<IdxTensor, V>,
        center: &V,
        policy: Option<SvdTruncationPolicy>,
        cap: usize,
        operation: &str,
    ) -> Result<()> {
        tree.truncate_impl_on_session(
            [center.clone()],
            policy,
            Some(cap),
            operation,
            &mut self.session.borrow_mut(),
        )
    }
}
