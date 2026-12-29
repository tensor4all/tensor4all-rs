//! Owned growth state handed between adaptive SRC probe-batch steps (#696).

#[cfg(feature = "global-defaults")]
use super::IncrementalQrState;
use super::{FactorizeError, FactorizeResult};
use crate::defaults::DynIndex;
use crate::index_like::IndexLike;
use crate::tensor_index::TensorIndex;
use num_complex::Complex64;
use tensor4all_tensorbackend::Matrix;

/// A growing probe-batch QR factorization owned by one adaptive SRC loop.
///
/// Adaptive SRC grows a sketch `Y = Q R` batch by batch and only needs the
/// small `R` factor between steps (for its stopping estimate); the `Q`
/// factor is consumed once, after the last step. [`FactorizeResult`] always
/// carries a materialized `Q` and is shared by reference, so resuming from it
/// must copy the whole update state on every step.
/// `ProbeBatchGrowth` is the owned alternative: each step of
/// [`TensorFactorizationLike::grow_probe_batch`] consumes the previous growth
/// value, implementations may keep `Q` inside a private update state instead
/// of materializing it, and
/// [`TensorFactorizationLike::finish_probe_batch`] turns the final value into
/// a [`FactorizeResult`].
///
/// [`TensorFactorizationLike::grow_probe_batch`]: crate::TensorFactorizationLike::grow_probe_batch
/// [`TensorFactorizationLike::finish_probe_batch`]: crate::TensorFactorizationLike::finish_probe_batch
///
/// # Examples
///
/// ```
/// use tensor4all_core::{
///     DynIndex, FactorizeResult, IdxTensor, ProbeBatchGrowth, TensorFactorizationLike,
/// };
///
/// let row = DynIndex::new_dyn(1);
/// let bond = DynIndex::new_bond(1).unwrap();
/// let left = IdxTensor::from_dense(vec![row.clone(), bond.clone()], vec![1.0]).unwrap();
/// let right = IdxTensor::from_dense(vec![bond.clone()], vec![2.0]).unwrap();
/// let growth = ProbeBatchGrowth::from_factorization(FactorizeResult::new(
///     left, right, bond, None, 1,
/// ));
/// assert_eq!(growth.rank, 1);
/// assert!(growth.left().is_some());
/// let finished = IdxTensor::finish_probe_batch(growth, &[row]).unwrap();
/// assert_eq!(finished.left.to_vec::<f64>().unwrap(), vec![1.0]);
/// assert_eq!(finished.right.to_vec::<f64>().unwrap(), vec![2.0]);
/// ```
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ProbeBatchGrowth<T: TensorIndex> {
    /// Small `R` factor of the current sketch, indexed by
    /// `[bond_index, batch]`.
    pub right: T,
    /// Bond index connecting the (possibly not yet materialized) `Q` factor
    /// and [`Self::right`].
    pub bond_index: T::Index,
    /// Current rank of the factorization (dimension of `bond_index`).
    pub rank: usize,
    /// The materialized `Q` factor, or `None` while it lives only inside the
    /// private update state.
    left: Option<T>,
    #[cfg(feature = "global-defaults")]
    incremental_qr_state: Option<IncrementalQrState>,
    /// The left factor while a session route grows it (#1900). At most one of
    /// this, `left` and the state above holds the current left factor.
    session_basis: Option<SessionBasis>,
    /// `R^{-H}` of the last error estimate, for the next one (#1918).
    inverse_adjoint: Option<InverseAdjoint>,
}

/// `R^{-H}` for the leading columns of a growing right factor `R`.
#[derive(Debug, Clone)]
pub(crate) enum InverseAdjoint {
    F64(Matrix<f64>),
    C64(Matrix<Complex64>),
}

/// Left factor of a growth on a caller's session: one column-major buffer that
/// each step extends.
#[derive(Debug, Clone)]
pub(crate) struct SessionBasis {
    /// Orthonormal columns; the rows run over `left`.
    pub(crate) q: BasisValues,
    /// Row indices in the order of the buffer.
    pub(crate) left: Vec<DynIndex>,
}

#[derive(Debug, Clone)]
pub(crate) enum BasisValues {
    F64(Vec<f64>),
    C64(Vec<Complex64>),
}

impl<T: TensorIndex> ProbeBatchGrowth<T> {
    /// Wrap a complete factorization as a growth value.
    ///
    /// The left factor stays materialized, so
    /// [`TensorFactorizationLike::finish_probe_batch`](crate::TensorFactorizationLike::finish_probe_batch)
    /// returns `result` unchanged. Any private incremental update state carried
    /// by `result` is kept for the next growth step.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, FactorizeResult, IdxTensor, ProbeBatchGrowth};
    ///
    /// let bond = DynIndex::new_bond(1).unwrap();
    /// let left = IdxTensor::from_dense(vec![bond.clone()], vec![1.0]).unwrap();
    /// let right = IdxTensor::from_dense(vec![bond.clone()], vec![3.0]).unwrap();
    /// let growth = ProbeBatchGrowth::from_factorization(FactorizeResult::new(
    ///     left, right, bond, None, 1,
    /// ));
    /// assert_eq!(growth.right.to_vec::<f64>().unwrap(), vec![3.0]);
    /// assert_eq!(growth.left().unwrap().to_vec::<f64>().unwrap(), vec![1.0]);
    /// ```
    pub fn from_factorization(result: FactorizeResult<T>) -> Self {
        #[cfg(feature = "global-defaults")]
        let (result, incremental_qr_state) = result.take_incremental_qr_state();
        Self {
            right: result.right,
            bond_index: result.bond_index,
            rank: result.rank,
            left: Some(result.left),
            #[cfg(feature = "global-defaults")]
            incremental_qr_state,
            session_basis: None,
            inverse_adjoint: None,
        }
    }

    /// Return the materialized left (`Q`) factor, or `None` while the
    /// implementation keeps it inside its private update state.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, FactorizeResult, IdxTensor, ProbeBatchGrowth};
    ///
    /// let bond = DynIndex::new_bond(1).unwrap();
    /// let left = IdxTensor::from_dense(vec![bond.clone()], vec![1.0]).unwrap();
    /// let right = IdxTensor::from_dense(vec![bond.clone()], vec![3.0]).unwrap();
    /// let growth = ProbeBatchGrowth::from_factorization(FactorizeResult::new(
    ///     left, right, bond, None, 1,
    /// ));
    /// assert_eq!(growth.left().unwrap().to_vec::<f64>().unwrap(), vec![1.0]);
    /// ```
    pub fn left(&self) -> Option<&T> {
        self.left.as_ref()
    }

    /// Number of rows of the sketch, or `None` if the left factor lives in a
    /// private update state that knows it.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor, ProbeBatchGrowth, TensorFactorizationLike};
    ///
    /// let (row, batch) = (DynIndex::new_dyn(3), DynIndex::new_dyn(1));
    /// let sketch = IdxTensor::from_dense(vec![row.clone(), batch.clone()], vec![1.0, 2.0, 2.0])?;
    /// let growth = IdxTensor::grow_probe_batch(None, &sketch, &batch, &[row.clone()])?;
    /// let factors = IdxTensor::finish_probe_batch(growth, &[row])?;
    /// assert_eq!(ProbeBatchGrowth::from_factorization(factors).sketch_rows(), Some(3));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn sketch_rows(&self) -> Option<usize> {
        if let Some(basis) = &self.session_basis {
            return Some(basis.left.iter().map(IndexLike::dim).product());
        }
        let indices = self.left.as_ref()?.external_indices();
        let rows = indices.iter().filter(|&index| *index != self.bond_index);
        Some(rows.map(IndexLike::dim).product())
    }

    /// Convert a growth value whose left factor is materialized back into a
    /// [`FactorizeResult`], keeping any private update state attached.
    pub(crate) fn into_materialized(self) -> Result<FactorizeResult<T>, FactorizeError> {
        let Some(left) = self.left else {
            return Err(FactorizeError::UnsupportedStorage(
                "probe-batch growth keeps its left factor in an update state this tensor type cannot materialize",
            ));
        };
        let result = FactorizeResult::new(left, self.right, self.bond_index, None, self.rank);
        #[cfg(feature = "global-defaults")]
        let result = match self.incremental_qr_state {
            Some(state) => result.with_incremental_qr_state(state),
            None => result,
        };
        Ok(result)
    }

    /// A growth value whose left factor lives only in `basis`.
    pub(crate) fn on_session(
        right: T,
        bond_index: T::Index,
        rank: usize,
        basis: SessionBasis,
    ) -> Self {
        Self {
            right,
            bond_index,
            rank,
            left: None,
            #[cfg(feature = "global-defaults")]
            incremental_qr_state: None,
            session_basis: Some(basis),
            inverse_adjoint: None,
        }
    }

    /// Split off the basis of a session route, leaving the rest of the value.
    pub(crate) fn take_session_basis(mut self) -> (Self, Option<SessionBasis>) {
        let basis = self.session_basis.take();
        (self, basis)
    }

    /// Make `basis` the left factor.
    pub(crate) fn with_session_basis(mut self, basis: SessionBasis) -> Self {
        self.left = None;
        #[cfg(feature = "global-defaults")]
        {
            self.incremental_qr_state = None;
        }
        self.session_basis = Some(basis);
        self
    }

    /// Take out what the last error estimate kept for the next one.
    pub(crate) fn take_inverse_adjoint(&mut self) -> Option<InverseAdjoint> {
        self.inverse_adjoint.take()
    }

    /// Keep `inverse_adjoint` for the next error estimate.
    pub(crate) fn set_inverse_adjoint(&mut self, inverse_adjoint: Option<InverseAdjoint>) {
        self.inverse_adjoint = inverse_adjoint;
    }

    /// The host update state, if it holds the left factor.
    #[cfg(feature = "global-defaults")]
    pub(crate) fn incremental_qr_state(&self) -> Option<&IncrementalQrState> {
        self.incremental_qr_state.as_ref()
    }

    /// A growth value whose left factor lives only in `state`.
    #[cfg(feature = "global-defaults")]
    pub(crate) fn deferred(
        right: T,
        bond_index: T::Index,
        rank: usize,
        state: IncrementalQrState,
    ) -> Self {
        Self {
            right,
            bond_index,
            rank,
            left: None,
            incremental_qr_state: Some(state),
            session_basis: None,
            inverse_adjoint: None,
        }
    }

    /// Split off the private update state, leaving the rest of the value.
    #[cfg(feature = "global-defaults")]
    pub(crate) fn take_incremental_qr_state(mut self) -> (Self, Option<IncrementalQrState>) {
        let state = self.incremental_qr_state.take();
        (self, state)
    }

    /// Re-attach a private update state.
    #[cfg(feature = "global-defaults")]
    pub(crate) fn with_incremental_qr_state(mut self, state: IncrementalQrState) -> Self {
        self.incremental_qr_state = Some(state);
        self
    }
}
