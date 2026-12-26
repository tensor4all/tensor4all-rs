mod src;
pub use src::{
    concatenate_along_index_on_session, factorize_src_batch_on_session, grow_src_batch_on_session,
    src_batch_error_estimate_on_session,
};
pub(crate) use src::{publish_basis, src_rank_tolerance};

use std::sync::Arc;

use tenferro::{DType, Tensor as NativeTensor, TensorScalar};
use tenferro_tensor::TensorRead;
use tensor4all_tensorbackend::{storage_payload_native_read_input, NativeTensorReadInput};

use crate::defaults::contract::PairwiseContractionOptions;
use crate::defaults::idx_tensor::{IdxTensor, IdxTensorError, SessionDenseOperand};
use crate::index_like::IndexLike;
use crate::index_ops::prepare_contraction;

/// Operation name the refusals and errors of this entry point carry.
///
/// Exceptions are the errors that carry a more specific origin: a deferred storage failure keeps
/// [`IdxTensorError::Storage`], and a planning or publication failure keeps its own operation name.
const OP: &str = "contract_pair_on_session";

/// Contract two host tensors, including diagonal and structured payloads, on a caller-held explicit session.
///
/// The planning is the compatibility route's own (`operand_indices_for_contraction` plus
/// `prepare_contraction`), so the result's indices - id, prime level and tags - are the ones
/// [`contract_pair_with_operand_options`](crate::contract_pair_with_operand_options) produces. The
/// execution is the caller's session ([`Session::contraction`](tensor4all_tensorbackend::explicit::Session::contraction),
/// which also promotes mixed dtypes on that session), and the result is published
/// as host storage with the planned axis classes. Neither the process-global
/// session nor an ambient eager runtime is entered, and no graph is compiled.
///
/// Contiguous dense host operands are read in place; only a conjugated complex
/// operand, a strided payload or a pair of different dtypes is copied first.
/// Diagonal and structured operands contract their compact payloads on the
/// session engine, preserving axis classes without expanding logical axes.
///
/// # Errors
///
/// Returns a typed [`IdxTensorError`] for an AD-tracked or device-resident
/// operand, for a non-floating dtype, for an operand whose index list repeats
/// an index, for incompatible index spaces (the planner's shape and dimension
/// errors), when the session rejects the contraction, or when the result cannot
/// be published. Every floating dtype (`f32`, `f64`, `c32`, `c64`) is served;
/// mixed operands use the common promoted dtype, matching compatibility
/// contraction. A deferred storage error is returned as
/// [`IdxTensorError::Storage`] with its original source.
///
/// # Examples
///
/// ```
/// use tensor4all_core::index::{DefaultIndex as Index, DynId};
/// use tensor4all_core::{contract_pair_on_session, IdxTensor, PairwiseContractionOptions};
/// use tensor4all_tensorbackend::CpuExecutionContext;
/// use tensor4all_tensorbackend::CpuBackend;
///
/// let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
/// let i = Index::new_dyn(2);
/// let j = Index::new_dyn(3);
/// let k = Index::new_dyn(2);
/// let lhs: IdxTensor =
///     IdxTensor::from_dense(vec![i.clone(), k.clone()], vec![1.0_f64, 2.0, 3.0, 4.0])?;
/// let rhs: IdxTensor = IdxTensor::from_dense(
///     vec![k.clone(), j.clone()],
///     vec![1.0_f64, 1.0, 1.0, 1.0, 1.0, 1.0],
/// )?;
///
/// let product = context.with_concrete_session(|session| {
///     contract_pair_on_session(session, &lhs, &rhs, PairwiseContractionOptions::new())
/// })??;
/// assert_eq!(product.indices().len(), 2);
/// // Column-major over `[i, j]`: each `j` column sums the two `k` entries of that `i` row.
/// assert_eq!(product.to_vec::<f64>()?, vec![4.0, 6.0, 4.0, 6.0, 4.0, 6.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn contract_pair_on_session(
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    lhs: &IdxTensor,
    rhs: &IdxTensor,
    options: PairwiseContractionOptions,
) -> Result<IdxTensor, IdxTensorError> {
    // Malformed index lists are refused before planning: a repeated index makes the planner's
    // result-length arithmetic underflow, and `replace_indices` can produce one through public API.
    if !lhs.has_unique_indices() || !rhs.has_unique_indices() {
        return Err(IdxTensorError::Operation {
            operation: OP,
            source: Arc::from(
                anyhow::anyhow!(
                    "every index of an operand must be distinct; a repeated index cannot be contracted"
                )
                .into_boxed_dyn_error(),
            ),
        });
    }

    // Planning: the compatibility route's own preparation, with the same conjugated operand index lists.
    let lhs_indices = lhs.operand_indices_for_contraction(options.lhs_conj);
    let rhs_indices = rhs.operand_indices_for_contraction(options.rhs_conj);
    const STACK_RANK: usize = 16;
    let mut lhs_dims_buf = [0usize; STACK_RANK];
    let mut rhs_dims_buf = [0usize; STACK_RANK];
    let lhs_dims_vec;
    let rhs_dims_vec;
    let lhs_dims: &[usize] = if lhs_indices.len() <= STACK_RANK {
        for (dst, idx) in lhs_dims_buf.iter_mut().zip(lhs_indices.iter()) {
            *dst = idx.dim();
        }
        &lhs_dims_buf[..lhs_indices.len()]
    } else {
        lhs_dims_vec = lhs.dims();
        &lhs_dims_vec
    };
    let rhs_dims: &[usize] = if rhs_indices.len() <= STACK_RANK {
        for (dst, idx) in rhs_dims_buf.iter_mut().zip(rhs_indices.iter()) {
            *dst = idx.dim();
        }
        &rhs_dims_buf[..rhs_indices.len()]
    } else {
        rhs_dims_vec = rhs.dims();
        &rhs_dims_vec
    };
    let spec = prepare_contraction(&lhs_indices, lhs_dims, &rhs_indices, rhs_dims)
        .map_err(|error| IdxTensorError::operation(OP, anyhow::Error::new(error)))?;

    if has_structured_payload(lhs) || has_structured_payload(rhs) {
        return IdxTensor::contract_structured_pair_on_session(
            session, lhs, rhs, spec, options, OP,
        );
    }

    // Adapt every dense operand before any session work.
    let lhs_operand = lhs.session_dense_operand(OP)?;
    let rhs_operand = rhs.session_dense_operand(OP)?;

    let lhs_input = read_operand_conj(OP, session, &lhs_operand, options.lhs_conj)?;
    let rhs_input = read_operand_conj(OP, session, &rhs_operand, options.rhs_conj)?;
    let value = contract_operands(session, lhs_input, &spec.axes_a, rhs_input, &spec.axes_b)?;

    IdxTensor::publish_dense_session_result_owned(spec.result_indices, value)
}

/// Compute the inner product of two dense host tensors on a caller-held explicit session.
///
/// This is the reduction companion of [`contract_pair_on_session`] and the operation #510's TT inner
/// product runs hottest. It mirrors [`IdxTensor::inner_product`]: when both operands carry the same index
/// set the right operand is aligned to the left one's order on the session and contracted with the left
/// operand conjugated, and otherwise the two are contracted over their shared indices and the remaining
/// axes are reduced on the session. The result is a plain scalar.
///
/// # Errors
///
/// Returns a typed [`IdxTensorError`] when either operand is tracked, device-resident, structured or
/// compact, has an unsupported dtype, or has repeated or incompatible indices; when the session rejects
/// the contraction or reduction; or when the result cannot be published.
///
/// # Examples
///
/// ```
/// use tensor4all_core::index::{DefaultIndex as Index, DynId};
/// use tensor4all_core::{inner_product_on_session, IdxTensor};
/// use tensor4all_tensorbackend::CpuExecutionContext;
/// use tensor4all_tensorbackend::CpuBackend;
///
/// let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
/// let i = Index::new_dyn(2);
/// let j = Index::new_dyn(2);
/// let lhs: IdxTensor =
///     IdxTensor::from_dense(vec![i.clone(), j.clone()], vec![1.0_f64, 2.0, 3.0, 4.0])?;
/// let rhs: IdxTensor =
///     IdxTensor::from_dense(vec![i.clone(), j.clone()], vec![1.0_f64, 1.0, 1.0, 1.0])?;
///
/// let value = context.with_concrete_session(|session| {
///     inner_product_on_session(session, &lhs, &rhs)
/// })??;
/// // conj(lhs) contracted with rhs over both indices: 1 + 2 + 3 + 4.
/// assert_eq!(value.real(), 10.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn inner_product_on_session(
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    lhs: &IdxTensor,
    rhs: &IdxTensor,
) -> Result<crate::AnyScalar, IdxTensorError> {
    // Malformed index lists are refused before planning, as in the contraction entry point.
    if !lhs.has_unique_indices() || !rhs.has_unique_indices() {
        return Err(IdxTensorError::Operation {
            operation: OP,
            source: Arc::from(
                anyhow::anyhow!(
                    "every index of an operand must be distinct; an inner product needs a valid index space"
                )
                .into_boxed_dyn_error(),
            ),
        });
    }

    let lhs_dims = lhs.dims();
    let rhs_dims = rhs.dims();
    // Both operands are adapted - and therefore refused - before either is materialized, so a refusal on
    // the right cannot follow session work on the left.
    let lhs_operand = lhs.session_dense_operand(OP)?;
    let rhs_operand = rhs.session_dense_operand(OP)?;
    // Planning is metadata too, so it happens before any numerical session work, and the route is decided
    // once: an aligned pair needs only the permutation, an unaligned one needs the planner's axes.
    let route = match alignment_permutation(lhs.indices(), rhs.indices()) {
        Some(perm) => Route::Aligned(perm),
        None => {
            let lhs_indices = lhs.operand_indices_for_contraction(true);
            let rhs_indices = rhs.operand_indices_for_contraction(false);
            Route::Planned(Box::new(
                prepare_contraction(&lhs_indices, &lhs_dims, &rhs_indices, &rhs_dims)
                    .map_err(|error| IdxTensorError::operation(OP, anyhow::Error::new(error)))?,
            ))
        }
    };

    // The left operand is conjugated, exactly as the compatibility route conjugates it.
    let lhs_input = read_operand_conj(OP, session, &lhs_operand, true)?;
    let mut rhs_input = read_operand(OP, &rhs_operand)?;

    let product = match route {
        // Same index set: align the right operand to the left one's order and contract every axis.
        Route::Aligned(perm) => {
            let axes: Vec<usize> = (0..rhs_dims.len()).collect();
            if perm != axes {
                let aligned = session
                    .engine()
                    .transpose_read(rhs_input.as_read(), &perm)
                    .map_err(|error| session_error(OP, error))?;
                rhs_input = NativeTensorReadInput::Owned(aligned);
            }
            contract_operands(session, lhs_input, &axes, rhs_input, &axes)?
        }
        // Different index sets: contract the shared axes and reduce the rest.
        Route::Planned(spec) => {
            let contracted =
                contract_operands(session, lhs_input, &spec.axes_a, rhs_input, &spec.axes_b)?;
            session
                .sum(&contracted)
                .map_err(|error| session_error(OP, error))?
        }
    };

    // The scalar is taken from the concrete value, not through the tensor's eager representation, which
    // would adopt it into the process-global eager runtime.
    let published = IdxTensor::publish_dense_session_result(Vec::new(), &product)?;
    let scalar = match product.dtype() {
        tenferro::DType::F64 => {
            let value = first_scalar::<f64>(&product)?;
            crate::AnyScalar::from_published(value, published)
        }
        tenferro::DType::F32 => {
            let value = first_scalar::<f32>(&product)?;
            crate::AnyScalar::from_published(value, published)
        }
        tenferro::DType::C32 => {
            let value = first_scalar::<num_complex::Complex32>(&product)?;
            crate::AnyScalar::from_published(value, published)
        }
        tenferro::DType::C64 => {
            let value = first_scalar::<num_complex::Complex64>(&product)?;
            crate::AnyScalar::from_published(value, published)
        }
        other => {
            return Err(IdxTensorError::operation(
                OP,
                anyhow::anyhow!(
                    "the explicit-session route returns floating-point scalars, not {other:?}"
                ),
            ));
        }
    };
    Ok(scalar)
}

/// How the session should combine the two operands, decided before any session work.
enum Route {
    /// Both operands carry the same index set: permute the right one into the left one's order.
    Aligned(Vec<usize>),
    /// The index sets differ: contract the planned axes and reduce what is left.
    ///
    /// Boxed because the plan is much larger than the permutation and this enum is matched by value.
    Planned(Box<crate::index_ops::ContractionSpec<crate::defaults::DynIndex>>),
}

/// Read the single element of a rank-zero result.
fn first_scalar<T: TensorScalar>(value: &NativeTensor) -> Result<T, IdxTensorError> {
    value
        .as_slice::<T>()
        .map_err(|error| IdxTensorError::operation(OP, anyhow::Error::new(error)))?
        .first()
        .copied()
        .ok_or_else(|| {
            IdxTensorError::operation(OP, anyhow::anyhow!("the reduced result is empty"))
        })
}

/// The permutation that reorders `rhs`'s axes into `lhs`'s index order, when both carry the same set.
///
/// Returns `None` when an index of `lhs` does not appear in `rhs`, which is the case the caller handles by
/// contracting the shared axes and reducing the rest.
fn alignment_permutation(
    lhs_indices: &[crate::defaults::DynIndex],
    rhs_indices: &[crate::defaults::DynIndex],
) -> Option<Vec<usize>> {
    if lhs_indices.len() != rhs_indices.len() {
        return None;
    }
    let mut perm = Vec::with_capacity(lhs_indices.len());
    for index in lhs_indices {
        let position = rhs_indices
            .iter()
            .position(|candidate| candidate == index)?;
        perm.push(position);
    }
    Some(perm)
}

/// Operation name the sum entry point reports; it shares the seam's adaptation, not its identity.
const SUM_OP: &str = "sum_on_session";

/// Sum every element of a dense host tensor on a caller-held explicit session.
///
/// The reduction companion of the F1 seam for the dense host representations this slice serves, so an app
/// can reduce a value inside a region it holds open. The result is a plain scalar, published from the
/// concrete value rather than adopted into any eager runtime.
///
/// **A zero-length axis folds to the operation's identity**: the compatibility route accumulates from zero
/// over the empty payload and answers `0`, and the session's reduction answers the same `0`, because the
/// backend treats an empty reduction domain as the fold's unit rather than as invalid input (tenferro
/// #2453). The two routes therefore agree over the whole served domain. The unit is the fold's own - `sum`
/// answers `0`, `prod` would answer `1` - and a reduction with no finite unit (`max`/`min`) keeps the
/// backend's typed refusal; this seam serves `sum` only, so it never exercises that boundary.
///
/// # Errors
///
/// Returns a typed [`IdxTensorError`] under the same conditions as [`contract_pair_on_session`] refuses an
/// operand - a tracked value, a device-resident operand, a diagonal, structured or compact payload, a
/// deferred storage error, an unsupported dtype - when the session rejects the reduction, or when the
/// result cannot be published.
///
/// # Examples
///
/// ```
/// use tensor4all_core::index::{DefaultIndex as Index, DynId};
/// use tensor4all_core::{sum_on_session, IdxTensor};
/// use tensor4all_tensorbackend::CpuExecutionContext;
/// use tensor4all_tensorbackend::CpuBackend;
///
/// let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
/// let i = Index::new_dyn(2);
/// let k = Index::new_dyn(3);
/// let tensor: IdxTensor =
///     IdxTensor::from_dense(vec![i.clone(), k.clone()], vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])?;
///
/// let total = context.with_concrete_session(|session| sum_on_session(session, &tensor))??;
/// assert_eq!(total.real(), 21.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn sum_on_session(
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    tensor: &IdxTensor,
) -> Result<crate::AnyScalar, IdxTensorError> {
    // The operand is adapted - and therefore refused - before any session work, as in the other slices. The
    // result is published as a rank-zero `IdxTensor` whose compact storage keeps the reduced dtype, so a
    // narrow `f32`/`c32` operand yields a narrow scalar rather than a widened one.
    let operand = tensor.session_dense_operand(SUM_OP)?;
    let input = read_operand(SUM_OP, &operand)?;
    let axes: Vec<usize> = (0..input.shape().len()).collect();
    // A rank-zero value has nothing to reduce; it is copied into the result.
    let reduced = if axes.is_empty() {
        owned_input(SUM_OP, session, input)?
    } else {
        session
            .engine()
            .reduce_sum_read(input.as_read(), &axes)
            .map_err(|error| session_error(SUM_OP, error))?
    };
    let published = IdxTensor::publish_dense_session_result(Vec::new(), &reduced)?;
    let scalar = match reduced.dtype() {
        tenferro::DType::F64 => {
            crate::AnyScalar::from_published(first_scalar::<f64>(&reduced)?, published)
        }
        tenferro::DType::F32 => {
            crate::AnyScalar::from_published(first_scalar::<f32>(&reduced)?, published)
        }
        tenferro::DType::C32 => crate::AnyScalar::from_published(
            first_scalar::<num_complex::Complex32>(&reduced)?,
            published,
        ),
        tenferro::DType::C64 => crate::AnyScalar::from_published(
            first_scalar::<num_complex::Complex64>(&reduced)?,
            published,
        ),
        other => {
            return Err(IdxTensorError::operation(
                SUM_OP,
                anyhow::anyhow!(
                    "the explicit-session route reduces floating-point dtypes, not {other:?}"
                ),
            ));
        }
    };
    Ok(scalar)
}

/// Permute a dense host tensor's axes on a caller-held explicit session.
///
/// The numerical counterpart of [`IdxTensor::permute`]: the compatibility entry point materializes an eager
/// transpose, which is numerical work rather than metadata, so an app that holds a region open needs this
/// route too. The permutation convention is the compatibility one - `perm[new_axis] = old_axis` - and the
/// result is the same materialized dense host value with the same permuted index list. An identity
/// permutation is returned unchanged, exactly as the compatibility route returns a clone, and performs no
/// session work.
///
/// # Errors
///
/// Returns a typed [`IdxTensorError`] for a permutation whose length does not match the rank, an axis out of
/// range or repeated - with the shared validator's messages - and, **for a nonidentity permutation**, under
/// the same conditions as [`contract_pair_on_session`] refuses an operand: an AD-tracked value, a
/// device-resident operand, a diagonal, structured or compact payload, a deferred storage error, or a
/// non-floating dtype. It also returns one when the session rejects the permutation or the
/// result cannot be published.
///
/// **An identity permutation never reaches those refusals**: like the compatibility route it returns the
/// tensor unchanged, whatever its representation or dtype, because it is metadata only. Execution - and
/// therefore the floating-dtype domain of this seam - applies to the nonidentity case.
///
/// # Examples
///
/// ```
/// use tensor4all_core::index::{DefaultIndex as Index, DynId};
/// use tensor4all_core::{permute_on_session, IdxTensor};
/// use tensor4all_tensorbackend::CpuExecutionContext;
/// use tensor4all_tensorbackend::CpuBackend;
///
/// let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
/// let i = Index::new_dyn(2);
/// let k = Index::new_dyn(3);
/// let tensor: IdxTensor =
///     IdxTensor::from_dense(vec![i.clone(), k.clone()], (1..=6).map(|v| v as f64).collect())?;
///
/// let transposed = context.with_concrete_session(|session| {
///     permute_on_session(session, &tensor, &[1, 0])
/// })??;
/// assert_eq!(transposed.indices()[0], k);
/// assert_eq!(transposed.indices()[1], i);
/// // Column-major with the axes swapped: row major in the old order.
/// assert_eq!(transposed.to_vec::<f64>()?, vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn permute_on_session(
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    tensor: &IdxTensor,
    perm: &[usize],
) -> Result<IdxTensor, IdxTensorError> {
    const PERMUTE_OP: &str = "permute_on_session";
    let rank = tensor.indices().len();
    // The shared validator, before any session work: one definition of the contract for both entry points.
    if let Err(message) = crate::defaults::idx_tensor::validate_permutation(rank, perm) {
        return Err(IdxTensorError::operation(
            PERMUTE_OP,
            anyhow::anyhow!(message),
        ));
    }
    if perm.iter().copied().eq(0..rank) {
        // Identity is metadata only: no session work, exactly as the compatibility route clones.
        return Ok(tensor.clone());
    }

    let operand = tensor.session_dense_operand(PERMUTE_OP)?;
    let input = read_operand(PERMUTE_OP, &operand)?;
    let input_ids: Vec<usize> = (0..rank).collect();
    // Output labels in the requested order: new axis `i` takes old axis `perm[i]`.
    let permuted = session
        .einsum_reads(&[input.as_read()], &[&input_ids], perm)
        .map_err(|error| session_error(PERMUTE_OP, error))?;

    let new_indices: Vec<crate::defaults::DynIndex> = perm
        .iter()
        .map(|&axis| tensor.indices()[axis].clone())
        .collect();
    IdxTensor::publish_dense_session_result_owned(new_indices, permuted)
}

/// Align a dense host tensor to a caller-supplied index order on a caller-held explicit session.
///
/// The numerical counterpart of [`IdxTensor::permute_indices`], which the app crates use to align operands
/// before a contraction. The index list must be a permutation of the tensor's own indices by full index
/// equality, exactly as the compatibility route requires; the permutation is derived with the same helper,
/// so the two routes refuse the same inputs with the same messages. Execution is
/// [`permute_on_session`]'s, so this route serves the same dense floating-dtype domain, and an identity
/// permutation is metadata only - it returns the same storage under the supplied index list, for any
/// representation, without touching the session.
///
/// # Errors
///
/// Returns a typed [`IdxTensorError`] when the index list is not a permutation of the tensor's indices (the
/// compatibility helper's reason, reported under this entry point's operation name), when a supplied index
/// carries a different dimension than the tensor's matching index (this route's own message), under the same
/// conditions as a nonidentity [`permute_on_session`] refuses an operand - whose errors keep that route's
/// operation name, because the execution is delegated - and when the session rejects the permutation or the
/// result cannot be published. A delegated storage error keeps its original source rather than being
/// re-labelled.
///
/// # Examples
///
/// ```
/// use tensor4all_core::index::{DefaultIndex as Index, DynId};
/// use tensor4all_core::{permute_indices_on_session, IdxTensor};
/// use tensor4all_tensorbackend::CpuExecutionContext;
/// use tensor4all_tensorbackend::CpuBackend;
///
/// let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
/// let i = Index::new_dyn(2);
/// let k = Index::new_dyn(3);
/// let tensor: IdxTensor =
///     IdxTensor::from_dense(vec![i.clone(), k.clone()], (1..=6).map(|v| v as f64).collect())?;
///
/// let aligned = context.with_concrete_session(|session| {
///     permute_indices_on_session(session, &tensor, &[k.clone(), i.clone()])
/// })??;
/// assert_eq!(aligned.indices()[0], k);
/// assert_eq!(aligned.to_vec::<f64>()?, vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn permute_indices_on_session(
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    tensor: &IdxTensor,
    new_indices: &[crate::defaults::DynIndex],
) -> Result<IdxTensor, IdxTensorError> {
    const OP: &str = "permute_indices_on_session";
    // The compatibility route's own permutation derivation, so invalid index lists are refused identically.
    let perm = crate::defaults::idx_tensor::compute_permutation_from_indices(
        tensor.indices(),
        new_indices,
    )
    .map_err(|error| IdxTensorError::operation(OP, anyhow::Error::new(error)))?;

    // Full index equality ignores the dimension, so a supplied list can carry a different shape than the
    // tensor's matching index. The compatibility route rejects that for a nonidentity order when it builds
    // the result, and this route refuses it before either branch rather than silently keeping the tensor's
    // own dimensions. For an identity order that is deliberately stricter than compatibility, which accepts
    // malformed dimension metadata there.
    for (position, supplied) in new_indices.iter().enumerate() {
        let expected = &tensor.indices()[perm[position]];
        if supplied.dim != expected.dim {
            return Err(IdxTensorError::operation(
                OP,
                anyhow::anyhow!(
                    "index {position} is supplied with dimension {} but the tensor's matching index has dimension {}",
                    supplied.dim,
                    expected.dim
                ),
            ));
        }
    }

    if perm.iter().copied().eq(0..perm.len()) {
        // Identity is metadata only: the same storage and eager cache under the supplied index list, for
        // any representation.
        return Ok(tensor.aligned_identity_metadata(new_indices));
    }

    permute_on_session(session, tensor, &perm)
}

/// Compute the squared Euclidean norm of a dense host tensor on a caller-held explicit session.
///
/// The dense compatibility entry point and this route share the same sum-of-squares reduction,
/// with scaled accumulation for extreme magnitudes. The operand is adapted and materialized on
/// the caller's session.
///
/// Note what that accumulator does and does not change here: this API squares the accumulated norm, so for a
/// tensor whose norm is representable but whose square is not - the `1e-200` scale - the returned value is
/// `0` in the compatibility route as well. [`norm_on_session`] finishes the accumulator directly and
/// preserves that representable norm. The
/// accumulator's benefit is that individually underflowing squares can still add up to a representable
/// result; it is not a promise about any single fixture.
///
/// # Errors
///
/// Returns [`IdxTensorError::NaNInput`] naming `norm_squared_on_session` when an element or the accumulated
/// result is NaN. Otherwise it returns a typed [`IdxTensorError`] for the representation and dtype refusals
/// the shared admission applies - a tracked value, a device-resident operand, a diagonal, structured or
/// compact payload, a deferred storage error, or a non-floating dtype; note that this is the admission's
/// refusal, not the compatibility route's `ScalarTypeMismatch`, and that the contraction route's
/// repeated-index and planning refusals do not apply here - and for a materialization, session-copy or
/// host-read failure while the operand is brought onto the caller's session.
///
/// **`f32` and `c32` operands are served here**, because this route returns a scalar: they are promoted into
/// the same `f64` accumulation the compatibility route uses for them.
///
/// # Examples
///
/// ```
/// use tensor4all_core::index::{DefaultIndex as Index, DynId};
/// use tensor4all_core::{norm_squared_on_session, IdxTensor};
/// use tensor4all_tensorbackend::CpuExecutionContext;
/// use tensor4all_tensorbackend::CpuBackend;
///
/// let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
/// let i = Index::new_dyn(2);
/// let tensor: IdxTensor = IdxTensor::from_dense(vec![i.clone()], vec![3.0_f64, 4.0])?;
///
/// let squared = context.with_concrete_session(|session| {
///     norm_squared_on_session(session, &tensor)
/// })??;
/// assert!((squared - 25.0).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn norm_squared_on_session(
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    tensor: &IdxTensor,
) -> Result<f64, IdxTensorError> {
    norm_on_session_impl::<true>(session, tensor)
}

fn norm_on_session_impl<const SQUARED: bool>(
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    tensor: &IdxTensor,
) -> Result<f64, IdxTensorError> {
    let op = if SQUARED {
        "norm_squared_on_session"
    } else {
        "norm_on_session"
    };
    let operand = tensor.session_dense_operand(op)?;
    let input = contiguous_input(op, session, &operand)?;
    let value = input.as_read();
    let reduced =
        match value.dtype() {
            // The compatibility route accumulates every accepted floating dtype in `f64`, so promoting here is
            // its behaviour rather than a widening of this route's own.
            tenferro::DType::F32 => {
                let values = value
                    .as_slice::<f32>()
                    .map_err(|error| IdxTensorError::operation(op, anyhow::Error::new(error)))?;
                crate::defaults::idx_tensor::lassq_norm::<SQUARED>(
                    values
                        .iter()
                        .map(|value| num_complex::Complex64::new(f64::from(*value), 0.0)),
                )
            }
            tenferro::DType::C32 => {
                let values = value
                    .as_slice::<num_complex::Complex32>()
                    .map_err(|error| IdxTensorError::operation(op, anyhow::Error::new(error)))?;
                crate::defaults::idx_tensor::lassq_norm::<SQUARED>(values.iter().map(|value| {
                    num_complex::Complex64::new(f64::from(value.re), f64::from(value.im))
                }))
            }
            tenferro::DType::F64 => {
                let values = value
                    .as_slice::<f64>()
                    .map_err(|error| IdxTensorError::operation(op, anyhow::Error::new(error)))?;
                crate::defaults::idx_tensor::lassq_norm::<SQUARED>(
                    values
                        .iter()
                        .map(|value| num_complex::Complex64::new(*value, 0.0)),
                )
            }
            tenferro::DType::C64 => {
                let values = value
                    .as_slice::<num_complex::Complex64>()
                    .map_err(|error| IdxTensorError::operation(op, anyhow::Error::new(error)))?;
                crate::defaults::idx_tensor::lassq_norm::<SQUARED>(values.iter().copied())
            }
            other => {
                return Err(IdxTensorError::operation(
                    op,
                    anyhow::anyhow!(
                    "the explicit-session route serves the dtypes this seam serves, not {other:?}"
                ),
                ));
            }
        };
    reduced.ok_or(IdxTensorError::NaNInput { operation: op })
}

/// Compute the Euclidean norm of a dense host tensor on a caller-held explicit session.
///
/// Uses the same reduction as [`norm_squared_on_session`] and [`IdxTensor::norm`],
/// with scaled accumulation for extreme magnitudes to preserve finite representable norms.
///
/// # Errors
///
/// Returns [`IdxTensorError::NaNInput`] when an element or the accumulated result is NaN, and
/// [`IdxTensorError::Operation`] for the representation and dtype refusals the shared admission applies (a
/// tracked value, a device-resident operand, a diagonal, structured or compact payload, a deferred storage
/// error, or a non-floating dtype) and for a materialization, session-copy or host-read failure. `f32` and
/// `c32` operands are **served** by this route, promoted into the same `f64` accumulation the compatibility
/// route uses.
/// Errors carry `norm_on_session` as their operation name.
///
/// # Examples
///
/// ```
/// use tensor4all_core::index::{DefaultIndex as Index, DynId};
/// use tensor4all_core::{norm_on_session, IdxTensor};
/// use tensor4all_tensorbackend::CpuExecutionContext;
/// use tensor4all_tensorbackend::CpuBackend;
///
/// let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
/// let i = Index::new_dyn(2);
/// let tensor: IdxTensor = IdxTensor::from_dense(vec![i.clone()], vec![3.0_f64, 4.0])?;
///
/// let norm = context.with_concrete_session(|session| norm_on_session(session, &tensor))??;
/// assert!((norm - 5.0).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn norm_on_session(
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    tensor: &IdxTensor,
) -> Result<f64, IdxTensorError> {
    norm_on_session_impl::<false>(session, tensor)
}

/// Read the dense column-major values of a host tensor under `new_indices` on a caller-held session.
///
/// The session counterpart of `permute_indices(new_indices)` followed by
/// [`IdxTensor::to_vec`]: the reorder and the readback run on `session`, so a
/// caller already inside a session reads an operand without entering the
/// process-global context or the eager runtime that owns the operand. Compact
/// host storage and untracked eager host values are both served; `new_indices`
/// must be a reordering of the tensor's indices with the same dimensions.
///
/// # Errors
///
/// Returns [`IdxTensorError::PayloadScalarTypeMismatch`] when the payload is not `T`
/// (classified exactly as [`IdxTensor::to_vec`] classifies it, so
/// [`IdxTensorError::is_payload_scalar_type_mismatch`] holds), and the refusals of
/// [`permute_indices_on_session`] for an invalid index list, a tracked, device-resident or
/// structured operand, a deferred storage error or a session failure.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{dense_values_on_session, DynIndex, IdxTensor};
/// use tensor4all_tensorbackend::{CpuBackend, CpuExecutionContext};
///
/// let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
/// let i = DynIndex::new_dyn(2);
/// let j = DynIndex::new_dyn(3);
/// let tensor = IdxTensor::from_dense(vec![i.clone(), j.clone()], vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])?;
/// let values = context.with_concrete_session(|session| {
///     dense_values_on_session::<f64>(session, &tensor, &[j.clone(), i.clone()])
/// })??;
/// // Column-major over `[j, i]`: the transpose of the `[i, j]` buffer.
/// assert_eq!(values, vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);
/// let mismatch = context.with_concrete_session(|session| {
///     dense_values_on_session::<f32>(session, &tensor, &[i.clone(), j.clone()])
/// })?;
/// assert!(mismatch.unwrap_err().is_payload_scalar_type_mismatch());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn dense_values_on_session<T: TensorScalar + Copy>(
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    tensor: &IdxTensor,
    new_indices: &[crate::defaults::DynIndex],
) -> Result<Vec<T>, IdxTensorError> {
    const OP: &str = "dense_values_on_session";
    let aligned = permute_indices_on_session(session, tensor, new_indices)?;
    let operand = aligned.session_dense_operand(OP)?;
    let input = contiguous_input(OP, session, &operand)?;
    input
        .as_read()
        .as_slice::<T>()
        .map(<[T]>::to_vec)
        .map_err(|source| {
            if matches!(
                source.kind(),
                tenferro_tensor::ErrorKind::Validation(
                    tenferro_tensor::ValidationKind::DTypeMismatch
                )
            ) {
                IdxTensorError::PayloadScalarTypeMismatch
            } else {
                IdxTensorError::operation(OP, anyhow::Error::new(source))
            }
        })
}

/// Return one dense operand as compact host storage.
///
/// This is the representation boundary the runtime-free indexed operations
/// use: once an operand is compact, selection, stacking, gathering and
/// permutation move host values without entering any runtime. An operand that
/// already is compact host storage is shared, not copied (#1883); an eager host
/// value is copied on the caller's session.
pub(crate) fn compact_on_session(
    op: &'static str,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    tensor: &IdxTensor,
) -> Result<IdxTensor, IdxTensorError> {
    match tensor.session_dense_operand(op)? {
        SessionDenseOperand::Storage(..) => Ok(tensor.clone()),
        operand @ SessionDenseOperand::Read(..) => {
            let value = materialize_on_session(op, session, operand)?;
            IdxTensor::publish_dense_session_result_owned(tensor.indices().to_vec(), value)
        }
    }
}

/// Whether a tensor stores a diagonal or structured payload instead of its dense values.
fn has_structured_payload(tensor: &IdxTensor) -> bool {
    tensor.has_compact_storage()
        || !tensor
            .axis_classes()
            .iter()
            .copied()
            .eq(0..tensor.indices().len())
}

/// Return an admitted tensor with a dense payload.
///
/// A dense tensor is shared. A diagonal or structured payload is expanded to its
/// logical values on the caller's session.
fn with_dense_payload_on_session(
    op: &'static str,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    tensor: &IdxTensor,
) -> Result<IdxTensor, IdxTensorError> {
    tensor.validate_session_payload_operand(op)?;
    if !has_structured_payload(tensor) {
        return Ok(tensor.clone());
    }
    let value = dense_logical_value_on_session(session, tensor, op)?;
    IdxTensor::publish_dense_session_result_owned(tensor.indices().to_vec(), value)
}

/// Extract compact host storage for one operand on the caller's session without entering any runtime.
fn compact_storage_on_session(
    op: &'static str,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    tensor: &IdxTensor,
) -> Result<Arc<tensor4all_tensorbackend::Storage>, IdxTensorError> {
    match tensor.session_dense_operand(op)? {
        SessionDenseOperand::Storage(storage, _) => Ok(storage),
        operand @ SessionDenseOperand::Read(_, _) => {
            let value = materialize_on_session(op, session, operand)?;
            let compact =
                IdxTensor::publish_dense_session_result_owned(tensor.indices().to_vec(), value)?;
            match compact.session_dense_operand(op)? {
                SessionDenseOperand::Storage(storage, _) => Ok(storage),
                SessionDenseOperand::Read(_, _) => Err(anyhow_error(
                    op,
                    anyhow::anyhow!("published dense session result was not compact host storage"),
                )),
            }
        }
    }
}

/// Contract a connected tensor network on a caller-held explicit session.
///
/// The runtime-free counterpart of [`contract_with_options`](crate::contract_with_options)
/// for the concrete (non-AD) frontend: validation, connectivity, retained-index
/// handling and the output index order come from the compatibility route's own
/// planner, while the numerical contraction runs on `session` and the result is
/// published as compact host storage. `f32`, `f64`, `c32` and `c64` operands are
/// served, and mixed operands use the common promoted dtype.
///
/// Structured and diagonal payloads contract through their compact storage and
/// preserve axis classes. An empty input, an unreachable retained index, a
/// disconnected network, repeated-index or non-floating operand, or tracked or
/// device-resident operand is refused with a typed [`IdxTensorError`].
///
/// # Errors
///
/// Returns [`IdxTensorError::Operation`] when the input is empty, when a
/// retained index does not appear in any operand, when the operands form
/// disconnected components, when an operand repeats an index, has a
/// non-floating dtype, is tracked or device-resident, when the session rejects
/// a materialization or the contraction, or when the result cannot be
/// published.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{contract_with_options_on_session, ContractionOptions, DynIndex, IdxTensor};
/// use tensor4all_tensorbackend::CpuExecutionContext;
/// use tensor4all_tensorbackend::CpuBackend;
///
/// let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
/// let i = DynIndex::new_dyn(2);
/// let j = DynIndex::new_dyn(2);
/// let batch = DynIndex::new_dyn(2);
/// let left = IdxTensor::from_dense(
///     vec![i.clone(), batch.clone()],
///     vec![1.0_f64, 2.0, 3.0, 4.0],
/// )?;
/// let right = IdxTensor::from_dense(
///     vec![i, j.clone()],
///     vec![1.0_f64, 0.0, 0.0, 1.0],
/// )?;
/// let result = context.with_concrete_session(|session| {
///     contract_with_options_on_session(
///         session,
///         &[&left, &right],
///         ContractionOptions::new().with_retain_indices(&[batch.clone()]),
///     )
/// })??;
/// assert_eq!(result.indices(), &[batch, j]);
/// // Column-major over `[batch, j]`: each `j` column holds the two batch values.
/// assert_eq!(result.dense_host_values::<f64>()?, vec![1.0, 3.0, 2.0, 4.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn contract_with_options_on_session(
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    tensors: &[&IdxTensor],
    options: crate::defaults::contract::ContractionOptions<'_>,
) -> Result<IdxTensor, IdxTensorError> {
    const OP: &str = "contract_with_options_on_session";
    let Some(plan) = crate::defaults::contract::session_contraction_plan(tensors, options)
        .map_err(|error| anyhow_error(OP, error))?
    else {
        let tensor = tensors.first().ok_or_else(|| {
            IdxTensorError::operation(OP, anyhow::anyhow!("No tensors to contract"))
        })?;
        tensor.validate_session_payload_operand(OP)?;
        return Ok((*tensor).clone());
    };

    if tensors.iter().any(|tensor| has_structured_payload(tensor)) {
        return IdxTensor::contract_structured_payloads_nary_on_session(
            session,
            tensors,
            plan.result_indices,
            plan.input_ids,
            plan.output_ids,
            &[],
            OP,
        );
    }

    // Adapt every operand before any session work, so a refusal on a later
    // operand cannot follow numerical work on an earlier one.
    let operands = tensors
        .iter()
        .map(|tensor| tensor.session_dense_operand(OP))
        .collect::<Result<Vec<_>, _>>()?;
    let inputs = operands
        .iter()
        .map(|operand| read_operand(OP, operand))
        .collect::<Result<Vec<_>, _>>()?;
    let input_ids = plan.input_ids.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let contracted = if inputs
        .windows(2)
        .all(|pair| pair[0].dtype() == pair[1].dtype())
    {
        let reads = inputs
            .iter()
            .map(NativeTensorReadInput::as_read)
            .collect::<Vec<_>>();
        session.einsum_reads(&reads, &input_ids, &plan.output_ids)
    } else {
        // Promotion runs in `Session::einsum`, on owned tensors.
        let values = inputs
            .into_iter()
            .map(|input| owned_input(OP, session, input))
            .collect::<Result<Vec<_>, _>>()?;
        let values = values.iter().collect::<Vec<_>>();
        session.einsum(&values, &input_ids, &plan.output_ids)
    }
    .map_err(|error| session_error(OP, error))?;
    IdxTensor::publish_dense_session_result_owned(plan.result_indices, contracted)
}

/// Select fixed coordinates of a dense host tensor on a caller-held explicit session.
///
/// The session counterpart of [`IdxTensor::select_indices`]: the selection is
/// the runtime-free host movement the compact route already uses. Compact host
/// storage is read in place; an eager host value is first copied to compact host
/// storage on `session`. All four floating dtypes are served, and the result is
/// compact host storage.
///
/// # Errors
///
/// Returns a typed [`IdxTensorError`] for the same malformed selections as the
/// compatibility route and for the representation/dtype refusals the session
/// admission applies (a tracked or device-resident operand, a structured or
/// diagonal payload, or a non-floating dtype).
///
/// # Examples
///
/// ```
/// use tensor4all_core::{select_indices_on_session, DynIndex, IdxTensor};
/// use tensor4all_tensorbackend::CpuExecutionContext;
/// use tensor4all_tensorbackend::CpuBackend;
///
/// let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
/// let i = DynIndex::new_dyn(2);
/// let j = DynIndex::new_dyn(3);
/// let tensor = IdxTensor::from_dense(
///     vec![i, j.clone()],
///     vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0],
/// )?;
/// let selected = context.with_concrete_session(|session| {
///     select_indices_on_session(session, &tensor, std::slice::from_ref(&j), &[1])
/// })??;
/// assert_eq!(selected.dense_host_values::<f64>()?, vec![3.0, 4.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn select_indices_on_session(
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    tensor: &IdxTensor,
    selected_indices: &[crate::defaults::DynIndex],
    positions: &[usize],
) -> Result<IdxTensor, IdxTensorError> {
    const OP: &str = "select_indices_on_session";
    let compact = compact_on_session(OP, session, tensor)?;
    compact.select_indices(selected_indices, positions)
}

/// Stack dense host tensors along a newly inserted index on a caller-held explicit session.
///
/// The session counterpart of [`IdxTensor::stack_along_new_index`]: the
/// runtime-free host stacking route concatenates the operands. Compact host
/// storage is read in place; an eager host value is first copied to compact host
/// storage on `session`. All four floating dtypes are served.
///
/// # Errors
///
/// Returns a typed [`IdxTensorError`] for the same malformed inputs as the
/// compatibility route (no tensors, a mismatched new-index dimension, differing
/// index orders or dimensions, an invalid insertion axis) and for the
/// representation/dtype refusals the session admission applies.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{stack_along_new_index_on_session, DynIndex, IdxTensor};
/// use tensor4all_tensorbackend::CpuExecutionContext;
/// use tensor4all_tensorbackend::CpuBackend;
///
/// let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
/// let i = DynIndex::new_dyn(2);
/// let batch = DynIndex::new_dyn(2);
/// let left = IdxTensor::from_dense(vec![i.clone()], vec![1.0_f64, 2.0])?;
/// let right = IdxTensor::from_dense(vec![i], vec![3.0_f64, 4.0])?;
/// let stacked = context.with_concrete_session(|session| {
///     stack_along_new_index_on_session(session, &[&left, &right], batch, -1)
/// })??;
/// assert_eq!(stacked.dense_host_values::<f64>()?, vec![1.0, 2.0, 3.0, 4.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn stack_along_new_index_on_session(
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    tensors: &[&IdxTensor],
    new_index: crate::defaults::DynIndex,
    axis: isize,
) -> Result<IdxTensor, IdxTensorError> {
    const OP: &str = "stack_along_new_index_on_session";
    let compact = tensors
        .iter()
        .map(|tensor| compact_on_session(OP, session, tensor))
        .collect::<Result<Vec<_>, _>>()?;
    let refs = compact.iter().collect::<Vec<_>>();
    IdxTensor::stack_along_new_index(&refs, new_index, axis)
}

/// Gather positions along one index on a caller-held explicit session.
///
/// The session counterpart of [`IdxTensor::index_select`]: the gather runs on the
/// host payload and enters no runtime. Compact host storage is read in place; an
/// eager host value is first copied to compact host storage on `session`, and a
/// diagonal or structured payload is expanded there. All four floating dtypes are
/// served, and the result is dense.
///
/// # Errors
///
/// Returns a typed [`IdxTensorError`] when the target dimension does not match
/// the position count, the source index is absent, a position is out of range,
/// or the session admission refuses the operand.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{index_select_on_session, DynIndex, IdxTensor};
/// use tensor4all_tensorbackend::CpuExecutionContext;
/// use tensor4all_tensorbackend::CpuBackend;
///
/// let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
/// let source = DynIndex::new_dyn(3);
/// let target = DynIndex::new_dyn(2);
/// let tensor = IdxTensor::from_dense(vec![source.clone()], vec![10.0_f64, 20.0, 30.0])?;
/// let gathered = context.with_concrete_session(|session| {
///     index_select_on_session(session, &tensor, &source, target, &[2, 0])
/// })??;
/// assert_eq!(gathered.dense_host_values::<f64>()?, vec![30.0, 10.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn index_select_on_session(
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    tensor: &IdxTensor,
    source_index: &crate::defaults::DynIndex,
    target_index: crate::defaults::DynIndex,
    positions: &[usize],
) -> Result<IdxTensor, IdxTensorError> {
    const OP: &str = "index_select_on_session";
    if target_index.dim() != positions.len() {
        return Err(IdxTensorError::operation(
            OP,
            anyhow::anyhow!(
                "index_select: target index dim {} does not match position count {}",
                target_index.dim(),
                positions.len()
            ),
        ));
    }
    let axis = tensor
        .indices()
        .iter()
        .position(|index| index == source_index)
        .ok_or_else(|| {
            IdxTensorError::operation(
                OP,
                anyhow::anyhow!("index_select: source index is not present"),
            )
        })?;
    let source_dim = tensor.indices()[axis].dim();
    for &position in positions {
        if position >= source_dim {
            return Err(IdxTensorError::operation(
                OP,
                anyhow::anyhow!(
                    "index_select: position {position} is out of range for source dim {source_dim}"
                ),
            ));
        }
    }
    let dense = with_dense_payload_on_session(OP, session, tensor)?;
    let compact = compact_on_session(OP, session, &dense)?;
    compact.gather_dense_host(axis, positions, target_index)
}

/// Scale a dense host tensor by a scalar on a caller-held explicit session.
///
/// The runtime-free counterpart of [`IdxTensor::scale`]: the operand is brought
/// onto compact host storage through `session` and multiplied by `scalar` using
/// the same dtype promotion rule (`f32`/`f64`/`Complex32`/`Complex64` preserve
/// payload width and promote to complex only when `scalar` is complex). Neither
/// the process-global context nor an ambient eager runtime is entered.
///
/// # Errors
///
/// Returns a typed [`IdxTensorError`] when `scalar` tracks gradients, when
/// `tensor` is refused by session admission (tracked, device-resident,
/// diagonal/structured, non-floating dtype, or deferred storage error), or when
/// compact storage access or publication fails.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{scale_on_session, AnyScalar, DynIndex, IdxTensor};
/// use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
///
/// let i = DynIndex::new_dyn(3);
/// let tensor = IdxTensor::from_dense(vec![i], vec![1.0_f64, -2.0, 3.0])?;
/// let mut backend = CpuBackend::with_threads(1)?;
/// let mut session = Session::new(backend.engine_mut());
/// let scaled = scale_on_session(&mut session, &tensor, AnyScalar::new_real(2.5))?;
/// assert_eq!(scaled.dense_host_values::<f64>()?, vec![2.5, -5.0, 7.5]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn scale_on_session(
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    tensor: &IdxTensor,
    scalar: crate::AnyScalar,
) -> Result<IdxTensor, IdxTensorError> {
    const OP: &str = "scale_on_session";
    if scalar.tracks_grad() {
        return Err(IdxTensorError::operation(
            OP,
            anyhow::anyhow!(
                "scale_on_session does not support gradient-tracked scalars; detach the scalar first"
            ),
        ));
    }
    let storage = compact_storage_on_session(OP, session, tensor)?;
    let scaled = storage.scale(&scalar.to_backend_scalar());
    IdxTensor::from_storage(tensor.indices().to_vec(), Arc::new(scaled))
}

/// Compute `a * lhs + b * rhs` for dense host tensors on a caller-held explicit session.
///
/// The runtime-free counterpart of [`IdxTensor::axpby`]: `rhs` is aligned to
/// `lhs`'s index order via [`permute_indices_on_session`], both operands are
/// published as compact host storage on `session`, and the linear combination
/// uses the shared host promotion rule (`f32 < f64`, `Complex32 < Complex64`,
/// real `<` complex; scalars add complexity without widening payload width).
///
/// # Errors
///
/// Returns a typed [`IdxTensorError`] when `a` or `b` tracks gradients, when
/// `lhs` and `rhs` do not carry the same index set and matching dimensions,
/// when either operand is refused by session admission (tracked,
/// device-resident, diagonal/structured, non-floating dtype, or deferred
/// storage error), or when host combination or publication fails.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{axpby_on_session, AnyScalar, DynIndex, IdxTensor};
/// use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
///
/// let i = DynIndex::new_dyn(2);
/// let j = DynIndex::new_dyn(2);
/// let lhs = IdxTensor::from_dense(vec![i.clone(), j.clone()], vec![1.0_f64, 2.0, 3.0, 4.0])?;
/// // Reversed axis order on rhs: transposed in column-major layout.
/// let rhs = IdxTensor::from_dense(vec![j, i], vec![10.0_f64, 30.0, 20.0, 40.0])?;
/// let mut backend = CpuBackend::with_threads(1)?;
/// let mut session = Session::new(backend.engine_mut());
/// let out = axpby_on_session(
///     &mut session,
///     &lhs,
///     AnyScalar::new_real(2.0),
///     &rhs,
///     AnyScalar::new_real(-0.5),
/// )?;
/// assert_eq!(out.dense_host_values::<f64>()?, vec![-3.0, -6.0, -9.0, -12.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn axpby_on_session(
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    lhs: &IdxTensor,
    a: crate::AnyScalar,
    rhs: &IdxTensor,
    b: crate::AnyScalar,
) -> Result<IdxTensor, IdxTensorError> {
    const OP: &str = "axpby_on_session";
    if a.tracks_grad() || b.tracks_grad() {
        return Err(IdxTensorError::operation(
            OP,
            anyhow::anyhow!(
                "axpby_on_session does not support gradient-tracked scalars; detach the scalars first"
            ),
        ));
    }
    let rhs_aligned = permute_indices_on_session(session, rhs, lhs.indices())?;
    let lhs_storage = compact_storage_on_session(OP, session, lhs)?;
    let rhs_storage = compact_storage_on_session(OP, session, &rhs_aligned)?;
    let combined = lhs_storage
        .axpby(
            &a.to_backend_scalar(),
            rhs_storage.as_ref(),
            &b.to_backend_scalar(),
        )
        .map_err(|error| anyhow_error(OP, anyhow::anyhow!("storage axpby failed: {error}")))?;
    IdxTensor::from_storage(lhs.indices().to_vec(), Arc::new(combined))
}

/// Build a structured Kronecker-delta identity tensor on `(inputs, outputs)`
/// without entering the process-global execution backend or allocating dense
/// `side_dim^2` storage.
///
/// When `complex` is `true`, the payload is `Complex64` ones; otherwise `f64`
/// ones.
///
/// # Errors
///
/// Returns [`IdxTensorError`] when `inputs` and `outputs` have different
/// lengths or mismatched dimensions, when the payload size overflows `usize`,
/// or when structured storage construction fails.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{structured_identity_tensor, DynIndex};
/// use tensor4all_tensorbackend::StorageKind;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let (i, o) = (DynIndex::new_dyn(3), DynIndex::new_dyn(3));
/// let id = structured_identity_tensor(&[i], &[o], false)?;
/// assert_ne!(id.storage_kind(), StorageKind::Dense);
/// # Ok(())
/// # }
/// ```
pub fn structured_identity_tensor(
    inputs: &[crate::DynIndex],
    outputs: &[crate::DynIndex],
    complex: bool,
) -> Result<IdxTensor, IdxTensorError> {
    const OP: &str = "structured_identity_tensor";
    if inputs.len() != outputs.len() {
        return Err(IdxTensorError::operation(
            OP,
            anyhow::anyhow!(
                "mismatched input ({}) and output ({}) index counts",
                inputs.len(),
                outputs.len()
            ),
        ));
    }
    let mut payload_dims = Vec::with_capacity(inputs.len());
    let mut strides = Vec::with_capacity(inputs.len());
    let mut side_dim = 1usize;
    for (i, o) in inputs.iter().zip(outputs.iter()) {
        if i.dim() != o.dim() {
            return Err(IdxTensorError::operation(
                OP,
                anyhow::anyhow!("index dimension mismatch ({} vs {})", i.dim(), o.dim()),
            ));
        }
        strides.push(isize::try_from(side_dim).map_err(|_| {
            IdxTensorError::operation(OP, anyhow::anyhow!("structured stride overflow"))
        })?);
        payload_dims.push(i.dim());
        side_dim = side_dim.checked_mul(i.dim()).ok_or_else(|| {
            IdxTensorError::operation(OP, anyhow::anyhow!("structured dimension overflow"))
        })?;
    }
    let mut indices = Vec::with_capacity(inputs.len() + outputs.len());
    indices.extend(inputs.iter().cloned());
    indices.extend(outputs.iter().cloned());
    let mut axis_classes = Vec::with_capacity(indices.len());
    axis_classes.extend(0..inputs.len());
    axis_classes.extend(0..outputs.len());
    let storage = if complex {
        tensor4all_tensorbackend::Storage::new_structured(
            vec![num_complex::Complex64::new(1.0, 0.0); side_dim],
            payload_dims,
            strides,
            axis_classes,
        )
    } else {
        tensor4all_tensorbackend::Storage::new_structured(
            vec![1.0_f64; side_dim],
            payload_dims,
            strides,
            axis_classes,
        )
    }
    .map_err(|err| IdxTensorError::operation(OP, err))?;
    IdxTensor::from_storage(indices, Arc::new(storage))
}

/// Combine two all-ones structured identity/bridge or dimension-one tensors
/// into a single structured tensor without densifying or entering the
/// process-global execution backend.
///
/// # Errors
///
/// Returns [`IdxTensorError`] when reading structured metadata fails, when any
/// payload entry of `lhs` or `rhs` is not equal to `1`, when the combined
/// payload size overflows `usize`, or when structured storage construction
/// fails.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{structured_identity_tensor, structured_outer_product_ones, DynIndex};
/// use tensor4all_tensorbackend::StorageKind;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let (a, b) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
/// let (c, d) = (DynIndex::new_dyn(3), DynIndex::new_dyn(3));
/// let id1 = structured_identity_tensor(&[a], &[b], false)?;
/// let id2 = structured_identity_tensor(&[c], &[d], false)?;
/// let prod = structured_outer_product_ones(&id1, &id2)?;
/// assert_ne!(prod.storage_kind(), StorageKind::Dense);
/// # Ok(())
/// # }
/// ```
pub fn structured_outer_product_ones(
    lhs: &IdxTensor,
    rhs: &IdxTensor,
) -> Result<IdxTensor, IdxTensorError> {
    const OP: &str = "structured_outer_product_ones";
    let check_all_ones = |tensor: &IdxTensor, side: &str| -> Result<(), IdxTensorError> {
        let storage = tensor.existing_compact_storage().ok_or_else(|| {
            IdxTensorError::operation(
                OP,
                anyhow::anyhow!("{side} operand must hold compact host storage"),
            )
        })?;
        if !super::idx_tensor::payload_is_all_ones(storage.as_ref()) {
            return Err(IdxTensorError::operation(
                OP,
                anyhow::anyhow!("{side} operand payload must be all ones"),
            ));
        }
        Ok(())
    };
    check_all_ones(lhs, "lhs")?;
    check_all_ones(rhs, "rhs")?;
    let lhs_inds = lhs.indices().to_vec();
    let rhs_inds = rhs.indices().to_vec();
    let (lhs_dims, lhs_classes) =
        if lhs.storage_kind() != tensor4all_tensorbackend::StorageKind::Dense {
            let s = lhs.existing_compact_storage().ok_or_else(|| {
                IdxTensorError::operation(
                    OP,
                    anyhow::anyhow!("lhs operand must hold compact host storage"),
                )
            })?;
            (s.payload_dims().to_vec(), s.axis_classes().to_vec())
        } else {
            let dims: Vec<usize> = lhs_inds.iter().map(IndexLike::dim).collect();
            let classes: Vec<usize> = (0..dims.len()).collect();
            (dims, classes)
        };
    let (rhs_dims, rhs_classes) =
        if rhs.storage_kind() != tensor4all_tensorbackend::StorageKind::Dense {
            let s = rhs.existing_compact_storage().ok_or_else(|| {
                IdxTensorError::operation(
                    OP,
                    anyhow::anyhow!("rhs operand must hold compact host storage"),
                )
            })?;
            (s.payload_dims().to_vec(), s.axis_classes().to_vec())
        } else {
            let dims: Vec<usize> = rhs_inds.iter().map(IndexLike::dim).collect();
            let classes: Vec<usize> = (0..dims.len()).collect();
            (dims, classes)
        };
    let offset = lhs_dims.len();
    let mut payload_dims = lhs_dims;
    payload_dims.extend(rhs_dims);
    let mut strides = Vec::with_capacity(payload_dims.len());
    let mut total = 1usize;
    for &d in &payload_dims {
        strides.push(isize::try_from(total).map_err(|_| {
            IdxTensorError::operation(OP, anyhow::anyhow!("structured stride overflow"))
        })?);
        total = total.checked_mul(d).ok_or_else(|| {
            IdxTensorError::operation(OP, anyhow::anyhow!("structured payload size overflow"))
        })?;
    }
    let mut axis_classes = lhs_classes;
    axis_classes.extend(rhs_classes.into_iter().map(|c| c + offset));
    let mut indices = Vec::with_capacity(lhs_inds.len() + rhs_inds.len());
    indices.extend(lhs_inds);
    indices.extend(rhs_inds);
    let complex = lhs.is_complex() || rhs.is_complex();
    let storage = if complex {
        tensor4all_tensorbackend::Storage::new_structured(
            vec![num_complex::Complex64::new(1.0, 0.0); total],
            payload_dims,
            strides,
            axis_classes,
        )
    } else {
        tensor4all_tensorbackend::Storage::new_structured(
            vec![1.0_f64; total],
            payload_dims,
            strides,
            axis_classes,
        )
    }
    .map_err(|err| IdxTensorError::operation(OP, err))?;
    IdxTensor::from_storage(indices, Arc::new(storage))
}

/// Elementwise complex conjugate of a dense host tensor on a caller-held explicit session.
///
/// The runtime-free counterpart of [`IdxTensor::conj`]: conjugates the payload
/// on `session`, maps indices through [`IndexLike::conj`], and publishes dense
/// host storage without entering the process-global backend.
///
/// # Errors
///
/// Returns a typed [`IdxTensorError`] when `tensor` is refused by session
/// admission (tracked, device-resident, diagonal/structured, non-floating
/// dtype, or deferred storage error), when `session.conj` fails, or when
/// publishing the dense result fails.
///
/// # Examples
///
/// ```
/// use num_complex::Complex64;
/// use tensor4all_core::{conj_on_session, DynIndex, IdxTensor};
/// use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
///
/// let i = DynIndex::new_dyn(2);
/// let tensor = IdxTensor::from_dense(
///     vec![i],
///     vec![Complex64::new(1.0, 2.0), Complex64::new(-3.0, -4.0)],
/// )?;
/// let mut backend = CpuBackend::with_threads(1)?;
/// let mut session = Session::new(backend.engine_mut());
/// let conj = conj_on_session(&mut session, &tensor)?;
/// assert_eq!(
///     conj.dense_host_values::<Complex64>()?,
///     vec![Complex64::new(1.0, -2.0), Complex64::new(-3.0, 4.0)]
/// );
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn conj_on_session(
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    tensor: &IdxTensor,
) -> Result<IdxTensor, IdxTensorError> {
    const OP: &str = "conj_on_session";
    let operand = tensor.session_dense_operand(OP)?;
    let input = read_operand(OP, &operand)?;
    let conjugated = session
        .engine()
        .conj_read(input.as_read())
        .map_err(|error| session_error(OP, error))?;
    let new_indices = tensor.indices().iter().map(IndexLike::conj).collect();
    IdxTensor::publish_dense_session_result_owned(new_indices, conjugated)
}

/// Fuse multiple indices into one replacement index on a caller-held explicit session.
///
/// The runtime-free counterpart of [`IdxTensor::fuse_indices`]: validates the
/// fused index set and product dimension, expands structured host payloads on
/// `session` when needed, permutes the fused axes, reshapes, and publishes
/// dense host storage without entering the process-global backend.
///
/// # Errors
///
/// Returns a typed [`IdxTensorError`] when `old_indices` is empty, repeats an
/// index, names an index absent from `tensor` or with a mismatched dimension,
/// when the fused dimension product differs from `new_index.dim()`, when the
/// resulting index list contains duplicates, when `tensor` is tracked,
/// device-resident, deferred, or has an unsupported dtype, or when expansion,
/// permutation, reshape, or publication fails. Diagonal, structured, and
/// compact host payloads are expanded on `session` before reshaping.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{fuse_indices_on_session, DynIndex, IdxTensor, LinearizationOrder};
/// use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
///
/// let i = DynIndex::new_dyn(2);
/// let j = DynIndex::new_dyn(2);
/// let fused_idx = DynIndex::new_dyn(4);
/// let tensor = IdxTensor::from_dense(vec![i.clone(), j.clone()], vec![1.0_f64, 2.0, 3.0, 4.0])?;
/// let mut backend = CpuBackend::with_threads(1)?;
/// let mut session = Session::new(backend.engine_mut());
/// let fused = fuse_indices_on_session(
///     &mut session,
///     &tensor,
///     &[i, j],
///     fused_idx.clone(),
///     LinearizationOrder::ColumnMajor,
/// )?;
/// assert_eq!(fused.indices(), &[fused_idx]);
/// assert_eq!(fused.dense_host_values::<f64>()?, vec![1.0, 2.0, 3.0, 4.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn fuse_indices_on_session(
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    tensor: &IdxTensor,
    old_indices: &[crate::defaults::DynIndex],
    new_index: crate::defaults::DynIndex,
    order: crate::LinearizationOrder,
) -> Result<IdxTensor, IdxTensorError> {
    const OP: &str = "fuse_indices_on_session";
    if old_indices.is_empty() {
        return Err(IdxTensorError::operation(
            OP,
            anyhow::anyhow!("fuse_indices requires at least one index to fuse"),
        ));
    }

    let old_dims = tensor.dims();
    let mut seen_indices = rustc_hash::FxHashSet::default();
    let mut old_axes = Vec::with_capacity(old_indices.len());
    for old_index in old_indices {
        if !seen_indices.insert(old_index) {
            return Err(IdxTensorError::operation(
                OP,
                anyhow::anyhow!("duplicate index in old_indices"),
            ));
        }
        let axis = tensor
            .indices()
            .iter()
            .position(|idx| idx == old_index)
            .ok_or_else(|| {
                IdxTensorError::operation(
                    OP,
                    anyhow::anyhow!("index {:?} not found in tensor", old_index),
                )
            })?;
        if old_index.dim() != old_dims[axis] {
            return Err(IdxTensorError::operation(
                OP,
                anyhow::anyhow!("old index dimension does not match tensor axis dimension"),
            ));
        }
        old_axes.push(axis);
    }

    let fused_product = old_axes.iter().try_fold(1usize, |acc, &axis| {
        acc.checked_mul(old_dims[axis]).ok_or_else(|| {
            IdxTensorError::operation(
                OP,
                anyhow::anyhow!("fused index dimension overflowed usize"),
            )
        })
    })?;
    if fused_product != new_index.dim() {
        return Err(IdxTensorError::operation(
            OP,
            anyhow::anyhow!(
                "product of old index dimensions must match the replacement index dimension"
            ),
        ));
    }

    let insertion_axis = old_axes.iter().copied().min().ok_or_else(|| {
        IdxTensorError::operation(
            OP,
            anyhow::anyhow!("fuse_indices requires at least one index to fuse"),
        )
    })?;
    let old_axis_set: rustc_hash::FxHashSet<usize> = old_axes.iter().copied().collect();

    let mut result_indices = Vec::with_capacity(tensor.indices().len() - old_indices.len() + 1);
    let mut new_dims = Vec::with_capacity(old_dims.len() - old_indices.len() + 1);
    for (axis, (index, dim)) in tensor
        .indices()
        .iter()
        .zip(old_dims.iter().copied())
        .enumerate()
    {
        if axis == insertion_axis {
            result_indices.push(new_index.clone());
            new_dims.push(new_index.dim());
        }
        if !old_axis_set.contains(&axis) {
            result_indices.push(index.clone());
            new_dims.push(dim);
        }
    }

    let mut result_seen = rustc_hash::FxHashSet::default();
    for index in &result_indices {
        if !result_seen.insert(index) {
            return Err(IdxTensorError::operation(
                OP,
                anyhow::anyhow!("fuse_indices result would contain duplicate index"),
            ));
        }
    }

    // Validate admission before the session expands or adapts any payload.
    tensor.validate_session_payload_operand(OP)?;

    let mut grouped_axes = old_axes;
    if matches!(order, crate::LinearizationOrder::RowMajor) {
        grouped_axes.reverse();
    }
    let mut perm = Vec::with_capacity(tensor.indices().len());
    perm.extend((0..insertion_axis).filter(|axis| !old_axis_set.contains(axis)));
    perm.extend(grouped_axes);
    perm.extend(
        ((insertion_axis + 1)..tensor.indices().len()).filter(|axis| !old_axis_set.contains(axis)),
    );

    let value = dense_logical_value_on_session(session, tensor, OP)?;
    let packed = session
        .permute(&value, &perm)
        .map_err(|error| session_error(OP, error))?;
    let reshaped = session
        .reshape(&packed, &new_dims)
        .map_err(|error| session_error(OP, error))?;
    IdxTensor::publish_dense_session_result_owned(result_indices, reshaped)
}

/// Return an admitted tensor's dense logical value on the caller's session.
fn dense_logical_value_on_session(
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    tensor: &IdxTensor,
    operation: &'static str,
) -> Result<NativeTensor, IdxTensorError> {
    let axis_classes = tensor.axis_classes();
    if !has_structured_payload(tensor) {
        let operand = tensor.session_dense_operand(operation)?;
        return materialize_on_session(operation, session, operand);
    }

    let mut value = tensor.session_compact_payload_on_session(session, operation)?;
    let class_count = axis_classes
        .iter()
        .copied()
        .max()
        .map_or(0, |class| class + 1);
    let mut class_positions = vec![None; class_count];
    for (logical_axis, &class) in axis_classes.iter().enumerate() {
        if let Some(source_axis) = class_positions[class] {
            value = session
                .engine()
                .embed_diagonal_read(TensorRead::from_tensor(&value), source_axis, logical_axis)
                .map_err(|error| session_error(operation, error))?;
            for position in class_positions.iter_mut().flatten() {
                if *position >= logical_axis {
                    *position += 1;
                }
            }
            class_positions[class] = Some(logical_axis);
        } else {
            class_positions[class] = Some(logical_axis);
        }
    }
    Ok(value)
}

/// Borrow one operand as a session read.
///
/// Contiguous host storage and eager host values are read in place. Only host
/// storage with other strides is copied, into a contiguous temporary (#1883).
fn read_operand<'a>(
    op: &'static str,
    operand: &'a SessionDenseOperand<'a>,
) -> Result<NativeTensorReadInput<'a>, IdxTensorError> {
    match operand {
        SessionDenseOperand::Storage(storage, dims) => {
            let input = storage_payload_native_read_input(storage)
                .map_err(|error| anyhow_error(op, anyhow::Error::new(error)))?;
            if input.shape() != dims.as_slice() {
                return Err(anyhow_error(
                    op,
                    anyhow::anyhow!(
                        "dense payload shape {:?} does not match tensor dimensions {dims:?}",
                        input.shape()
                    ),
                ));
            }
            Ok(input)
        }
        SessionDenseOperand::Read(read, _) => Ok(NativeTensorReadInput::Borrowed((**read).clone())),
    }
}

/// Borrow one operand as a session read, conjugated when `conj` is set.
///
/// Conjugation allocates for a complex operand only: a real one is its own
/// conjugate and stays borrowed.
fn read_operand_conj<'a>(
    op: &'static str,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    operand: &'a SessionDenseOperand<'a>,
    conj: bool,
) -> Result<NativeTensorReadInput<'a>, IdxTensorError> {
    let input = read_operand(op, operand)?;
    if !conj || matches!(input.dtype(), DType::F32 | DType::F64) {
        return Ok(input);
    }
    session
        .engine()
        .conj_read(input.as_read())
        .map(NativeTensorReadInput::Owned)
        .map_err(|error| session_error(op, error))
}

/// Contract two operands, promoting them to their common dtype when they differ.
fn contract_operands(
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    lhs: NativeTensorReadInput<'_>,
    lhs_axes: &[usize],
    rhs: NativeTensorReadInput<'_>,
    rhs_axes: &[usize],
) -> Result<NativeTensor, IdxTensorError> {
    if lhs.dtype() == rhs.dtype() {
        session.contraction_reads(lhs.as_read(), lhs_axes, rhs.as_read(), rhs_axes)
    } else {
        // Promotion runs in `Session::contraction`, on owned tensors.
        let lhs = owned_input(OP, session, lhs)?;
        let rhs = owned_input(OP, session, rhs)?;
        session.contraction(&lhs, lhs_axes, &rhs, rhs_axes)
    }
    .map_err(|error| session_error(OP, error))
}

/// Borrow one operand as a session read that has a contiguous host slice.
///
/// Only an eager host value with other strides is copied, on the session.
fn contiguous_input<'a>(
    op: &'static str,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    operand: &'a SessionDenseOperand<'a>,
) -> Result<NativeTensorReadInput<'a>, IdxTensorError> {
    let input = read_operand(op, operand)?;
    let read = input.as_read();
    let contiguous = match read.dtype() {
        DType::F32 => read.as_slice::<f32>().is_ok(),
        DType::F64 => read.as_slice::<f64>().is_ok(),
        DType::C32 => read.as_slice::<num_complex::Complex32>().is_ok(),
        DType::C64 => read.as_slice::<num_complex::Complex64>().is_ok(),
        _ => false,
    };
    drop(read);
    if contiguous {
        return Ok(input);
    }
    owned_input(op, session, input).map(NativeTensorReadInput::Owned)
}

/// Turn a session read into an owned tensor (copying a borrowed one on the session).
fn owned_input(
    op: &'static str,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    input: NativeTensorReadInput<'_>,
) -> Result<NativeTensor, IdxTensorError> {
    match input {
        NativeTensorReadInput::Owned(tensor) => Ok(tensor),
        NativeTensorReadInput::Borrowed(read) => {
            let ids: Vec<usize> = (0..read.shape().len()).collect();
            session
                .einsum_reads(&[read], &[&ids], &ids)
                .map_err(|error| session_error(op, error))
        }
    }
}

/// Materialize one operand as an owned concrete host value of the caller's session.
///
/// Host storage is converted by the existing bridge, which does not enter a runtime; an untracked eager
/// host value is read through its borrowed representation and copied by the session itself.
fn materialize_on_session(
    op: &'static str,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    operand: SessionDenseOperand<'_>,
) -> Result<tenferro::Tensor, IdxTensorError> {
    match operand {
        SessionDenseOperand::Storage(storage, dims) => {
            tensor4all_tensorbackend::storage_to_native_tensor(&storage, &dims)
                .map_err(|error| anyhow_error(op, anyhow::Error::new(error)))
        }
        SessionDenseOperand::Read(read, rank) => {
            let ids: Vec<usize> = (0..rank).collect();
            session
                .einsum_reads(&[*read], &[&ids], &ids)
                .map_err(|error| session_error(op, error))
        }
    }
}

/// Map a session-side failure into this crate's error, named by its own operation.
fn session_error<E: Into<Box<dyn std::error::Error + Send + Sync>>>(
    op: &'static str,
    error: E,
) -> IdxTensorError {
    IdxTensorError::Operation {
        operation: op,
        source: Arc::from(error.into()),
    }
}

/// Map a planning-side failure into this crate's error, named by its own operation.
fn anyhow_error(op: &'static str, error: anyhow::Error) -> IdxTensorError {
    IdxTensorError::Operation {
        operation: op,
        source: Arc::from(error.into_boxed_dyn_error()),
    }
}
