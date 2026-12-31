//! Simultaneous n-way Hadamard products.

use tensor4all_core::IdxTensor;
use tensor4all_treetn::TreeTN;

use crate::{product_error_check, TreeAciProductErrorCheck};
use crate::{
    tree_elementwise_batched, Result, TreeAciNode, TreeAciOptions, TreeAciResult, TreeAciScalar,
};

/// Approximates the simultaneous pointwise product of every input TreeTN.
///
/// Unlike repeated pairwise multiplication, this performs one ACI run and
/// therefore avoids constructing intermediate products with avoidable ranks.
/// Inputs follow the topology, physical-index, and quantization rules of
/// [`tree_elementwise_batched`].
///
/// # Arguments
///
/// * `inputs` - Nonempty, topology-compatible native TreeTNs.
/// * `options` - Sweep, guard, rank, traversal, and allocation controls.
///
/// # Returns
///
/// The simultaneous product and its convergence diagnostics.
///
/// # Errors
///
/// Returns the same [`crate::TreeAciError`] variants as
/// [`tree_elementwise_batched`], except that the built-in product callback
/// cannot produce [`crate::TreeAciError::Callback`].
///
/// # Panics
///
/// This function does not intentionally panic.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_treeaci::{hadamard_many, TreeAciOptions};
/// use tensor4all_treetn::TreeTN;
///
/// let site = DynIndex::new_dyn(2);
/// let a = TreeTN::from_tensors(
///     vec![IdxTensor::from_dense(vec![site.clone()], vec![2.0_f64, 3.0])?],
///     vec![0usize],
/// )?;
/// let b = TreeTN::from_tensors(
///     vec![IdxTensor::from_dense(vec![site], vec![5.0_f64, 7.0])?],
///     vec![0usize],
/// )?;
/// let result = hadamard_many::<f64, _>(&[a, b], &TreeAciOptions::default())?;
/// assert_eq!(result.tree.to_dense()?.to_vec::<f64>()?, vec![10.0, 21.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn hadamard_many<T, V>(
    inputs: &[TreeTN<IdxTensor, V>],
    options: &TreeAciOptions<V>,
) -> Result<TreeAciResult<V>>
where
    T: TreeAciScalar,
    V: TreeAciNode,
{
    tree_elementwise_batched(
        |batch, output| {
            for (value, point_inputs) in output
                .iter_mut()
                .zip(batch.as_col_major_slice().chunks_exact(batch.n_inputs()))
            {
                *value = point_inputs.iter().copied().fold(
                    <T as tensor4all_core::Scalar>::from_f64(1.0),
                    |product, input| product * input,
                );
            }
            Ok(())
        },
        inputs,
        options,
    )
}

/// Approximate a simultaneous pointwise product and check its sampled relative
/// L2 error against the exact product.
///
/// The check is an explicit product API: it is not available on the general
/// [`crate::tree_elementwise`] callback, whose pointwise function may not be
/// multilinear. The existing [`hadamard_many`] call remains unchecked.
///
/// Each probe chooses an independent random sign for every coordinate of every
/// physical index and contracts the signed product and result site by site.
/// The relative error estimate is normalized by an estimate of the exact
/// product norm. This matches the usual relative error of an approximation to
/// that product; using the result norm could accept a badly missed product
/// when the result is close to zero.
///
/// This is a randomized check, not an error bound. An error spread nearly
/// uniformly over a large grid can produce estimates that are too small. The
/// check uses [`TreeAciOptions::rng_seed`] with a separate deterministic random
/// stream, and the serial probe contractions do not depend on execution thread
/// count. It makes no retry when the estimate exceeds the limit.
///
/// The check does not materialize the dense product or a product TreeTN. For a
/// chain with two inputs, each probe costs
/// `O(n d χ_A χ_B (χ_A + χ_B))`, plus a lower-rank contraction of the result.
/// A two-input degree-three branch contracts each child message into a matching
/// input-core slice before combining the slices. With equal bond dimension
/// `χ`, this specialization costs `O(d χ^4)` per probe, compared with the
/// generic Cartesian path's `O(d χ^6)`. Other node shapes use a sequential
/// contraction: it absorbs each child message into the first input core, then
/// merges the remaining input cores. Let `n` be the number of inputs, `q` the
/// number of child messages, and `d` the product of the node's physical-index
/// dimensions. For uniform bond dimension `χ`, a non-root node costs
/// `O(d χ^(q+1))` when `n = 1`, or `O(d χ^(2 + q(n−1)))` when `n ≥ 2` and
/// `q ≥ 1`. A non-root node with no children costs `O(d χ^n)` for `n ≥ 2`.
/// The root has no parent message, so its corresponding costs are
/// `O(d χ^q)` for `n = 1`, `O(d χ^(1 + q(n−1)))` for `n ≥ 2` and `q ≥ 1`, and
/// `O(d)` when `q = 0`. These counts describe the implemented contraction
/// order, not a proven lower bound; a different order may change the exponent
/// and workspace. The workspace estimate uses the actual, possibly unequal,
/// bond dimensions and includes both sequential intermediates. It is checked
/// against [`TreeAciOptions::max_working_bytes`].
///
/// # Arguments
///
/// * `inputs` - Nonempty, topology-compatible input TreeTNs.
/// * `options` - TreeACI sweep, guard, rank, and allocation controls.
/// * `check` - Probe count and relative error limit.
///
/// # Returns
///
/// Returns the TreeACI product and its diagnostics only when the estimated
/// relative error satisfies `check.relative_tolerance`.
///
/// # Errors
///
/// Returns the same errors as [`hadamard_many`], plus
/// [`TreeAciError::ProductErrorCheckFailed`] when the estimate exceeds the
/// limit, [`TreeAciError::ProductErrorCheckInvalidProductNorm`] when the
/// estimated product norm is zero or non-finite, and
/// [`TreeAciError::ResourceLimit`] when the check workspace does not fit the
/// configured budget. The option is rejected if the probe count is zero or the
/// relative tolerance is negative or non-finite.
///
/// # Panics
///
/// This function does not intentionally panic.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_treeaci::{
///     hadamard_many_with_error_check, TreeAciOptions, TreeAciProductErrorCheck,
/// };
/// use tensor4all_treetn::TreeTN;
///
/// let site = DynIndex::new_dyn(2);
/// let a = TreeTN::from_tensors(
///     vec![IdxTensor::from_dense(vec![site.clone()], vec![2.0_f64, 3.0])?],
///     vec![0usize],
/// )?;
/// let b = TreeTN::from_tensors(
///     vec![IdxTensor::from_dense(vec![site], vec![5.0_f64, 7.0])?],
///     vec![0usize],
/// )?;
/// let check = TreeAciProductErrorCheck {
///     n_probes: 10,
///     relative_tolerance: 1.0e-3,
/// };
/// let result = hadamard_many_with_error_check::<f64, _>(
///     &[a, b],
///     &TreeAciOptions::default(),
///     &check,
/// )?;
/// assert_eq!(result.tree.to_dense()?.to_vec::<f64>()?, vec![10.0, 21.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn hadamard_many_with_error_check<T, V>(
    inputs: &[TreeTN<IdxTensor, V>],
    options: &TreeAciOptions<V>,
    check: &TreeAciProductErrorCheck,
) -> Result<TreeAciResult<V>>
where
    T: TreeAciScalar,
    V: TreeAciNode,
{
    check.validate()?;
    let result = hadamard_many::<T, V>(inputs, options)?;
    product_error_check::check_product_error::<T, V>(
        inputs,
        &result.tree,
        check,
        options.rng_seed,
        options.max_working_bytes,
    )?;
    Ok(result)
}
