//! Patched uniform cosine transform of real `f64` partitioned states.

use std::{fmt::Debug, hash::Hash};

use tensor4all_core::DynIndex;
use tensor4all_partitionedtreetn::{
    reconstruction::{MergeRefineResult, UniformMergeRefineOptions},
    PartitionedTreeTN, TenferroLanes,
};

use crate::multiaxis_fourier::{invalid, quantics_cosine_operator_multiaxis_on_session};
use crate::patched_fourier::patched_transform_uniform_on_lanes_with;
use crate::{CosineOptions, QuanticsTransformError};

/// Transform selected quantics axes of a real `f64` partitioned state with the
/// periodic symmetric cosine transform, using the fixed-output-layout uniform
/// butterfly schedule (serial path).
///
/// Each selected axis of `N = 2^R` points gets
/// `C_R[r, m] = cos(2 * pi * r * m / N)` (scaled by `1/sqrt(N)` when
/// `options.normalize`), built by [`crate::quantics_cosine_operator`], so every
/// operator and output tensor stays `f64`, spectator sites included. On a
/// state that is periodic-even along every selected axis,
/// `f(.., (N - m) mod N, ..) = f(.., m, ..)`, the result equals
/// [`crate::patched_fourier_transform_uniform`] of the same state, whose
/// imaginary part vanishes there. On other states it is the real part of that
/// Fourier transform, not a replacement for it; see [`CosineOptions`] for the
/// operator error bound and its assumptions.
///
/// Every other behaviour follows [`crate::patched_fourier_transform_uniform`]:
/// the same `uniform` options, `AxisOrder::Sequential` restrictions, error
/// report and output layout, and the same rejection of
/// `OperatorApplication::Isometric`. The scheduler's reference scale treats
/// the normalized operator as having induced 2-norm 1, as for the Fourier
/// transform: `C_R^2 = N (I + P) / 2` with `P` the reflection
/// `m -> (N - m) mod N`, so the singular values of `C_R / sqrt(N)` are 0 or 1.
/// For parallel lane execution, use [`patched_cosine_transform_uniform_on_lanes`].
///
/// # Errors
///
/// Returns [`QuanticsTransformError::InvalidConfiguration`] when any tensor of
/// any patch of `state` is not `f64`, for invalid cosine options, and for the
/// axis, center and option errors of [`crate::patched_fourier_transform_uniform`].
/// Scheduler and backend failures are preserved by
/// [`QuanticsTransformError::Reconstruction`].
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{PartitionedTreeTN, SubDomainTreeTN};
/// use tensor4all_quanticstransform::{
///     patched_cosine_transform_uniform, CosineOptions, UniformMergeRefineOptions,
/// };
/// use tensor4all_treetn::TreeTN;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// // The even function f(m) = [4, 1, 0, 1] on N = 4 points. Site 0 carries the
/// // most significant input bit, so the column-major data list m = 0, 2, 1, 3.
/// let bits = vec![DynIndex::new_dyn(2), DynIndex::new_dyn(2)];
/// let tree = TreeTN::from_tensors(
///     vec![IdxTensor::from_dense(bits.clone(), vec![4.0, 0.0, 1.0, 1.0])?],
///     vec!["site"],
/// )?;
/// let state = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(tree)?)?;
/// let result = patched_cosine_transform_uniform(
///     &state,
///     &"site",
///     &[bits.clone()],
///     CosineOptions::default(),
///     &UniformMergeRefineOptions::default(),
/// )?;
/// // (C f)(r) = (4 + 2 cos(pi r / 2)) / 2 = [3, 2, 1, 2]. Output bits are
/// // reversed, so site 0 carries the least significant bit of r and the
/// // column-major data list r = 0, 1, 2, 3.
/// let expected = IdxTensor::from_dense(bits, vec![3.0, 2.0, 1.0, 2.0])?;
/// // Each output patch holds the transform on its own output region.
/// let mut dense: Option<IdxTensor> = None;
/// for patch in result.into_partition()?.values() {
///     let part = patch.data().to_dense()?;
///     assert!(part.is_f64());
///     dense = Some(match dense {
///         Some(sum) => sum.add(&part)?,
///         None => part,
///     });
/// }
/// assert!(dense.unwrap().sub(&expected)?.maxabs()? < 1e-12);
/// # Ok(())
/// # }
/// ```
pub fn patched_cosine_transform_uniform<V>(
    state: &PartitionedTreeTN<V>,
    center: &V,
    axes: &[Vec<DynIndex>],
    options: CosineOptions,
    uniform: &UniformMergeRefineOptions<V>,
) -> Result<MergeRefineResult<V>, QuanticsTransformError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut lanes = TenferroLanes::new(vec![tensor4all_tensorbackend::CpuEngine::serial()])
        .map_err(|err| QuanticsTransformError::Operation {
            source: anyhow::Error::from(err),
        })?;
    patched_cosine_transform_uniform_on_lanes(
        &mut lanes, state, center, axes, options, uniform, None,
    )
}

/// Transform selected quantics axes of a real `f64` partitioned state with the
/// periodic symmetric cosine transform, using the uniform butterfly schedule
/// in parallel on caller-owned scheduler `lanes`.
///
/// Mirrors [`patched_cosine_transform_uniform`], and follows
/// [`crate::patched_fourier_transform_uniform_on_lanes`] for `lanes` and
/// `item_sites`: results are bit-for-bit invariant across lane counts when
/// every lane runs a serial engine such as `CpuEngine::serial()`.
///
/// # Errors
///
/// Returns [`QuanticsTransformError::InvalidConfiguration`] when any tensor of
/// any patch of `state` is not `f64`, for invalid cosine options, and for the
/// axis, center and option errors of
/// [`crate::patched_fourier_transform_uniform_on_lanes`]. Lane, scheduler and
/// backend failures are preserved by [`QuanticsTransformError::Reconstruction`].
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{PartitionedTreeTN, SubDomainTreeTN};
/// use tensor4all_quanticstransform::{
///     patched_cosine_transform_uniform_on_lanes, CosineOptions, QuanticsTransformError,
///     TenferroLanes, UniformMergeRefineOptions,
/// };
/// use tensor4all_tensorbackend::CpuEngine;
/// use tensor4all_treetn::TreeTN;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let bits = vec![DynIndex::new_dyn(2), DynIndex::new_dyn(2)];
/// let tree = TreeTN::from_tensors(
///     vec![IdxTensor::from_dense(bits.clone(), vec![4.0, 0.0, 1.0, 1.0])?],
///     vec!["site"],
/// )?;
/// let state = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(tree)?)?;
/// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
/// let result = patched_cosine_transform_uniform_on_lanes(
///     &mut lanes,
///     &state,
///     &"site",
///     &[bits.clone()],
///     CosineOptions::default(),
///     &UniformMergeRefineOptions::default(),
///     None,
/// )?;
/// let expected = IdxTensor::from_dense(bits.clone(), vec![3.0, 2.0, 1.0, 2.0])?;
/// let mut dense: Option<IdxTensor> = None;
/// for patch in result.into_partition()?.values() {
///     let part = patch.data().to_dense()?;
///     dense = Some(match dense {
///         Some(sum) => sum.add(&part)?,
///         None => part,
///     });
/// }
/// assert!(dense.unwrap().sub(&expected)?.maxabs()? < 1e-12);
///
/// // A complex state is refused instead of being truncated to its real part.
/// let complex = TreeTN::from_tensors(
///     vec![IdxTensor::from_dense(
///         bits.clone(),
///         vec![num_complex::Complex64::new(1.0, 0.0); 4],
///     )?],
///     vec!["site"],
/// )?;
/// let complex = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(complex)?)?;
/// let refused = patched_cosine_transform_uniform_on_lanes(
///     &mut lanes,
///     &complex,
///     &"site",
///     &[bits],
///     CosineOptions::default(),
///     &UniformMergeRefineOptions::default(),
///     None,
/// );
/// assert!(matches!(
///     refused,
///     Err(QuanticsTransformError::InvalidConfiguration { .. })
/// ));
/// # Ok(())
/// # }
/// ```
pub fn patched_cosine_transform_uniform_on_lanes<V>(
    lanes: &mut TenferroLanes,
    state: &PartitionedTreeTN<V>,
    center: &V,
    axes: &[Vec<DynIndex>],
    options: CosineOptions,
    uniform: &UniformMergeRefineOptions<V>,
    item_sites: Option<&[DynIndex]>,
) -> Result<MergeRefineResult<V>, QuanticsTransformError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    options.validate()?;
    refuse_non_f64_state(state)?;
    let normalize = options.normalize;
    patched_transform_uniform_on_lanes_with(
        lanes,
        state,
        center,
        axes,
        normalize,
        uniform,
        item_sites,
        |layout, session| {
            quantics_cosine_operator_multiaxis_on_session(layout, options.clone(), session)
        },
    )
}

fn refuse_non_f64_state<V>(state: &PartitionedTreeTN<V>) -> Result<(), QuanticsTransformError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    for patch in state.values() {
        let tree = patch.data();
        for node in tree.node_indices() {
            if tree.tensor(node).is_some_and(|tensor| !tensor.is_f64()) {
                return Err(invalid(
                    "patched cosine transform needs a real f64 state; convert every patch to f64 \
                     or use patched_fourier_transform_uniform",
                ));
            }
        }
    }
    Ok(())
}
