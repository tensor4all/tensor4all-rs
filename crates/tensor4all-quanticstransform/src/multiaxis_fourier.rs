//! Fourier products with an explicit logical axis/bit layout.

use std::collections::{BTreeMap, HashMap};

use tensor4all_core::{DynIndex, IdxTensor};
use tensor4all_treetn::{compose_exclusive_linear_operators, RestructureOptions, SiteIndexNetwork};

use crate::common::{binary_cores_to_operator, checked_allocation_len, try_vec_with_capacity};
use crate::cosine::{cosine_cores, quantics_cosine_operator, CosineOptions};
#[cfg(feature = "partitioned")]
use crate::cosine::{cosine_cores_on_session, quantics_cosine_operator_on_session};
use crate::fourier::fourier_cores;
#[cfg(feature = "partitioned")]
use crate::fourier::{
    certified_fourier_cores_on_session, fourier_cores_on_session,
    quantics_fourier_operator_on_session, CompressedFourierErrorBound,
};
use crate::layout::{fourier_multiaxis_plan, AxisBit, NodeAxisBits};
use crate::{quantics_fourier_operator, FourierOptions, QuanticsOperator, QuanticsTransformError};

pub(crate) fn invalid(message: impl Into<String>) -> QuanticsTransformError {
    QuanticsTransformError::InvalidConfiguration {
        message: message.into(),
    }
}

/// Validate before constructing tensors; return layout positions in bit order.
pub(crate) fn axis_positions(
    layout: &[AxisBit],
) -> Result<Vec<Vec<usize>>, QuanticsTransformError> {
    if layout.is_empty() {
        return Err(invalid(
            "Fourier layout must not be empty; provide at least one axis with two bits",
        ));
    }
    let mut axes: BTreeMap<usize, BTreeMap<usize, usize>> = BTreeMap::new();
    for (position, entry) in layout.iter().enumerate() {
        if axes
            .entry(entry.axis)
            .or_default()
            .insert(entry.bit, position)
            .is_some()
        {
            return Err(invalid(
                "Fourier layout repeats an (axis, bit) pair; list each bit exactly once",
            ));
        }
    }
    let mut result = Vec::with_capacity(axes.len());
    for (expected_axis, (axis, bits)) in axes.into_iter().enumerate() {
        if axis != expected_axis {
            return Err(invalid(
                "Fourier axis numbers must be contiguous from zero; renumber the axes",
            ));
        }
        if bits.len() < 2 {
            return Err(invalid(
                "each Fourier axis needs at least two bits; provide a longer axis",
            ));
        }
        let mut positions = Vec::with_capacity(bits.len());
        for (expected_bit, (bit, position)) in bits.into_iter().enumerate() {
            if bit != expected_bit {
                return Err(invalid(
                    "Fourier bit numbers must be contiguous from zero; include every bit",
                ));
            }
            positions.push(position);
        }
        result.push(positions);
    }
    Ok(result)
}

/// Construct a product of Fourier operators on abstract nodes in `layout` order.
///
/// Node `j` carries `layout[j]`, with one input/output mapping per node. Each
/// axis must contain every bit exactly once, numbered from zero, and have at
/// least two bits. Axis numbers are also contiguous from zero. Bits can be
/// interleaved, grouped, or permuted. Output significance is reversed **within
/// each axis**, as in [`quantics_fourier_operator`];
/// [`quantics_fourier_layout_multiaxis`](crate::quantics_fourier_layout_multiaxis)
/// returns the input and output bit of every node.
///
/// `options` controls each one-axis construction. When every axis's bits are
/// monotone along the layout (increasing or decreasing, as in grouped and
/// interleaved layouts), the per-axis trains are embedded directly: a site of
/// one axis passes the other axes' bonds through unchanged. This is exact, needs
/// no factorization, and the bond at each cut is the product of the per-axis
/// bonds there, so it can exceed an individual axis's cap when one is set.
/// With the default options, each axis's rank is selected by its LU pivot
/// tolerance; there is no fixed per-axis rank cap. Other layouts are composed
/// in separated axis order and restructured exactly by site swaps, whose
/// intermediate bonds can grow much further. Normalization is
/// `1/sqrt(N)` per axis when enabled. Reuse the returned operator for repeated
/// applications.
///
/// # Errors
/// Returns [`QuanticsTransformError::InvalidConfiguration`] for an empty,
/// duplicate, missing-bit, missing-axis, or short-axis layout, invalid Fourier
/// options, or a product bond that overflows `usize`. Underlying construction,
/// composition and restructure errors retain their source chains in
/// [`QuanticsTransformError::Operation`].
///
/// # Examples
/// ```
/// use tensor4all_quanticstransform::{quantics_fourier_operator_multiaxis, AxisBit, FourierOptions};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let layout = [AxisBit { axis: 0, bit: 0 }, AxisBit { axis: 1, bit: 0 },
///               AxisBit { axis: 0, bit: 1 }, AxisBit { axis: 1, bit: 1 }];
/// let operator = quantics_fourier_operator_multiaxis(&layout, FourierOptions::forward())?;
/// // A normalized 16-by-16 Fourier product has Frobenius norm sqrt(16).
/// assert!((operator.mpo().clone().norm()? - 4.0).abs() < 1e-10);
/// // Interleaved bonds are products of the per-axis bonds: 2, 2*2, 2.
/// assert_eq!(operator.mpo().link_dims(), vec![2, 4, 2]);
/// # Ok(())
/// # }
/// ```
pub fn quantics_fourier_operator_multiaxis(
    layout: &[AxisBit],
    options: FourierOptions,
) -> Result<QuanticsOperator, QuanticsTransformError> {
    options.validate()?;
    let (nodes, axes) = fourier_multiaxis_plan(layout)?;
    if axes.iter().all(|positions| is_monotone(positions)) {
        return interleaved_fourier_operator(&nodes, &axes, &options, None);
    }
    compose_separated_multiaxis(layout.len(), axes, |bits| {
        quantics_fourier_operator(bits, options.clone())
    })
}

/// [`quantics_fourier_operator_multiaxis`] executed on a caller-owned explicit
/// [`Session`](tensor4all_tensorbackend::explicit::Session) without entering
/// the process-global execution backend.
#[cfg(feature = "partitioned")]
pub(crate) fn quantics_fourier_operator_multiaxis_on_session(
    layout: &[AxisBit],
    options: FourierOptions,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
) -> Result<QuanticsOperator, QuanticsTransformError> {
    options.validate()?;
    let (nodes, axes) = fourier_multiaxis_plan(layout)?;
    if axes.iter().all(|positions| is_monotone(positions)) {
        return interleaved_fourier_operator(&nodes, &axes, &options, Some(session));
    }
    compose_separated_multiaxis_on_session(layout.len(), axes, session, |bits, session| {
        quantics_fourier_operator_on_session(bits, options.clone(), session)
    })
}

/// Construct a product of native real `f64` cosine operators on abstract nodes in
/// `layout` order.
///
/// Mirrors [`quantics_fourier_operator_multiaxis`] with real `f64` periodic
/// symmetric cosine cores from [`quantics_cosine_operator`].
///
/// # Per-axis reflection symmetry
///
/// This operator represents the tensor product of per-axis real cosine
/// transforms `⊗_a Re(F_{R_a})`, which in general differs from
/// `Re(⊗_a F_{R_a})` because `Re(z_1 z_2) = Re(z_1)Re(z_2) - Im(z_1)Im(z_2)`.
/// It equals the multi-axis DFT `⊗_a F_{R_a}` when the real input is
/// separately periodic-even along **every** transformed axis (i.e., invariant
/// under each individual axis reflection `m_a -> (N_a - m_a) mod N_a`).
///
/// # Errors
/// Returns [`QuanticsTransformError::InvalidConfiguration`] for an empty,
/// duplicate, missing-bit, missing-axis, or short-axis layout, invalid cosine
/// options, or a product bond that overflows `usize`. Underlying construction,
/// composition and restructure errors retain their source chains in
/// [`QuanticsTransformError::Operation`].
///
/// # Examples
/// ```
/// use tensor4all_quanticstransform::{quantics_cosine_operator_multiaxis, AxisBit, CosineOptions};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let layout = [AxisBit { axis: 0, bit: 0 }, AxisBit { axis: 1, bit: 0 },
///               AxisBit { axis: 0, bit: 1 }, AxisBit { axis: 1, bit: 1 }];
/// let operator = quantics_cosine_operator_multiaxis(&layout, CosineOptions::default())?;
/// // Normalized 2-bit x 2-bit periodic cosine product has Frobenius norm sqrt(3) * sqrt(3) = 3.0.
/// assert!((operator.mpo().clone().norm()? - 3.0).abs() < 1e-10);
/// for node in 0..4 {
///     let idx = operator.mpo().node_index(&node).unwrap();
///     assert!(operator.mpo().tensor(idx).unwrap().is_f64());
/// }
/// # Ok(())
/// # }
/// ```
pub fn quantics_cosine_operator_multiaxis(
    layout: &[AxisBit],
    options: CosineOptions,
) -> Result<QuanticsOperator, QuanticsTransformError> {
    options.validate()?;
    let (nodes, axes) = fourier_multiaxis_plan(layout)?;
    if axes.iter().all(|positions| is_monotone(positions)) {
        return interleaved_cosine_operator(&nodes, &axes, &options, None);
    }
    compose_separated_multiaxis(layout.len(), axes, |bits| {
        quantics_cosine_operator(bits, options.clone())
    })
}

/// [`quantics_cosine_operator_multiaxis`] executed on a caller-owned explicit
/// [`Session`](tensor4all_tensorbackend::explicit::Session) without entering
/// the process-global execution backend.
#[cfg(feature = "partitioned")]
pub(crate) fn quantics_cosine_operator_multiaxis_on_session(
    layout: &[AxisBit],
    options: CosineOptions,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
) -> Result<QuanticsOperator, QuanticsTransformError> {
    options.validate()?;
    let (nodes, axes) = fourier_multiaxis_plan(layout)?;
    if axes.iter().all(|positions| is_monotone(positions)) {
        return interleaved_cosine_operator(&nodes, &axes, &options, Some(session));
    }
    compose_separated_multiaxis_on_session(layout.len(), axes, session, |bits, session| {
        quantics_cosine_operator_on_session(bits, options.clone(), session)
    })
}

fn compose_separated_multiaxis(
    total_nodes: usize,
    axes: Vec<Vec<usize>>,
    mut build_axis: impl FnMut(usize) -> Result<QuanticsOperator, QuanticsTransformError>,
) -> Result<QuanticsOperator, QuanticsTransformError> {
    let mut product: Option<QuanticsOperator> = None;
    let mut separated = SiteIndexNetwork::<usize, DynIndex>::new();
    let mut requested = SiteIndexNetwork::<usize, DynIndex>::new();
    let mut offset = 0;
    for positions in axes {
        let operator = build_axis(positions.len())?;
        let renames: Vec<_> = (0..positions.len()).map(|j| (j, offset + j)).collect();
        let operator = operator.rename_nodes(&renames)?;
        for (bit, position) in positions.into_iter().enumerate() {
            let node = offset + bit;
            let space = operator
                .mpo()
                .site_index_network()
                .site_space(&node)
                .ok_or_else(|| invalid("operator is missing its internal site space"))?;
            separated.add_node(node, space.clone())?;
            requested.add_node(position, space.clone())?;
        }
        let next_offset = offset + operator.mpo().node_count();
        for j in offset.max(1)..next_offset {
            separated.add_edge(&(j - 1), &j)?;
        }
        // Compose adjacent subtrees pairwise: composing three separated axes at
        // once would fail path exclusivity because the middle axis lies between
        // the outer two. The accumulated prefix is one connected subtree.
        product = Some(match product {
            None => operator,
            Some(prefix) => compose_exclusive_linear_operators::<IdxTensor, usize>(
                &separated,
                &[&prefix, &operator],
                &HashMap::new(),
            )?,
        });
        offset = next_offset;
    }
    for j in 1..total_nodes {
        requested.add_edge(&(j - 1), &j)?;
    }
    let product = product.ok_or_else(|| invalid("layout must contain an axis"))?;
    Ok(product.restructure_to(&requested, &RestructureOptions::default())?)
}

#[cfg(feature = "partitioned")]
fn compose_separated_multiaxis_on_session(
    total_nodes: usize,
    axes: Vec<Vec<usize>>,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    mut build_axis: impl FnMut(
        usize,
        &mut tensor4all_tensorbackend::explicit::Session<'_>,
    ) -> Result<QuanticsOperator, QuanticsTransformError>,
) -> Result<QuanticsOperator, QuanticsTransformError> {
    let mut product: Option<QuanticsOperator> = None;
    let mut separated = SiteIndexNetwork::<usize, DynIndex>::new();
    let mut target_positions = Vec::with_capacity(total_nodes);
    let mut offset = 0;
    for positions in axes {
        let operator = build_axis(positions.len(), session)?;
        let renames: Vec<_> = (0..positions.len()).map(|j| (j, offset + j)).collect();
        let operator = operator.rename_nodes(&renames)?;
        for (bit, position) in positions.into_iter().enumerate() {
            let node = offset + bit;
            let space = operator
                .mpo()
                .site_index_network()
                .site_space(&node)
                .ok_or_else(|| invalid("operator is missing its internal site space"))?;
            separated.add_node(node, space.clone())?;
            target_positions.push(position);
        }
        let next_offset = offset + operator.mpo().node_count();
        for j in offset.max(1)..next_offset {
            separated.add_edge(&(j - 1), &j)?;
        }
        // Pairwise composition as in `compose_separated_multiaxis`: see its comment.
        product = Some(match product {
            None => operator,
            Some(prefix) => tensor4all_treetn::compose_exclusive_linear_operators_on_session(
                &separated,
                &[&prefix, &operator],
                &HashMap::new(),
                session,
            )?,
        });
        offset = next_offset;
    }
    let product = product.ok_or_else(|| invalid("layout must contain an axis"))?;
    restructure_chain_on_session(product, &target_positions, session)
}

/// Reorder a 1D chain `QuanticsOperator` on nodes `0..n` so each node `k`
/// moves to `target_positions[k]`, using exact adjacent-site SVD swaps on
/// `session` without entering the process-global backend.
#[cfg(feature = "partitioned")]
fn restructure_chain_on_session(
    operator: QuanticsOperator,
    target_positions: &[usize],
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
) -> Result<QuanticsOperator, QuanticsTransformError> {
    let n = target_positions.len();
    let mut pos = target_positions.to_vec();
    let mut tensors = Vec::with_capacity(n);
    let mut input_maps = Vec::with_capacity(n);
    let mut output_maps = Vec::with_capacity(n);
    for node in 0..n {
        let idx = operator
            .mpo()
            .node_index(&node)
            .ok_or_else(|| invalid("Fourier chain is missing a node"))?;
        let tensor = operator
            .mpo()
            .tensor(idx)
            .ok_or_else(|| invalid("Fourier chain is missing a tensor"))?
            .clone();
        tensors.push(tensor);
        input_maps.push(
            operator
                .get_input_mappings(&node)
                .map(|m| m.to_vec())
                .unwrap_or_default(),
        );
        output_maps.push(
            operator
                .get_output_mappings(&node)
                .map(|m| m.to_vec())
                .unwrap_or_default(),
        );
    }
    let mut bonds: Vec<DynIndex> = Vec::with_capacity(n.saturating_sub(1));
    for j in 0..n.saturating_sub(1) {
        let edge = operator
            .mpo()
            .edge_between(&j, &(j + 1))
            .ok_or_else(|| invalid("Fourier chain is missing an adjacent bond"))?;
        let bond = operator
            .mpo()
            .bond_index(edge)
            .ok_or_else(|| invalid("Fourier chain is missing a bond index"))?
            .clone();
        bonds.push(bond);
    }

    let factorize_options = tensor4all_core::FactorizeOptions::svd()
        .with_svd_policy(tensor4all_core::SvdTruncationPolicy::new(0.0));

    for _ in 0..n {
        let mut swapped = false;
        for j in 0..n.saturating_sub(1) {
            if pos[j] > pos[j + 1] {
                let merged = tensor4all_core::contract_pair_on_session(
                    session,
                    &tensors[j],
                    &tensors[j + 1],
                    tensor4all_core::PairwiseContractionOptions::new(),
                )
                .map_err(anyhow::Error::from)?;
                // Left side after swap carries left bond (if j > 0) + site indices of node j+1.
                let mut left_inds = Vec::new();
                if j > 0 {
                    left_inds.push(bonds[j - 1].clone());
                }
                for m in &input_maps[j + 1] {
                    left_inds.push(m.internal_index.clone());
                }
                for m in &output_maps[j + 1] {
                    left_inds.push(m.internal_index.clone());
                }
                let fact = tensor4all_core::factorize_on_session(
                    session,
                    &merged,
                    &left_inds,
                    &factorize_options,
                )
                .map_err(anyhow::Error::from)?;
                tensors[j] = fact.left;
                tensors[j + 1] = fact.right;
                bonds[j] = fact.bond_index;
                pos.swap(j, j + 1);
                input_maps.swap(j, j + 1);
                output_maps.swap(j, j + 1);
                swapped = true;
            }
        }
        if !swapped {
            break;
        }
    }

    let node_names: Vec<usize> = (0..n).collect();
    let mpo = tensor4all_treetn::TreeTN::from_tensors(tensors, node_names)
        .map_err(anyhow::Error::from)?;
    let input_mapping = input_maps.into_iter().enumerate().collect();
    let output_mapping = output_maps.into_iter().enumerate().collect();
    Ok(tensor4all_treetn::LinearOperator::new_multi(
        mpo,
        input_mapping,
        output_mapping,
    )?)
}

/// Whether an axis's bits appear in strictly increasing or decreasing order.
fn is_monotone(positions: &[usize]) -> bool {
    positions.windows(2).all(|w| w[0] < w[1]) || positions.windows(2).all(|w| w[0] > w[1])
}

/// Build a product of per-axis Fourier trains directly in `nodes` order.
///
/// Each axis's bits must be monotone along the chain. A site of axis `a`
/// applies that axis's core and passes every other axis's current bond through
/// unchanged, so the result is exact and the bond at each cut is the product of
/// the per-axis bonds there; no factorization or site swap is needed.
fn interleaved_fourier_operator(
    nodes: &[NodeAxisBits],
    axes: &[Vec<usize>],
    options: &FourierOptions,
    mut session: Option<&mut tensor4all_tensorbackend::explicit::Session<'_>>,
) -> Result<QuanticsOperator, QuanticsTransformError> {
    let mut trains = try_vec_with_capacity("Fourier axis trains", axes.len())?;
    for positions in axes {
        #[cfg(feature = "partitioned")]
        let cores = match session.as_deref_mut() {
            Some(session) => fourier_cores_on_session(positions.len(), options, session)?,
            None => fourier_cores(positions.len(), options)?,
        };
        #[cfg(not(feature = "partitioned"))]
        let cores = {
            let _ = &mut session;
            fourier_cores(positions.len(), options)?
        };
        trains.push(cores);
    }
    assemble_interleaved_trains(nodes, axes, &trains)
}

fn interleaved_cosine_operator(
    nodes: &[NodeAxisBits],
    axes: &[Vec<usize>],
    options: &CosineOptions,
    mut session: Option<&mut tensor4all_tensorbackend::explicit::Session<'_>>,
) -> Result<QuanticsOperator, QuanticsTransformError> {
    let mut trains = try_vec_with_capacity("Cosine axis trains", axes.len())?;
    for positions in axes {
        #[cfg(feature = "partitioned")]
        let cores = match session.as_deref_mut() {
            Some(session) => cosine_cores_on_session(positions.len(), options, session)?,
            None => cosine_cores(positions.len(), options)?,
        };
        #[cfg(not(feature = "partitioned"))]
        let cores = {
            let _ = &mut session;
            cosine_cores(positions.len(), options)?
        };
        trains.push(cores);
    }
    assemble_interleaved_trains(nodes, axes, &trains)
}

/// The Fourier operator along one axis of `layout`, the identity on the others.
///
/// Its bonds are those of the one-axis operator. Benchmark
/// prototype for tensor4all-meta#194.
///
/// # Errors
///
/// As [`quantics_fourier_operator_multiaxis`]; also for an unknown axis or bits
/// that are not monotone along the layout.
pub fn quantics_fourier_operator_along_axis(
    layout: &[AxisBit],
    axis: usize,
    options: FourierOptions,
) -> Result<QuanticsOperator, QuanticsTransformError> {
    options.validate()?;
    let (nodes, axes) = fourier_multiaxis_plan(layout)?;
    if axis >= axes.len() || !axes.iter().all(|positions| is_monotone(positions)) {
        return Err(invalid("one-axis transforms need a known, monotone axis"));
    }
    let mut trains = try_vec_with_capacity("Fourier axis trains", axes.len())?;
    for (other, positions) in axes.iter().enumerate() {
        let mut cores;
        if other == axis {
            cores = fourier_cores(positions.len(), &options)?;
        } else {
            cores = try_vec_with_capacity("Fourier axis trains", positions.len())?;
            for _ in positions {
                let mut core = crate::fourier::zero_fourier_core(1, 1, "identity core")?;
                core.data_mut()[0] = num_complex::Complex64::new(1.0, 0.0);
                core.data_mut()[3] = num_complex::Complex64::new(1.0, 0.0);
                cores.push(core);
            }
        }
        trains.push(cores);
    }
    assemble_interleaved_trains(&nodes, &axes, &trains)
}

/// Embed per-axis trains (`trains[a]` for `axes[a]`) in `nodes` order. Each
/// product core only copies entries of one axis core, so the result represents
/// exactly the product of the trains' operators.
fn assemble_interleaved_trains<T>(
    nodes: &[NodeAxisBits],
    axes: &[Vec<usize>],
    trains: &[Vec<tensor4all_core::ColMajorArray<T>>],
) -> Result<QuanticsOperator, QuanticsTransformError>
where
    T: Copy + Default + tensor4all_tensorbackend::TensorElement,
{
    let mut bonds = vec![1usize; axes.len()];
    let mut cores = try_vec_with_capacity("Fourier product cores", nodes.len())?;
    // Each node of a multi-axis Fourier layout carries exactly one input bit.
    for entry in nodes.iter().flat_map(|node| &node.input) {
        let axis = entry.axis;
        let core = &trains[axis][entry.bit];
        let core_left = core.shape()[0];
        let core_right = core.shape()[2];
        let positions = &axes[axis];
        // Decreasing axes swap their two bond axes in the source readout.
        let (next_bond, src_left_stride, src_right_stride) =
            if positions[0] < positions[positions.len() - 1] {
                (core_right, 1, 4 * core_left)
            } else {
                (core_left, 4 * core_left, 1)
            };

        let mut right_bonds = bonds.clone();
        right_bonds[axis] = next_bond;
        let left_dim = checked_product(&bonds)?;
        let right_dim = checked_product(&right_bonds)?;
        // Mixed radix with axis 0 least significant on both sides.
        let left_stride: usize = bonds[..axis].iter().product();
        let right_stride: usize = right_bonds[..axis].iter().product();
        let total = checked_allocation_len::<T>(&[left_dim, 4, right_dim], "product core")?;
        let mut data = try_vec_with_capacity::<T>("product core", total)?;
        data.resize(total, T::default());
        let mut product = tensor4all_core::ColMajorArray::new(data, vec![left_dim, 4, right_dim])
            .map_err(anyhow::Error::from)?;
        for left in 0..left_dim {
            let low = left % left_stride;
            let digit = (left / left_stride) % bonds[axis];
            let high = left / (left_stride * bonds[axis]);
            let base = low + high * right_stride * next_bond;
            for r in 0..next_bond {
                let right = base + r * right_stride;
                for s in 0..4 {
                    let src = digit * src_left_stride + s * core_left + r * src_right_stride;
                    product.data_mut()[left + left_dim * (s + 4 * right)] = core.data()[src];
                }
            }
        }
        cores.push(product);
        bonds = right_bonds;
    }
    binary_cores_to_operator(&cores, nodes)
}

/// A one-axis Fourier operator on `layout`, built from the certified cores of
/// [`certified_fourier_cores_on_session`], together with their bound
/// `eps >= ||A - F||_2`.
///
/// The operator is the direct embedding of those cores, so the bound applies
/// to it unchanged. A layout whose bits are not monotone along the chain would
/// need site swaps the bound does not cover, and is refused.
///
/// # Errors
///
/// [`QuanticsTransformError::InvalidConfiguration`] for a layout with more than
/// one axis, a non-monotone axis, or any refusal of
/// [`certified_fourier_cores_on_session`].
#[cfg(feature = "partitioned")]
pub(crate) fn certified_fourier_operator_on_session(
    layout: &[AxisBit],
    options: &FourierOptions,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
) -> Result<(QuanticsOperator, CompressedFourierErrorBound), QuanticsTransformError> {
    options.validate()?;
    let (nodes, axes) = fourier_multiaxis_plan(layout)?;
    let [positions] = axes.as_slice() else {
        return Err(invalid(
            "a certified Fourier operator covers one axis; build one per axis",
        ));
    };
    if !is_monotone(positions) {
        return Err(invalid(
            "the certified Fourier bound needs the axis bits in monotone order along the path; \
             other orders are restructured by site swaps it does not cover",
        ));
    }
    let certified = certified_fourier_cores_on_session(positions.len(), options, session)?;
    let operator = assemble_interleaved_trains(&nodes, &axes, &[certified.cores])?;
    Ok((operator, certified.bound))
}

fn checked_product(dims: &[usize]) -> Result<usize, QuanticsTransformError> {
    dims.iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| invalid("multi-axis Fourier bond dimension overflows usize; use fewer axes"))
}
