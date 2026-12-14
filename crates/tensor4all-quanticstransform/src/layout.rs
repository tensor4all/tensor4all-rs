//! Logical axis-bit layouts of the operators this crate constructs.
//!
//! A layout helper takes a constructor's own layout arguments and returns, per
//! operator node, the axis bits its input and output legs carry. Constructors
//! assemble their nodes from the same helper, so the reported layout is the
//! built one. The layout describes the operator as constructed: after
//! `rename_nodes`, `transpose`, or an edit of the operator, the caller carries
//! the map.

#[cfg(feature = "simplett-transforms")]
use crate::affine::AffineParams;
use crate::multiaxis_fourier::{axis_positions, invalid};
use crate::QuanticsTransformError;

/// One logical axis bit at an abstract operator node.
///
/// Unlike a state index, this describes significance independently of physical
/// placement: `bit = 0` denotes the most significant bit of `axis`. It is the
/// input layout of [`quantics_fourier_operator_multiaxis`](crate::quantics_fourier_operator_multiaxis)
/// and the entry type of [`NodeAxisBits`].
///
/// # Examples
/// ```
/// use tensor4all_quanticstransform::{AxisBit, FourierOptions, quantics_fourier_operator_multiaxis};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let layout = [AxisBit { axis: 0, bit: 0 }, AxisBit { axis: 0, bit: 1 }];
/// let operator = quantics_fourier_operator_multiaxis(&layout, FourierOptions::forward())?;
/// assert!((operator.mpo().clone().norm()? - 2.0).abs() < 1e-10);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AxisBit {
    /// Zero-based axis number; axis numbers must be contiguous from zero.
    pub axis: usize,
    /// Zero-based bit significance within the axis, most significant first.
    pub bit: usize,
}

/// The axis bits carried by one operator node, on its input and output side.
///
/// Entry `k` of a list is the binary digit of weight `2^k` of the node's fused
/// local index (`bit_var0 + 2 * bit_var1 + ...`); for an operator whose node
/// has one binary index per variable, such as
/// [`affine_operator_interleaved`](crate::affine_operator_interleaved), entry
/// `k` is the node's `k`-th input or output mapping. A layout helper returns
/// one `NodeAxisBits` per operator node, indexed by node name.
///
/// # Examples
/// ```
/// use tensor4all_quanticstransform::{quantics_fourier_layout, AxisBit};
///
/// // The Fourier output is bit-reversed: node 0 carries the least
/// // significant output bit.
/// let layout = quantics_fourier_layout(3);
/// assert_eq!(layout[0].input, [AxisBit { axis: 0, bit: 0 }]);
/// assert_eq!(layout[0].output, [AxisBit { axis: 0, bit: 2 }]);
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct NodeAxisBits {
    /// Axis bits of the node's input legs, in fused local index order.
    pub input: Vec<AxisBit>,
    /// Axis bits of the node's output legs, in fused local index order.
    pub output: Vec<AxisBit>,
}

impl NodeAxisBits {
    fn same(bits: Vec<AxisBit>) -> Self {
        Self {
            input: bits.clone(),
            output: bits,
        }
    }
}

/// Layout of [`quantics_fourier_operator`](crate::quantics_fourier_operator)
/// and [`FTCore`](crate::FTCore) for `r` bits.
///
/// Node `j` carries input bit `j` (most significant first) and output bit
/// `r - 1 - j`: the output is bit-reversed, so node 0 carries the least
/// significant frequency bit. The transpose of the operator swaps the two
/// lists.
///
/// # Examples
/// ```
/// use tensor4all_quanticstransform::{quantics_fourier_layout, AxisBit};
///
/// let layout = quantics_fourier_layout(4);
/// let lsb = AxisBit { axis: 0, bit: 3 };
/// // The node holding the least significant output bit, for example to put
/// // a sign on it.
/// let node = layout.iter().position(|node| node.output == [lsb]);
/// assert_eq!(node, Some(0));
/// assert_eq!(layout[3].input, [lsb]);
/// ```
pub fn quantics_fourier_layout(r: usize) -> Vec<NodeAxisBits> {
    (0..r)
        .map(|j| NodeAxisBits {
            input: vec![AxisBit { axis: 0, bit: j }],
            output: vec![AxisBit {
                axis: 0,
                bit: r - 1 - j,
            }],
        })
        .collect()
}

/// Layout of [`quantics_fourier_operator_multiaxis`](crate::quantics_fourier_operator_multiaxis)
/// for the same `layout` argument.
///
/// Node `j` carries input bit `layout[j]` and the output bit of the same axis
/// with significance reversed within that axis: an axis of `R` bits maps input
/// bit `b` to output bit `R - 1 - b`.
///
/// # Errors
/// Returns [`QuanticsTransformError::InvalidConfiguration`] for every layout
/// the constructor rejects: an empty layout, a repeated `(axis, bit)` pair, a
/// missing bit or axis number, or an axis with fewer than two bits.
///
/// # Examples
/// ```
/// use tensor4all_quanticstransform::{quantics_fourier_layout_multiaxis, AxisBit};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let bit = |axis, bit| AxisBit { axis, bit };
/// let layout = quantics_fourier_layout_multiaxis(&[bit(0, 0), bit(1, 0), bit(0, 1), bit(1, 1)])?;
/// let outputs: Vec<_> = layout.iter().map(|node| node.output[0]).collect();
/// assert_eq!(outputs, [bit(0, 1), bit(1, 1), bit(0, 0), bit(1, 0)]);
/// assert!(quantics_fourier_layout_multiaxis(&[bit(0, 0)]).is_err());
/// # Ok(())
/// # }
/// ```
pub fn quantics_fourier_layout_multiaxis(
    layout: &[AxisBit],
) -> Result<Vec<NodeAxisBits>, QuanticsTransformError> {
    fourier_multiaxis_plan(layout).map(|(nodes, _)| nodes)
}

/// The multi-axis Fourier layout together with each axis's node positions in
/// bit order, as the constructor needs them.
pub(crate) fn fourier_multiaxis_plan(
    layout: &[AxisBit],
) -> Result<(Vec<NodeAxisBits>, Vec<Vec<usize>>), QuanticsTransformError> {
    let axes = axis_positions(layout)?;
    let nodes = layout
        .iter()
        .map(|&input| NodeAxisBits {
            input: vec![input],
            output: vec![AxisBit {
                axis: input.axis,
                bit: axes[input.axis].len() - 1 - input.bit,
            }],
        })
        .collect();
    Ok((nodes, axes))
}

/// Layout of the single-variable operators that keep the big-endian order on
/// both sides, for `r` bits.
///
/// Node `j` carries bit `j` (most significant first) on its input and its
/// output. This is the layout of [`shift_operator`](crate::shift_operator),
/// [`flip_operator`](crate::flip_operator),
/// [`phase_rotation_operator`](crate::phase_rotation_operator),
/// [`cumsum_operator`](crate::cumsum_operator),
/// [`triangle_operator`](crate::triangle_operator) and
/// [`difference_kernel_operator`](crate::difference_kernel_operator).
///
/// # Examples
/// ```
/// use tensor4all_quanticstransform::{big_endian_layout, AxisBit};
///
/// let layout = big_endian_layout(3);
/// assert_eq!(layout[2].input, [AxisBit { axis: 0, bit: 2 }]);
/// assert_eq!(layout[2].output, layout[2].input);
/// ```
pub fn big_endian_layout(r: usize) -> Vec<NodeAxisBits> {
    big_endian_layout_multivar(r, 1)
}

/// Layout of the multi-variable operators on interleaved quantics sites, for
/// `r` bits of `nvariables` variables.
///
/// Node `j` carries bit `j` (most significant first) of every variable, on
/// its input and its output, variable 0 first in fused local index order.
/// This is the layout of [`shift_operator_multivar`](crate::shift_operator_multivar),
/// [`flip_operator_multivar`](crate::flip_operator_multivar) and
/// [`phase_rotation_operator_multivar`](crate::phase_rotation_operator_multivar),
/// whatever their target variable.
///
/// # Examples
/// ```
/// use tensor4all_quanticstransform::{big_endian_layout_multivar, AxisBit};
///
/// let layout = big_endian_layout_multivar(3, 2);
/// assert_eq!(
///     layout[1].output,
///     [AxisBit { axis: 0, bit: 1 }, AxisBit { axis: 1, bit: 1 }]
/// );
/// assert_eq!(layout[1].input, layout[1].output);
/// ```
pub fn big_endian_layout_multivar(r: usize, nvariables: usize) -> Vec<NodeAxisBits> {
    (0..r)
        .map(|bit| NodeAxisBits::same((0..nvariables).map(|axis| AxisBit { axis, bit }).collect()))
        .collect()
}

/// Layout of [`affine_operator`](crate::affine_operator) and
/// [`affine_operator_interleaved`](crate::affine_operator_interleaved) for
/// `r` bits per variable and the shape of `params`.
///
/// Node `j` carries bit `j` (most significant first) of each of the
/// `params.n()` input variables `x0, x1, ...` on its input side and of each of
/// the `params.m()` output variables `y0, y1, ...` on its output side.
///
/// # Examples
/// ```
/// use tensor4all_quanticstransform::{affine_layout, AffineParams, AxisBit};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// // y0 = x0 + x1: two input variables, one output variable.
/// let params = AffineParams::from_integers(vec![1, 1], vec![0], 1, 2)?;
/// let layout = affine_layout(3, &params);
/// assert_eq!(layout.len(), 3);
/// assert_eq!(layout[0].input, [AxisBit { axis: 0, bit: 0 }, AxisBit { axis: 1, bit: 0 }]);
/// assert_eq!(layout[0].output, [AxisBit { axis: 0, bit: 0 }]);
/// # Ok(())
/// # }
/// ```
#[cfg(feature = "simplett-transforms")]
pub fn affine_layout(r: usize, params: &AffineParams) -> Vec<NodeAxisBits> {
    let bits = |count: usize, bit: usize| (0..count).map(|axis| AxisBit { axis, bit }).collect();
    (0..r)
        .map(|bit| NodeAxisBits {
            input: bits(params.n(), bit),
            output: bits(params.m(), bit),
        })
        .collect()
}

/// Local `(input, output)` dimensions of each node of `layout`.
pub(crate) fn layout_site_dims(
    layout: &[NodeAxisBits],
) -> Result<Vec<(usize, usize)>, QuanticsTransformError> {
    let dim = |bits: &[AxisBit]| {
        u32::try_from(bits.len())
            .ok()
            .and_then(|width| 1usize.checked_shl(width))
            .ok_or_else(|| invalid("operator local dimension overflows usize; use fewer variables"))
    };
    layout
        .iter()
        .map(|node| Ok((dim(&node.input)?, dim(&node.output)?)))
        .collect()
}

#[cfg(test)]
mod tests;
