//! Each layout helper must describe its constructor's operator: the dense
//! operator, read through the reported per-node axis bits, equals an oracle
//! written in logical coordinates.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use num_complex::Complex64;
use tensor4all_core::{contract, DynIndex, IdxTensor, IndexLike};
use tensor4all_quanticstransform::{
    affine_layout, affine_operator, affine_operator_interleaved, big_endian_layout,
    big_endian_layout_multivar, cumsum_operator, difference_kernel_operator, flip_operator,
    flip_operator_multivar, phase_rotation_operator, phase_rotation_operator_multivar,
    quantics_fourier_layout, quantics_fourier_layout_multiaxis, quantics_fourier_operator,
    quantics_fourier_operator_multiaxis, shift_operator, shift_operator_multivar,
    triangle_operator, AffineParams, AxisBit, BoundaryCondition, FourierOptions, NodeAxisBits,
    QuanticsOperator, QuanticsTransformError, TriangleType,
};
use tensor4all_simplett::{tensor3_zeros, SimpleTensorTrain, Tensor3Ops};
use tensor4all_treetn::{LinearOperator, TreeTNOperationError};

const TOLERANCE: f64 = 1e-10;

/// One binary digit of the operator's dense multi-index and the axis bit the
/// layout says it carries.
struct Digit {
    output: bool,
    bit: AxisBit,
}

fn axis_lengths<'a>(bits: impl Iterator<Item = &'a AxisBit>) -> Vec<usize> {
    let mut lengths = BTreeMap::<usize, usize>::new();
    for bit in bits {
        *lengths.entry(bit.axis).or_default() += 1;
    }
    assert!(
        lengths.keys().copied().eq(0..lengths.len()),
        "axes are contiguous from zero"
    );
    lengths.into_values().collect()
}

/// Compare the whole dense operator with `oracle(y, x)`, where `y` and `x` are
/// the output and input axis coordinates decoded through `layout`.
fn assert_layout(
    operator: &QuanticsOperator,
    layout: &[NodeAxisBits],
    oracle: impl Fn(&[usize], &[usize]) -> Complex64,
) {
    assert_eq!(operator.mpo().node_count(), layout.len());
    let mut indices: Vec<DynIndex> = Vec::new();
    let mut digits: Vec<Digit> = Vec::new();
    for output in [true, false] {
        for (node, bits) in layout.iter().enumerate() {
            let (mappings, bits) = if output {
                (operator.get_output_mappings(&node).unwrap(), &bits.output)
            } else {
                (operator.get_input_mappings(&node).unwrap(), &bits.input)
            };
            let dim: usize = mappings.iter().map(|m| m.internal_index.dim()).product();
            assert_eq!(dim, 1 << bits.len(), "node {node} local dimension");
            indices.extend(mappings.iter().map(|m| m.internal_index.clone()));
            digits.extend(bits.iter().map(|&bit| Digit { output, bit }));
        }
    }
    let output_lengths = axis_lengths(layout.iter().flat_map(|node| &node.output));
    let input_lengths = axis_lengths(layout.iter().flat_map(|node| &node.input));
    // Column-major over `indices`: digit `t` of the flat position is the
    // `t`-th listed axis bit, fused local indices least significant first.
    let data: Vec<Complex64> = (0..1usize << digits.len())
        .map(|flat| {
            let mut y = vec![0usize; output_lengths.len()];
            let mut x = vec![0usize; input_lengths.len()];
            for (t, digit) in digits.iter().enumerate() {
                let (coordinates, lengths) = if digit.output {
                    (&mut y, &output_lengths)
                } else {
                    (&mut x, &input_lengths)
                };
                coordinates[digit.bit.axis] |=
                    ((flat >> t) & 1) << (lengths[digit.bit.axis] - 1 - digit.bit.bit);
            }
            oracle(&y, &x)
        })
        .collect();
    let expected = IdxTensor::from_dense(indices, data).unwrap();
    let actual = operator.mpo().to_dense().unwrap();
    let error = actual.sub(&expected).unwrap().maxabs().unwrap();
    assert!(error < TOLERANCE, "max error {error:e}");
}

fn indicator(condition: bool) -> Complex64 {
    Complex64::new(if condition { 1.0 } else { 0.0 }, 0.0)
}

/// Dense DFT entry of a product over axes with `lengths[a]` bits each.
fn dft(y: &[usize], x: &[usize], lengths: &[usize], sign: f64, normalize: bool) -> Complex64 {
    lengths
        .iter()
        .zip(y.iter().zip(x))
        .map(|(&bits, (&y, &x))| {
            let size = (1usize << bits) as f64;
            let scale = if normalize { size.sqrt().recip() } else { 1.0 };
            Complex64::from_polar(scale, sign * 2.0 * PI * (x * y) as f64 / size)
        })
        .product()
}

#[test]
fn fourier_layout_matches_dense_dft() {
    for r in [2, 3, 4] {
        let layout = quantics_fourier_layout(r);
        let reversed: Vec<_> = layout.iter().map(|node| node.output[0].bit).collect();
        assert_eq!(reversed, (0..r).rev().collect::<Vec<_>>());
        for (sign, normalize) in [(-1.0, true), (1.0, false)] {
            let options = FourierOptions {
                sign,
                normalize,
                ..FourierOptions::forward()
            };
            let operator = quantics_fourier_operator(r, options).unwrap();
            assert_layout(&operator, &layout, |y, x| dft(y, x, &[r], sign, normalize));
        }
    }
}

#[test]
fn fourier_multiaxis_layout_matches_dense_dft() {
    let bit = |axis, bit| AxisBit { axis, bit };
    let layouts = [
        // interleaved
        vec![bit(0, 0), bit(1, 0), bit(0, 1), bit(1, 1)],
        // grouped, unequal axis lengths
        vec![bit(0, 0), bit(0, 1), bit(0, 2), bit(1, 0), bit(1, 1)],
        // one decreasing axis
        vec![bit(0, 1), bit(0, 0), bit(1, 0), bit(1, 1)],
        // non-monotone axis: built by composition and site swaps
        vec![bit(0, 1), bit(0, 0), bit(0, 2)],
    ];
    for input in layouts {
        let layout = quantics_fourier_layout_multiaxis(&input).unwrap();
        let carried: Vec<_> = layout.iter().map(|node| node.input[0]).collect();
        assert_eq!(carried, input);
        let lengths = axis_lengths(input.iter());
        let operator =
            quantics_fourier_operator_multiaxis(&input, FourierOptions::forward()).unwrap();
        assert_layout(&operator, &layout, |y, x| dft(y, x, &lengths, -1.0, true));
    }
}

#[test]
fn fourier_multiaxis_layout_rejects_what_the_constructor_rejects() {
    let bit = |axis, bit| AxisBit { axis, bit };
    let invalid = [
        vec![],
        vec![bit(0, 0), bit(0, 0)],
        vec![bit(0, 0), bit(0, 2)],
        vec![bit(1, 0), bit(1, 1)],
        vec![bit(0, 0)],
    ];
    for layout in invalid {
        assert!(matches!(
            quantics_fourier_layout_multiaxis(&layout),
            Err(QuanticsTransformError::InvalidConfiguration { .. })
        ));
        assert!(quantics_fourier_operator_multiaxis(&layout, FourierOptions::forward()).is_err());
    }
}

/// Multiply the output leg of `node` by `diag(1, -1)`, an MPO edit made with
/// the operator's public tensors and mappings; the rebuilt operator goes
/// through the checked constructor.
fn sign_output_node(
    operator: &QuanticsOperator,
    node: usize,
) -> Result<QuanticsOperator, TreeTNOperationError> {
    let output = operator
        .get_output_mapping(&node)
        .unwrap()
        .internal_index
        .clone();
    let primed = DynIndex::new_dyn(2);
    let sign = IdxTensor::from_dense(
        vec![output.clone(), primed.clone()],
        vec![
            Complex64::new(1.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(-1.0, 0.0),
        ],
    )
    .unwrap();
    let mut mpo = operator.mpo().clone();
    let index = mpo.node_index(&node).unwrap();
    let signed = contract(&[mpo.tensor(index).unwrap(), &sign])
        .unwrap()
        .replaceind(&primed, &output)
        .unwrap();
    mpo.replace_tensor(index, signed).unwrap();
    LinearOperator::new_multi(
        mpo,
        operator.input_mappings().clone(),
        operator.output_mappings().clone(),
    )
}

#[test]
fn sign_on_reported_least_significant_fourier_output_matches_signed_dft(
) -> Result<(), TreeTNOperationError> {
    let r = 4;
    let layout = quantics_fourier_layout(r);
    let lsb = AxisBit {
        axis: 0,
        bit: r - 1,
    };
    let node = layout.iter().position(|node| node.output == [lsb]).unwrap();
    let operator = quantics_fourier_operator(r, FourierOptions::forward()).unwrap();
    let signed = sign_output_node(&operator, node)?;
    assert_layout(&signed, &layout, |y, x| {
        let sign = if y[0] & 1 == 1 { -1.0 } else { 1.0 };
        dft(y, x, &[r], -1.0, true) * sign
    });
    Ok(())
}

fn product_qtt(values: &[[f64; 2]]) -> SimpleTensorTrain<Complex64> {
    let cores = values
        .iter()
        .map(|pair| {
            let mut core = tensor3_zeros(1, 2, 1).unwrap();
            core.set3(0, 0, 0, Complex64::new(pair[0], 0.0));
            core.set3(0, 1, 0, Complex64::new(pair[1], 0.0));
            core
        })
        .collect();
    SimpleTensorTrain::new(cores).unwrap()
}

#[test]
fn big_endian_layout_matches_single_variable_operators() {
    let r = 3;
    let n = 1usize << r;
    let layout = big_endian_layout(r);
    for (node, bits) in layout.iter().enumerate() {
        assert_eq!(bits.input, [AxisBit { axis: 0, bit: node }]);
        assert_eq!(bits.output, bits.input);
    }

    let shift = shift_operator(r, 3, BoundaryCondition::Periodic).unwrap();
    assert_layout(&shift, &layout, |y, x| indicator(y[0] == (x[0] + 3) % n));

    let shift_open = shift_operator(r, -2, BoundaryCondition::Open).unwrap();
    assert_layout(&shift_open, &layout, |y, x| {
        indicator(x[0] >= 2 && y[0] == x[0] - 2)
    });

    let flip = flip_operator(r, BoundaryCondition::Periodic).unwrap();
    assert_layout(&flip, &layout, |y, x| indicator(x[0] == (n - y[0]) % n));

    let theta = 0.3;
    let phase = phase_rotation_operator(r, theta).unwrap();
    assert_layout(&phase, &layout, |y, x| {
        indicator(y[0] == x[0]) * Complex64::from_polar(1.0, theta * x[0] as f64)
    });

    let cumsum = cumsum_operator(r).unwrap();
    assert_layout(&cumsum, &layout, |y, x| indicator(x[0] < y[0]));

    let upper = triangle_operator(r, TriangleType::Upper).unwrap();
    assert_layout(&upper, &layout, |y, x| indicator(x[0] > y[0]));

    // f(z) is the product of one value per bit of z, most significant first.
    let values = [[1.0, 2.0], [0.5, -1.5], [3.0, 0.25]];
    let f = |z: usize| -> f64 {
        values
            .iter()
            .enumerate()
            .map(|(k, pair)| pair[(z >> (r - 1 - k)) & 1])
            .product()
    };
    let kernel =
        difference_kernel_operator(&product_qtt(&values), BoundaryCondition::Periodic).unwrap();
    assert_layout(&kernel, &layout, |y, x| {
        Complex64::new(f((y[0] + n - x[0]) % n), 0.0)
    });
}

#[test]
fn big_endian_layout_multivar_matches_multivariable_operators() {
    let r = 3;
    let n = 1usize << r;
    let nvariables = 2;
    let layout = big_endian_layout_multivar(r, nvariables);
    for (node, bits) in layout.iter().enumerate() {
        let expected: Vec<_> = (0..nvariables)
            .map(|axis| AxisBit { axis, bit: node })
            .collect();
        assert_eq!(bits.input, expected);
        assert_eq!(bits.output, expected);
    }
    let budget = tensor4all_core::DenseElementBudget::default();

    let shift =
        shift_operator_multivar(r, 3, BoundaryCondition::Periodic, nvariables, 1, budget).unwrap();
    assert_layout(&shift, &layout, |y, x| {
        indicator(y[0] == x[0] && y[1] == (x[1] + 3) % n)
    });

    let flip =
        flip_operator_multivar(r, BoundaryCondition::Periodic, nvariables, 0, budget).unwrap();
    assert_layout(&flip, &layout, |y, x| {
        indicator(x[0] == (n - y[0]) % n && y[1] == x[1])
    });

    let theta = 0.7;
    let phase = phase_rotation_operator_multivar(r, theta, nvariables, 1, budget).unwrap();
    assert_layout(&phase, &layout, |y, x| {
        indicator(y == x) * Complex64::from_polar(1.0, theta * x[1] as f64)
    });
}

#[test]
fn affine_layout_matches_fused_and_interleaved_operators() {
    let r = 3;
    let n = 1i64 << r;
    // y0 = x0 + 2 x1 + 1, y1 = x1 - x2; `a` is column-major.
    let rows = [[1i64, 2, 0], [0, 1, -1]];
    let a: Vec<i64> = (0..3)
        .flat_map(|j| rows.iter().map(move |row| row[j]))
        .collect();
    let b = [1i64, 0];
    let params = AffineParams::from_integers(a, b.to_vec(), 2, 3).unwrap();
    let bc = [BoundaryCondition::Periodic; 2];

    let layout = affine_layout(r, &params);
    for (node, bits) in layout.iter().enumerate() {
        let inputs: Vec<_> = (0..3).map(|axis| AxisBit { axis, bit: node }).collect();
        let outputs: Vec<_> = (0..2).map(|axis| AxisBit { axis, bit: node }).collect();
        assert_eq!(bits.input, inputs);
        assert_eq!(bits.output, outputs);
    }
    let oracle = |y: &[usize], x: &[usize]| {
        indicator(rows.iter().zip(b).zip(y).all(|((row, b), &y)| {
            let image: i64 = row.iter().zip(x).map(|(a, &x)| a * x as i64).sum::<i64>() + b;
            image.rem_euclid(n) == y as i64
        }))
    };
    let fused = affine_operator(r, &params, &bc).unwrap();
    assert_layout(&fused, &layout, oracle);
    let interleaved = affine_operator_interleaved(r, &params, &bc).unwrap();
    assert_layout(&interleaved, &layout, oracle);
}
