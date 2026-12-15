//! Integration tests for native real `f64` Quantics Cosine Transform (QCT).

use std::f64::consts::PI;

use tensor4all_core::tensor_like::TensorContractionLike;
use tensor4all_quanticstransform::{
    quantics_cosine_operator, quantics_cosine_operator_multiaxis, AxisBit, CosineOptions,
    QuanticsTransformError,
};

fn bit_reverse(value: usize, bits: usize) -> usize {
    let mut rev = 0;
    for b in 0..bits {
        if (value >> b) & 1 != 0 {
            rev |= 1 << (bits - 1 - b);
        }
    }
    rev
}

fn dense_cosine_matrix(r: usize, normalize: bool) -> Vec<f64> {
    let n = 1usize << r;
    let scale = if normalize {
        (n as f64).sqrt().recip()
    } else {
        1.0
    };
    let mut mat = vec![0.0; n * n];
    for row in 0..n {
        let freq = bit_reverse(row, r);
        for col in 0..n {
            let angle = 2.0 * PI * (freq * col) as f64 / n as f64;
            mat[row + n * col] = scale * angle.cos();
        }
    }
    mat
}

fn materialize_operator_f64(
    op: &tensor4all_quanticstransform::QuanticsOperator,
    r: usize,
) -> Vec<f64> {
    let full = op.mpo().to_dense().unwrap();
    let mut out_inds = Vec::with_capacity(r);
    let mut in_inds = Vec::with_capacity(r);
    for node in (0..r).rev() {
        out_inds.push(op.get_output_mapping(&node).unwrap().internal_index.clone());
        in_inds.push(op.get_input_mapping(&node).unwrap().internal_index.clone());
    }
    let mut order = Vec::with_capacity(2 * r);
    order.extend(out_inds);
    order.extend(in_inds);
    let permuted = full.permuteinds(&order).unwrap();
    permuted.to_vec::<f64>().unwrap()
}

#[test]
fn cosine_operator_dense_parity_and_f64_dtype() {
    for r in 2..=8 {
        for normalize in [true, false] {
            let options = CosineOptions {
                normalize,
                ..CosineOptions::default()
            };
            let op = quantics_cosine_operator(r, options).unwrap();
            assert_eq!(op.mpo().node_count(), r);

            for node in 0..r {
                let tensor = op
                    .mpo()
                    .tensor(op.mpo().node_index(&node).unwrap())
                    .unwrap();
                assert!(
                    tensor.is_f64(),
                    "QCT core at node {node} (r={r}) must be f64"
                );
            }

            let actual = materialize_operator_f64(&op, r);
            let expected = dense_cosine_matrix(r, normalize);
            assert_eq!(actual.len(), expected.len());
            let max_err = actual
                .iter()
                .zip(expected.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let tol = if normalize {
                1e-13
            } else {
                1e-13 * (1usize << r) as f64
            };
            assert!(
                max_err < tol,
                "QCT dense parity failed for r={r}, normalize={normalize}: max_err={max_err:e}"
            );
        }
    }
}

#[test]
fn cosine_operator_bond_dim_bound_r10() {
    let op = quantics_cosine_operator(10, CosineOptions::default()).unwrap();
    let max_bond = op.mpo().link_dims().into_iter().max().unwrap_or(1);
    // SVD gives D_QCT <= 26 at R=10, tol=1e-14; rank-revealing LU stays within 28.
    assert!(
        max_bond <= 28,
        "expected QCT max bond dim <= 28 for R=10 at tol=1e-14, got {max_bond}"
    );
    for node in 0..10 {
        let tensor = op
            .mpo()
            .tensor(op.mpo().node_index(&node).unwrap())
            .unwrap();
        assert!(tensor.is_f64(), "QCT core at node {node} must be f64");
    }
}

#[test]
fn cosine_operator_rejects_invalid_configurations() {
    for r in [0, 1] {
        let err = quantics_cosine_operator(r, CosineOptions::default()).unwrap_err();
        assert!(
            matches!(err, QuanticsTransformError::InvalidConfiguration { .. }),
            "expected InvalidConfiguration for r={r}, got {err:?}"
        );
    }

    let invalid_options = [
        CosineOptions {
            tolerance: -1e-12,
            ..CosineOptions::default()
        },
        CosineOptions {
            tolerance: f64::NAN,
            ..CosineOptions::default()
        },
        CosineOptions {
            tolerance: f64::INFINITY,
            ..CosineOptions::default()
        },
        CosineOptions {
            k: 0,
            ..CosineOptions::default()
        },
        CosineOptions {
            max_bond_dim: Some(0),
            ..CosineOptions::default()
        },
    ];
    for opts in invalid_options {
        let err = quantics_cosine_operator(4, opts).unwrap_err();
        assert!(
            matches!(err, QuanticsTransformError::InvalidConfiguration { .. }),
            "expected InvalidConfiguration, got {err:?}"
        );
    }
}

#[test]
fn cosine_operator_multiaxis_2d_dense_parity_and_f64_dtype() {
    let r0 = 2usize;
    let r1 = 3usize;
    let total_bits = r0 + r1;
    let n0 = 1usize << r0;
    let n1 = 1usize << r1;
    let n = n0 * n1;

    // Interleaved layout: (axis 0 bit 0), (axis 1 bit 0), (axis 0 bit 1), (axis 1 bit 1), (axis 1 bit 2).
    let layout = [
        AxisBit { axis: 0, bit: 0 },
        AxisBit { axis: 1, bit: 0 },
        AxisBit { axis: 0, bit: 1 },
        AxisBit { axis: 1, bit: 1 },
        AxisBit { axis: 1, bit: 2 },
    ];

    for normalize in [true, false] {
        let options = CosineOptions {
            normalize,
            ..CosineOptions::default()
        };
        let op = quantics_cosine_operator_multiaxis(&layout, options).unwrap();
        assert_eq!(op.mpo().node_count(), total_bits);

        for node in 0..total_bits {
            let tensor = op
                .mpo()
                .tensor(op.mpo().node_index(&node).unwrap())
                .unwrap();
            assert!(
                tensor.is_f64(),
                "multi-axis QCT core at node {node} must be f64"
            );
        }

        // Materialize in axis-grouped order: [out_ax0 (LSB..MSB), out_ax1 (LSB..MSB), in_ax0 (LSB..MSB), in_ax1 (LSB..MSB)].
        let full = op.mpo().to_dense().unwrap();
        let ax0_nodes = [0usize, 2];
        let ax1_nodes = [1usize, 3, 4];
        let mut order = Vec::with_capacity(2 * total_bits);
        for &node in ax0_nodes.iter().rev() {
            order.push(op.get_output_mapping(&node).unwrap().internal_index.clone());
        }
        for &node in ax1_nodes.iter().rev() {
            order.push(op.get_output_mapping(&node).unwrap().internal_index.clone());
        }
        for &node in ax0_nodes.iter().rev() {
            order.push(op.get_input_mapping(&node).unwrap().internal_index.clone());
        }
        for &node in ax1_nodes.iter().rev() {
            order.push(op.get_input_mapping(&node).unwrap().internal_index.clone());
        }
        let actual = full.permuteinds(&order).unwrap().to_vec::<f64>().unwrap();

        let scale = if normalize {
            ((n0 * n1) as f64).sqrt().recip()
        } else {
            1.0
        };
        let mut max_err = 0.0_f64;
        for in1 in 0..n1 {
            for in0 in 0..n0 {
                let col = in0 + n0 * in1;
                for out1 in 0..n1 {
                    let freq1 = bit_reverse(out1, r1);
                    let c1 = (2.0 * PI * (freq1 * in1) as f64 / n1 as f64).cos();
                    for out0 in 0..n0 {
                        let freq0 = bit_reverse(out0, r0);
                        let c0 = (2.0 * PI * (freq0 * in0) as f64 / n0 as f64).cos();
                        let row = out0 + n0 * out1;
                        let expected = scale * c0 * c1;
                        let err = (actual[row + n * col] - expected).abs();
                        if err > max_err {
                            max_err = err;
                        }
                    }
                }
            }
        }
        let tol = if normalize { 1e-13 } else { 1e-13 * n as f64 };
        assert!(
            max_err < tol,
            "multi-axis 2D QCT dense parity failed (normalize={normalize}): max_err={max_err:e}"
        );
    }
}
