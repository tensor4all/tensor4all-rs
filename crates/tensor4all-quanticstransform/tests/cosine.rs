//! Integration tests for native real `f64` Quantics Cosine Transform (QCT).

use std::f64::consts::PI;

use num_complex::Complex64;
use tensor4all_core::tensor_like::TensorContractionLike;
use tensor4all_core::{DynIndex, IdxTensor};
use tensor4all_quanticstransform::{
    quantics_cosine_operator, quantics_cosine_operator_multiaxis, quantics_fourier_operator,
    quantics_fourier_operator_multiaxis, AxisBit, CosineOptions, FourierOptions,
    QuanticsTransformError,
};
use tensor4all_treetn::{apply_linear_operator, ApplyOptions, TreeTN};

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

fn chain_network(inds: &[DynIndex]) -> tensor4all_treetn::SiteIndexNetwork<usize, DynIndex> {
    let mut net = tensor4all_treetn::SiteIndexNetwork::new();
    for (node, ind) in inds.iter().enumerate() {
        net.add_node(node, [ind.clone()]).unwrap();
        if node > 0 {
            net.add_edge(&(node - 1), &node).unwrap();
        }
    }
    net
}

#[test]
fn cosine_operator_treetn_state_parity_vs_re_qft_r2_to_r8() {
    for r in 2..=8 {
        let n = 1usize << r;
        let mut f_real = vec![0.0_f64; n];
        let mut f_cplx = vec![Complex64::new(0.0, 0.0); n];
        for m in 0..n {
            let theta = 2.0 * PI * m as f64 / n as f64;
            let val = theta.cos() + 0.5 * (2.0 * theta).cos() + 0.25;
            // Big-endian bit order: bit 0 is MSB -> flat index in col-major [bit_{r-1}, ..., bit_0]
            let idx = bit_reverse(m, r);
            f_real[idx] = val;
            f_cplx[idx] = Complex64::new(val, 0.0);
        }

        for normalize in [true, false] {
            let qct = quantics_cosine_operator(
                r,
                CosineOptions {
                    normalize,
                    ..CosineOptions::default()
                },
            )
            .unwrap();
            let qft = quantics_fourier_operator(
                r,
                FourierOptions {
                    normalize,
                    ..FourierOptions::forward()
                },
            )
            .unwrap();

            let qct_in: Vec<DynIndex> = (0..r)
                .map(|node| qct.get_input_mapping(&node).unwrap().true_index.clone())
                .collect();
            let qft_in: Vec<DynIndex> = (0..r)
                .map(|node| qft.get_input_mapping(&node).unwrap().true_index.clone())
                .collect();

            let state_real = TreeTN::from_tensors(
                vec![IdxTensor::from_dense(qct_in.clone(), f_real.clone()).unwrap()],
                vec![0usize],
            )
            .unwrap();
            let state_cplx = TreeTN::from_tensors(
                vec![IdxTensor::from_dense(qft_in.clone(), f_cplx.clone()).unwrap()],
                vec![0usize],
            )
            .unwrap();

            // Build 1-node-per-bit chains matching the operator topology 0..r.
            let state_real_chain = state_real
                .restructure_to(
                    &chain_network(&qct_in),
                    &tensor4all_treetn::RestructureOptions::default(),
                )
                .unwrap();
            let state_cplx_chain = state_cplx
                .restructure_to(
                    &chain_network(&qft_in),
                    &tensor4all_treetn::RestructureOptions::default(),
                )
                .unwrap();

            let out_qct =
                apply_linear_operator(&qct, &state_real_chain, ApplyOptions::default()).unwrap();
            let out_qft =
                apply_linear_operator(&qft, &state_cplx_chain, ApplyOptions::default()).unwrap();

            for node in 0..r {
                let idx = out_qct.node_index(&node).unwrap();
                assert!(
                    out_qct.tensor(idx).unwrap().is_f64(),
                    "QCT output state tensor at node {node} (r={r}) must remain f64"
                );
            }

            let qct_out_inds: Vec<DynIndex> = (0..r)
                .map(|node| qct.get_output_mapping(&node).unwrap().true_index.clone())
                .collect();
            let qft_out_inds: Vec<DynIndex> = (0..r)
                .map(|node| qft.get_output_mapping(&node).unwrap().true_index.clone())
                .collect();
            let v_qct = out_qct
                .to_dense()
                .unwrap()
                .permuteinds(&qct_out_inds)
                .unwrap()
                .to_vec::<f64>()
                .unwrap();
            let v_qft = out_qft
                .to_dense()
                .unwrap()
                .permuteinds(&qft_out_inds)
                .unwrap()
                .to_vec::<Complex64>()
                .unwrap();

            let max_err = v_qct
                .iter()
                .zip(v_qft.iter())
                .map(|(a, b)| (a - b.re).abs().max(b.im.abs()))
                .fold(0.0_f64, f64::max);
            let tol = if normalize { 1e-12 } else { 1e-12 * n as f64 };
            assert!(
                max_err < tol,
                "TreeTN QCT vs Re(QFT) mismatch (r={r}, normalize={normalize}): max_err={max_err:e}"
            );
        }
    }
}

/// Applies the multi-axis cosine operator on `layout` to a real state and checks
/// the result against the real part of the multi-axis QFT on the same state, both
/// applied through `TreeTN`. `axis_bits[a]` is the bit count of axis `a`; bit 0 of
/// each axis is its most significant bit. The state is even along each axis, the
/// input class where `Re(QFT)` equals the cosine transform.
fn assert_multiaxis_treetn_parity(name: &str, layout: &[AxisBit], axis_bits: [usize; 2]) {
    let total = layout.len();
    let qct = quantics_cosine_operator_multiaxis(layout, CosineOptions::default()).unwrap();
    let qft = quantics_fourier_operator_multiaxis(layout, FourierOptions::forward()).unwrap();
    for node in 0..total {
        let idx = qct.mpo().node_index(&node).unwrap();
        assert!(
            qct.mpo().tensor(idx).unwrap().is_f64(),
            "{name}: node {node} must remain f64"
        );
    }
    // Normalized C_N has Frobenius norm sqrt((N + 2) / 2); the per-axis factors multiply.
    let expected_norm = axis_bits
        .iter()
        .map(|&bits| ((1usize << bits) as f64 + 2.0) / 2.0)
        .product::<f64>()
        .sqrt();
    assert!(
        (qct.mpo().clone().norm().unwrap() - expected_norm).abs() < 1e-10,
        "{name}: expected Frobenius norm {expected_norm}"
    );
    let qct_in: Vec<DynIndex> = (0..total)
        .map(|node| qct.get_input_mapping(&node).unwrap().true_index.clone())
        .collect();
    let qft_in: Vec<DynIndex> = (0..total)
        .map(|node| qft.get_input_mapping(&node).unwrap().true_index.clone())
        .collect();
    // Decode each flat index into per-axis integers through `layout`, so any bit or
    // axis permutation fails immediately.
    let mut state_f64 = vec![0.0_f64; 1 << total];
    let mut state_c64 = vec![Complex64::new(0.0, 0.0); 1 << total];
    for flat in 0..(1usize << total) {
        let mut m = [0usize; 2];
        for (node, entry) in layout.iter().enumerate() {
            if (flat >> node) & 1 != 0 {
                m[entry.axis] |= 1 << (axis_bits[entry.axis] - 1 - entry.bit);
            }
        }
        let [n0, n1] = axis_bits.map(|bits| (1usize << bits) as f64);
        let val = (1.0
            + 0.7 * (2.0 * PI * m[0] as f64 / n0).cos()
            + 0.3 * (PI * m[0] as f64).cos())
            * (1.0 - 0.4 * (2.0 * PI * m[1] as f64 / n1).cos() + 0.2 * (PI * m[1] as f64).cos());
        state_f64[flat] = val;
        state_c64[flat] = Complex64::new(val, 0.0);
    }
    let s_qct = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(qct_in.clone(), state_f64).unwrap()],
        vec![0usize],
    )
    .unwrap()
    .restructure_to(
        &chain_network(&qct_in),
        &tensor4all_treetn::RestructureOptions::default(),
    )
    .unwrap();
    let s_qft = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(qft_in.clone(), state_c64).unwrap()],
        vec![0usize],
    )
    .unwrap()
    .restructure_to(
        &chain_network(&qft_in),
        &tensor4all_treetn::RestructureOptions::default(),
    )
    .unwrap();

    let o_qct = apply_linear_operator(&qct, &s_qct, ApplyOptions::default()).unwrap();
    let o_qft = apply_linear_operator(&qft, &s_qft, ApplyOptions::default()).unwrap();
    let qct_out: Vec<DynIndex> = (0..total)
        .map(|node| qct.get_output_mapping(&node).unwrap().true_index.clone())
        .collect();
    let qft_out: Vec<DynIndex> = (0..total)
        .map(|node| qft.get_output_mapping(&node).unwrap().true_index.clone())
        .collect();
    let v_qct = o_qct
        .to_dense()
        .unwrap()
        .permuteinds(&qct_out)
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
    let v_qft = o_qft
        .to_dense()
        .unwrap()
        .permuteinds(&qft_out)
        .unwrap()
        .to_vec::<Complex64>()
        .unwrap();
    let max_err = v_qct
        .iter()
        .zip(v_qft.iter())
        .map(|(a, b)| (a - b.re).abs().max(b.im.abs()))
        .fold(0.0_f64, f64::max);
    assert!(max_err < 1e-12, "{name}: max_err={max_err:e}");
}

#[test]
fn cosine_operator_multiaxis_three_bit_axis_separated_path_treetn_parity() {
    // Axis 0 has its three bits at positions [2, 0, 4]: not monotone, so the
    // separated composition path runs on f64 tensors.
    let layout = [
        AxisBit { axis: 0, bit: 1 },
        AxisBit { axis: 1, bit: 0 },
        AxisBit { axis: 0, bit: 0 },
        AxisBit { axis: 1, bit: 1 },
        AxisBit { axis: 0, bit: 2 },
    ];
    assert_multiaxis_treetn_parity("three-bit axis", &layout, [3, 2]);
}

#[test]
fn cosine_operator_multiaxis_two_bit_layouts_and_errors() {
    let layouts: [(&str, [AxisBit; 4]); 3] = [
        (
            "grouped",
            [
                AxisBit { axis: 0, bit: 0 },
                AxisBit { axis: 0, bit: 1 },
                AxisBit { axis: 1, bit: 0 },
                AxisBit { axis: 1, bit: 1 },
            ],
        ),
        (
            "reversed-mixed",
            [
                AxisBit { axis: 0, bit: 1 },
                AxisBit { axis: 0, bit: 0 },
                AxisBit { axis: 1, bit: 0 },
                AxisBit { axis: 1, bit: 1 },
            ],
        ),
        (
            "interleaved-mixed",
            [
                AxisBit { axis: 0, bit: 1 },
                AxisBit { axis: 1, bit: 0 },
                AxisBit { axis: 0, bit: 0 },
                AxisBit { axis: 1, bit: 1 },
            ],
        ),
    ];

    for (name, layout) in layouts {
        assert_multiaxis_treetn_parity(name, &layout, [2, 2]);
    }

    // Error paths: empty, duplicate bit, short axis, invalid options.
    assert!(matches!(
        quantics_cosine_operator_multiaxis(&[], CosineOptions::default()),
        Err(QuanticsTransformError::InvalidConfiguration { .. })
    ));
    assert!(matches!(
        quantics_cosine_operator_multiaxis(
            &[AxisBit { axis: 0, bit: 0 }, AxisBit { axis: 0, bit: 0 }],
            CosineOptions::default()
        ),
        Err(QuanticsTransformError::InvalidConfiguration { .. })
    ));
    assert!(matches!(
        quantics_cosine_operator_multiaxis(
            &[AxisBit { axis: 0, bit: 0 }],
            CosineOptions::default()
        ),
        Err(QuanticsTransformError::InvalidConfiguration { .. })
    ));
    assert!(matches!(
        quantics_cosine_operator_multiaxis(
            &[AxisBit { axis: 0, bit: 0 }, AxisBit { axis: 0, bit: 1 }],
            CosineOptions {
                k: 0,
                ..CosineOptions::default()
            }
        ),
        Err(QuanticsTransformError::InvalidConfiguration { .. })
    ));
}
