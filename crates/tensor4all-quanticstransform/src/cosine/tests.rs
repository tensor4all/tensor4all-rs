//! Unit tests for pre-LU / post-LU error separation and session constructors.

use std::f64::consts::PI;

use tensor4all_core::tensor_like::TensorContractionLike;

use crate::common::binary_cores_to_operator;
use crate::cosine::{cosine_cores, uncompressed_cosine_cores, CosineOptions};
use crate::fourier::{uncompressed_fourier_cores, FourierOptions};
use crate::layout::quantics_fourier_layout;
#[cfg(feature = "partitioned")]
use crate::{
    cosine::quantics_cosine_operator_on_session, fourier_operator_error_bound,
    multiaxis_fourier::quantics_cosine_operator_multiaxis_on_session, quantics_cosine_operator,
    quantics_cosine_operator_multiaxis, AxisBit,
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

fn materialize_op_f64(op: &crate::QuanticsOperator, r: usize) -> Vec<f64> {
    let full = op.mpo().to_dense().unwrap();
    let mut order = Vec::with_capacity(2 * r);
    for node in (0..r).rev() {
        order.push(op.get_output_mapping(&node).unwrap().internal_index.clone());
    }
    for node in (0..r).rev() {
        order.push(op.get_input_mapping(&node).unwrap().internal_index.clone());
    }
    full.permuteinds(&order).unwrap().to_vec::<f64>().unwrap()
}

fn materialize_op_c64_re(op: &crate::QuanticsOperator, r: usize) -> Vec<f64> {
    let full = op.mpo().to_dense().unwrap();
    let mut order = Vec::with_capacity(2 * r);
    for node in (0..r).rev() {
        order.push(op.get_output_mapping(&node).unwrap().internal_index.clone());
    }
    for node in (0..r).rev() {
        order.push(op.get_input_mapping(&node).unwrap().internal_index.clone());
    }
    full.permuteinds(&order)
        .unwrap()
        .to_vec::<num_complex::Complex64>()
        .unwrap()
        .into_iter()
        .map(|z| z.re)
        .collect()
}

fn frobenius_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let d = x - y;
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

#[test]
fn cosine_pre_lu_and_post_lu_error_sources_r2_to_r8() {
    for r in 2..=8 {
        let layout = quantics_fourier_layout(r);
        let opts_default = CosineOptions::default();
        let opts_1e10 = CosineOptions {
            tolerance: 1e-10,
            ..CosineOptions::default()
        };

        let c_uncomp_op = binary_cores_to_operator(
            &uncompressed_cosine_cores(r, &opts_default).unwrap(),
            &layout,
        )
        .unwrap();
        let f_uncomp_op = binary_cores_to_operator(
            &uncompressed_fourier_cores(r, &FourierOptions::forward()).unwrap(),
            &layout,
        )
        .unwrap();
        let c_comp_1e14_op =
            binary_cores_to_operator(&cosine_cores(r, &opts_default).unwrap(), &layout).unwrap();
        let c_comp_1e10_op =
            binary_cores_to_operator(&cosine_cores(r, &opts_1e10).unwrap(), &layout).unwrap();

        let c_uncomp = materialize_op_f64(&c_uncomp_op, r);
        let re_f_uncomp = materialize_op_c64_re(&f_uncomp_op, r);
        let c_exact = dense_cosine_matrix(r, true);
        let c_comp_1e14 = materialize_op_f64(&c_comp_1e14_op, r);
        let c_comp_1e10 = materialize_op_f64(&c_comp_1e10_op, r);

        let err_re_hom = frobenius_diff(&c_uncomp, &re_f_uncomp);
        let err_pre_lu = frobenius_diff(&c_uncomp, &c_exact);
        let delta_lu_1e14 = frobenius_diff(&c_comp_1e14, &c_uncomp);
        let delta_lu_1e10 = frobenius_diff(&c_comp_1e10, &c_uncomp);

        eprintln!(
            "R={r}: ||C_uncomp - Re(F_uncomp)||_F={err_re_hom:.3e}, ||C_uncomp - C_exact||_F={err_pre_lu:.3e}, ||C_comp(1e-14) - C_uncomp||_F={delta_lu_1e14:.3e}, ||C_comp(1e-10) - C_uncomp||_F={delta_lu_1e10:.3e}"
        );

        // (a) Exact 2x2 real block homomorphism matches Re(F_uncomp) to rounding.
        assert!(
            err_re_hom < 1e-13,
            "R={r}: ||C_uncomp - Re(F_uncomp)||_F = {err_re_hom:e}"
        );
        #[cfg(feature = "partitioned")]
        {
            let mut engine = tensor4all_tensorbackend::CpuEngine::serial();
            let bound = fourier_operator_error_bound(&[r], &FourierOptions::forward(), &mut engine)
                .unwrap();
            assert!(
                err_pre_lu <= bound.axis_eps[0],
                "R={r}: ||C_uncomp - C_exact||_F ({err_pre_lu:e}) > certified axis_eps ({:e})",
                bound.axis_eps[0]
            );
        }

        // (b) Post-LU compression delta relative to ||C_uncomp||_F is at most
        // options.tolerance for R = 2..=8. At R = 8 with the default tolerance the
        // measured ratio is 7.2e-15 against 1e-14, a 1.4x margin. The LU pivot
        // threshold does not bound this ratio, so the check records a measurement;
        // platform rounding could move it.
        let c_norm = frobenius_diff(&c_uncomp, &vec![0.0; c_uncomp.len()]);
        assert!(
            delta_lu_1e14 / c_norm <= opts_default.tolerance,
            "R={r}: relative delta_lu(1e-14) = {:e} > {:e}",
            delta_lu_1e14 / c_norm,
            opts_default.tolerance
        );
        assert!(
            delta_lu_1e10 / c_norm <= opts_1e10.tolerance,
            "R={r}: relative delta_lu(1e-10) = {:e} > {:e}",
            delta_lu_1e10 / c_norm,
            opts_1e10.tolerance
        );
        if r == 8 {
            assert!(
                delta_lu_1e10 > 100.0 * delta_lu_1e14,
                "R=8: expected tolerance=1e-10 to produce >100x larger delta than 1e-14 (got {delta_lu_1e10:e} vs {delta_lu_1e14:e})"
            );
        }
    }
}

#[cfg(feature = "partitioned")]
#[test]
fn cosine_on_session_matches_default_constructors() {
    let mut engine = tensor4all_tensorbackend::CpuEngine::serial();
    let mut session = tensor4all_tensorbackend::explicit::Session::new(&mut engine);

    let op_default = quantics_cosine_operator(4, CosineOptions::default()).unwrap();
    let op_session =
        quantics_cosine_operator_on_session(4, CosineOptions::default(), &mut session).unwrap();
    let d1 = materialize_op_f64(&op_default, 4);
    let d2 = materialize_op_f64(&op_session, 4);
    assert!(frobenius_diff(&d1, &d2) < 1e-14);
    // Both paths compress: equal bonds, each below the uncompressed 2 * (k + 1).
    let uncompressed_bond = 2 * (CosineOptions::default().k + 1);
    assert_eq!(op_default.mpo().link_dims(), op_session.mpo().link_dims());
    assert!(op_session
        .mpo()
        .link_dims()
        .iter()
        .all(|&bond| bond < uncompressed_bond));

    // Axis 0 sits at positions [2, 0, 4], so the separated path runs:
    // compose_separated_multiaxis_on_session + restructure_chain_on_session.
    let layout = [
        AxisBit { axis: 0, bit: 1 },
        AxisBit { axis: 1, bit: 0 },
        AxisBit { axis: 0, bit: 0 },
        AxisBit { axis: 1, bit: 1 },
        AxisBit { axis: 0, bit: 2 },
    ];
    let m_default = quantics_cosine_operator_multiaxis(&layout, CosineOptions::default()).unwrap();
    let m_session = quantics_cosine_operator_multiaxis_on_session(
        &layout,
        CosineOptions::default(),
        &mut session,
    )
    .unwrap();
    for node in 0..5 {
        let idx = m_session.mpo().node_index(&node).unwrap();
        assert!(m_session.mpo().tensor(idx).unwrap().is_f64());
    }
    let dm1 = materialize_op_f64(&m_default, 5);
    let dm2 = materialize_op_f64(&m_session, 5);
    assert!(frobenius_diff(&dm1, &dm2) < 1e-13);
}
