use super::*;

use num_complex::Complex64;
use std::convert::Infallible;
use tensor4all_tensorbackend::{CpuBackend, CpuEngine};

fn engine() -> CpuEngine {
    CpuBackend::with_threads(1).unwrap().into_engine()
}

trait SameBits: InterpolativeScalar + std::fmt::Debug {
    fn same_bits(self, other: Self) -> bool;
}

impl SameBits for f64 {
    fn same_bits(self, other: Self) -> bool {
        self.to_bits() == other.to_bits()
    }
}

impl SameBits for Complex64 {
    fn same_bits(self, other: Self) -> bool {
        self.re.to_bits() == other.re.to_bits() && self.im.to_bits() == other.im.to_bits()
    }
}

fn vec_values<T: InterpolativeScalar>(
    points: ColMajorArrayRef<'_, f64>,
    f: impl Fn(&[f64], &mut Vec<T>),
    num_components: usize,
) -> std::result::Result<Vec<T>, Infallible> {
    let mut out = Vec::with_capacity(num_components * points.shape()[1]);
    for pt in points.data().chunks_exact(points.shape()[0]) {
        f(pt, &mut out);
    }
    Ok(out)
}

fn assert_chebyshev_bitwise_equal<T: SameBits>(
    lhs: &ChebyshevPatches<T>,
    rhs: &ChebyshevPatches<T>,
) {
    assert_eq!(lhs.num_components(), rhs.num_components());
    assert_eq!(lhs.degree(), rhs.degree());
    assert_eq!(lhs.num_evaluations(), rhs.num_evaluations());
    assert_eq!(lhs.patches().len(), rhs.patches().len());
    for (a, b) in lhs.patches().iter().zip(rhs.patches()) {
        assert_eq!(a.prefix, b.prefix);
        assert_eq!(a.lower, b.lower);
        assert_eq!(a.upper, b.upper);
        assert_eq!(a.error_estimate.to_bits(), b.error_estimate.to_bits());
        assert_eq!(a.values.len(), b.values.len());
        for (i, (&x, &y)) in a.values.iter().zip(&b.values).enumerate() {
            assert!(
                x.same_bits(y),
                "patch {:?} idx {i}: {x:?} != {y:?}",
                a.prefix
            );
        }
    }
}

#[test]
fn vector_chebyshev_patches_layout_inheritance_and_evaluation_real_and_complex() {
    let opts = options(1e-5);
    let f0 = |p: &[f64]| 1.0 + 2.0 * p[0] - p[0] * p[0];
    let f1 = |p: &[f64]| 1.0 / ((p[0] - 0.31).powi(2) + 0.01);
    let f2 = |p: &[f64]| (3.0 * p[0]).sin();

    let vec_patches = interpolate_chebyshev_patches_vector(
        &mut engine(),
        |pts, _| {
            vec_values(
                pts,
                |p, out| {
                    out.push(f0(p));
                    out.push(f1(p));
                    out.push(f2(p));
                },
                3,
            )
        },
        3,
        &[0.0],
        &[1.0],
        4,
        &opts,
    )
    .unwrap();
    assert_eq!(vec_patches.num_components(), 3);
    assert!(vec_patches.patches().len() > 1);

    // Every patch stores M * (degree + 1)^D values (external index fastest)
    // and inherited node values match direct evaluation bit for bit per component.
    for patch in vec_patches.patches() {
        assert_eq!(patch.values.len(), 3 * 5);
        assert!(patch.error_estimate <= opts.tolerance);
        let axis = node_axis(patch.lower[0], patch.upper[0], 4);
        for (j, &x) in axis.iter().enumerate() {
            assert_eq!(patch.values[3 * j].to_bits(), f0(&[x]).to_bits());
            assert_eq!(patch.values[3 * j + 1].to_bits(), f1(&[x]).to_bits());
            assert_eq!(patch.values[3 * j + 2].to_bits(), f2(&[x]).to_bits());
        }
    }

    // Compare against 3 separate scalar runs at deterministic sample points.
    let s0 = build(f0, &[0.0], &[1.0], 4, &opts).unwrap();
    let s1 = build(f1, &[0.0], &[1.0], 4, &opts).unwrap();
    let s2 = build(f2, &[0.0], &[1.0], 4, &opts).unwrap();

    let query_coords = random_points(&[0.0], &[1.0], 40);
    let query = ColMajorArrayRef::new(&query_coords, &[1, 40]).unwrap();
    let v_eval = vec_patches.evaluate(query).unwrap();
    let e0 = s0.evaluate(query).unwrap();
    let e1 = s1.evaluate(query).unwrap();
    let e2 = s2.evaluate(query).unwrap();
    assert_eq!(v_eval.len(), 3 * 40);
    for i in 0..40 {
        let x = query_coords[i];
        assert!((v_eval[3 * i] - e0[i]).abs() <= 2.0 * opts.tolerance);
        assert!((v_eval[3 * i + 1] - e1[i]).abs() <= 2.0 * opts.tolerance);
        assert!((v_eval[3 * i + 2] - e2[i]).abs() <= 2.0 * opts.tolerance);
        assert!((v_eval[3 * i] - f0(&[x])).abs() <= 2.0 * opts.tolerance);
        assert!((v_eval[3 * i + 1] - f1(&[x])).abs() <= 2.0 * opts.tolerance);
        assert!((v_eval[3 * i + 2] - f2(&[x])).abs() <= 2.0 * opts.tolerance);
    }

    // 2D complex with M = 2
    let c0 = |p: &[f64]| Complex64::new(1.0 + p[0] - 2.0 * p[1], p[0] * p[1]);
    let c1 = |p: &[f64]| {
        let r2 = (p[0] - 0.3).powi(2) + (p[1] - 0.6).powi(2);
        Complex64::new(1.0 / (r2 + 0.05), -0.3 / (r2 + 0.05))
    };
    let opts_2d = options(1e-4);
    let vec_c = interpolate_chebyshev_patches_vector(
        &mut engine(),
        |pts, _| {
            vec_values(
                pts,
                |p, out| {
                    out.push(c0(p));
                    out.push(c1(p));
                },
                2,
            )
        },
        2,
        &[0.0, 0.0],
        &[1.0, 1.0],
        4,
        &opts_2d,
    )
    .unwrap();
    assert_eq!(vec_c.num_components(), 2);
    for patch in vec_c.patches() {
        assert_eq!(patch.values.len(), 2 * 25);
    }
    let sc0 = build(c0, &[0.0, 0.0], &[1.0, 1.0], 4, &opts_2d).unwrap();
    let sc1 = build(c1, &[0.0, 0.0], &[1.0, 1.0], 4, &opts_2d).unwrap();
    let q2_coords = random_points(&[0.0, 0.0], &[1.0, 1.0], 30);
    let q2 = ColMajorArrayRef::new(&q2_coords, &[2, 30]).unwrap();
    let vc_eval = vec_c.evaluate(q2).unwrap();
    let ec0 = sc0.evaluate(q2).unwrap();
    let ec1 = sc1.evaluate(q2).unwrap();
    assert_eq!(vc_eval.len(), 2 * 30);
    for i in 0..30 {
        assert!((vc_eval[2 * i] - ec0[i]).norm() <= 2.0 * opts_2d.tolerance);
        assert!((vc_eval[2 * i + 1] - ec1[i]).norm() <= 2.0 * opts_2d.tolerance);
    }
}

#[test]
fn chebyshev_evaluate_reproduces_signed_zero_nodes_per_component() {
    let patches = interpolate_chebyshev_patches_vector(
        &mut engine(),
        |pts, _| {
            vec_values(
                pts,
                |p, out| {
                    out.push(if p[0] == 0.0 { -0.0 } else { p[0] });
                    out.push(if p[0] == 0.0 { 0.0 } else { -p[0] });
                },
                2,
            )
        },
        2,
        &[0.0],
        &[1.0],
        2,
        &options(1e-12),
    )
    .unwrap();
    let coords = [0.0_f64, 1.0];
    let pts = ColMajorArrayRef::new(&coords, &[1, 2]).unwrap();
    let vals = patches.evaluate(pts).unwrap();
    assert_eq!(vals[0].to_bits(), (-0.0_f64).to_bits());
    assert_eq!(vals[1].to_bits(), (0.0_f64).to_bits());
    assert_eq!(vals[2].to_bits(), (1.0_f64).to_bits());
    assert_eq!(vals[3].to_bits(), (-1.0_f64).to_bits());
}

#[test]
fn chebyshev_acceptance_and_splitting_follow_worst_component_including_extra_validation() {
    let smooth = |p: &[f64]| 1.0 + p[0];
    let peak = lorentzian(0.31, 0.08);

    for extra in [
        None,
        Some(ExtraValidation::Fixed { points_per_axis: 2 }),
        Some(ExtraValidation::Greedy {
            starts: 2,
            max_steps: 4,
        }),
    ] {
        let opts = ChebyshevPatchOptions {
            tolerance: 1e-4,
            extra_validation: extra,
            ..Default::default()
        };
        let smooth_only = build(smooth, &[0.0], &[1.0], 4, &opts).unwrap();
        let peak_only = build(&peak, &[0.0], &[1.0], 4, &opts).unwrap();
        let combined = interpolate_chebyshev_patches_vector(
            &mut engine(),
            |pts, _| {
                vec_values(
                    pts,
                    |p, out| {
                        out.push(smooth(p));
                        out.push(peak(p));
                    },
                    2,
                )
            },
            2,
            &[0.0],
            &[1.0],
            4,
            &opts,
        )
        .unwrap();
        assert_eq!(smooth_only.patches().len(), 1);
        assert!(peak_only.patches().len() > 1);
        assert_eq!(
            combined
                .patches()
                .iter()
                .map(|p| &p.prefix)
                .collect::<Vec<_>>(),
            peak_only
                .patches()
                .iter()
                .map(|p| &p.prefix)
                .collect::<Vec<_>>(),
            "extra={extra:?}: splitting must follow worst component"
        );
    }

    // Isolate ExtraValidation::Fixed and ExtraValidation::Greedy: `feature`
    // peaks between the inherited grid points, so `extra_validation: None`
    // accepts the root box while `Fixed` and `Greedy` must split on component 1.
    let grid_only_opts = options(1e-6);
    let feature_grid_only = build(feature, &[0.0], &[1.0], 4, &grid_only_opts).unwrap();
    let combined_grid_only = interpolate_chebyshev_patches_vector(
        &mut engine(),
        |pts, _| {
            vec_values(
                pts,
                |p, out| {
                    out.push(smooth(p));
                    out.push(feature(p));
                },
                2,
            )
        },
        2,
        &[0.0],
        &[1.0],
        4,
        &grid_only_opts,
    )
    .unwrap();
    assert_eq!(
        feature_grid_only.patches().len(),
        1,
        "inherited grid check must miss `feature`'s peak"
    );
    assert_eq!(
        combined_grid_only.patches().len(),
        1,
        "combined run without extra validation must also accept root"
    );

    for extra in [
        ExtraValidation::Fixed { points_per_axis: 4 },
        ExtraValidation::Greedy {
            starts: 1,
            max_steps: 4,
        },
    ] {
        let opts = ChebyshevPatchOptions {
            tolerance: 1e-6,
            extra_validation: Some(extra),
            ..Default::default()
        };
        let smooth_only = build(smooth, &[0.0], &[1.0], 4, &opts).unwrap();
        let feature_only = build(feature, &[0.0], &[1.0], 4, &opts).unwrap();
        let combined = interpolate_chebyshev_patches_vector(
            &mut engine(),
            |pts, _| {
                vec_values(
                    pts,
                    |p, out| {
                        out.push(smooth(p));
                        out.push(feature(p));
                    },
                    2,
                )
            },
            2,
            &[0.0],
            &[1.0],
            4,
            &opts,
        )
        .unwrap();
        assert_eq!(smooth_only.patches().len(), 1);
        assert!(
            feature_only.patches().len() > 1,
            "{extra:?} must split `feature`"
        );
        assert_eq!(
            combined
                .patches()
                .iter()
                .map(|p| &p.prefix)
                .collect::<Vec<_>>(),
            feature_only
                .patches()
                .iter()
                .map(|p| &p.prefix)
                .collect::<Vec<_>>(),
            "extra={extra:?}: extra validation must split on component 1's missed peak"
        );
        let at_peak = combined
            .evaluate(ColMajorArrayRef::new(&[0.34], &[1, 1]).unwrap())
            .unwrap();
        assert!((at_peak[0] - 1.34).abs() <= 1e-6);
        assert!((at_peak[1] - 1.0).abs() <= 1e-3);
    }
}

#[test]
fn chebyshev_m1_matches_scalar_path_bitwise() {
    let f = lorentzian(0.31, 0.08);
    let f_c = |p: &[f64]| {
        let r2 = (p[0] - 0.3).powi(2) + (p[1] - 0.5).powi(2);
        Complex64::new(1.0 / (r2 + 0.04), 0.5 / (1.0 + r2))
    };

    for extra in [
        None,
        Some(ExtraValidation::Fixed { points_per_axis: 2 }),
        Some(ExtraValidation::Greedy {
            starts: 2,
            max_steps: 3,
        }),
    ] {
        let opts = ChebyshevPatchOptions {
            tolerance: 1e-4,
            extra_validation: extra,
            ..Default::default()
        };
        let scalar = build(&f, &[0.0], &[1.0], 4, &opts).unwrap();
        let vector = interpolate_chebyshev_patches_vector(
            &mut engine(),
            |pts, _| values(pts, &f),
            1,
            &[0.0],
            &[1.0],
            4,
            &opts,
        )
        .unwrap();
        assert_chebyshev_bitwise_equal(&scalar, &vector);

        let q_coords = random_points(&[0.0], &[1.0], 25);
        let q = ColMajorArrayRef::new(&q_coords, &[1, 25]).unwrap();
        assert_same_bits(&scalar.evaluate(q).unwrap(), &vector.evaluate(q).unwrap());
    }

    let opts = options(1e-4);
    let scalar_c = build(f_c, &[0.0, 0.0], &[1.0, 1.0], 4, &opts).unwrap();
    let vector_c = interpolate_chebyshev_patches_vector(
        &mut engine(),
        |pts, _| values(pts, &f_c),
        1,
        &[0.0, 0.0],
        &[1.0, 1.0],
        4,
        &opts,
    )
    .unwrap();
    assert_chebyshev_bitwise_equal(&scalar_c, &vector_c);
}

#[test]
fn vector_chebyshev_rejects_invalid_component_count_batch_length_and_nonfinite() {
    let opts = options(1e-6);
    assert!(matches!(
        interpolate_chebyshev_patches_vector(
            &mut engine(),
            |_, _| Ok::<Vec<f64>, Infallible>(vec![]),
            0,
            &[0.0],
            &[1.0],
            2,
            &opts,
        ),
        Err(InterpolativeQttError::InvalidArgument { .. })
    ));
    assert!(matches!(
        interpolate_chebyshev_patches_vector(
            &mut engine(),
            |pts, _| Ok::<Vec<f64>, Infallible>(vec![0.0; pts.shape()[1]]),
            2,
            &[0.0],
            &[1.0],
            2,
            &opts,
        ),
        Err(InterpolativeQttError::BatchLength { .. })
    ));
    assert!(matches!(
        interpolate_chebyshev_patches_vector(
            &mut engine(),
            |pts, _| Ok::<Vec<f64>, Infallible>(
                pts.data()
                    .iter()
                    .flat_map(|&x| [1.0 + x, f64::INFINITY])
                    .collect()
            ),
            2,
            &[0.0],
            &[1.0],
            2,
            &opts,
        ),
        Err(InterpolativeQttError::NonFinite)
    ));
}

#[cfg(feature = "parallel")]
#[test]
fn vector_chebyshev_serial_and_lanes_match_bitwise_real_and_complex() {
    use hataori_tenferro::TenferroLanes;

    let eval_real = |pts: ColMajorArrayRef<'_, f64>, _exec: Exec<'_>| {
        vec_values(
            pts,
            |p, out| {
                out.push(1.0 / ((p[0] - 0.3).powi(2) + 1e-2));
                out.push(1.0 + p.iter().sum::<f64>());
            },
            2,
        )
    };
    let eval_complex = |pts: ColMajorArrayRef<'_, f64>, _exec: Exec<'_>| {
        vec_values(
            pts,
            |p, out| {
                let r2 = (p[0] - 0.3).powi(2) + (p[p.len() - 1] - 0.5).powi(2);
                out.push(Complex64::new(1.0 / (r2 + 2e-2), 0.5 / (1.0 + r2)));
                out.push(Complex64::new(p[0], -p[p.len() - 1]));
            },
            2,
        )
    };

    for extra in [
        None,
        Some(ExtraValidation::Fixed { points_per_axis: 2 }),
        Some(ExtraValidation::Greedy {
            starts: 2,
            max_steps: 3,
        }),
    ] {
        let opts = ChebyshevPatchOptions {
            tolerance: 1e-4,
            extra_validation: extra,
            ..Default::default()
        };
        for dims in [1, 2] {
            let lower = vec![0.0; dims];
            let upper = vec![1.0; dims];
            let serial_r = interpolate_chebyshev_patches_vector(
                &mut engine(),
                eval_real,
                2,
                &lower,
                &upper,
                4,
                &opts,
            )
            .unwrap();
            assert!(serial_r.patches().len() > 1);
            let engines = (0..2)
                .map(|_| CpuBackend::with_threads(2).unwrap().into_engine())
                .collect();
            let mut lanes = TenferroLanes::new(engines).unwrap();
            let lane_r = interpolate_chebyshev_patches_vector_on_lanes(
                &mut lanes,
                |pts, exec| {
                    assert_eq!(exec.budget().get(), 2);
                    eval_real(pts, exec)
                },
                2,
                &lower,
                &upper,
                4,
                &opts,
            )
            .unwrap();
            assert_chebyshev_bitwise_equal(&serial_r, &lane_r);

            let serial_c = interpolate_chebyshev_patches_vector(
                &mut engine(),
                eval_complex,
                2,
                &lower,
                &upper,
                4,
                &opts,
            )
            .unwrap();
            let lane_c = interpolate_chebyshev_patches_vector_on_lanes(
                &mut lanes,
                eval_complex,
                2,
                &lower,
                &upper,
                4,
                &opts,
            )
            .unwrap();
            assert_chebyshev_bitwise_equal(&serial_c, &lane_c);
        }
    }
}
